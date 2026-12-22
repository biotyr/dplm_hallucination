#!/usr/bin/env python3
"""fusion: 以 hallucination 中间态为条件运行 DPLM-2 Bit (dplm env).

**两种平行解码模式** (--mode; 注入语义完全一致, 区别仅在后续解码是否受
GILC 引导信号倾斜, 2026-12-12 用户定义):

  guided (缺省) GILC-DB 引导式解码 (论文: Plug-and-Play Guidance for
               Discrete Diffusion Models via Gradient-Informed Logit
               Correction, Dou et al. ICML 2026): 第 2 步起每个解码步,
               从模型信念 (aa 20 列 softmax) GS+ST 采样 n 条硬序列,
               经跨环境 oracle (hallucination 信号模型 fold+loss,
               **无 plm** —— 自然性由 DPLM 先验承担) 取梯度, softmax
               Jacobian 截断 (autograd) 得 logit 修正 g, 指数倾斜
               eta' = eta + g/beta 后再采样 —— 方向统一机制 (方向错配
               实测: 跨模型余弦 ~0.11-0.15 vs 侧内 0.67-0.81, 见
               test/direction_analysis/).

**解码步数 (max_iter) = 10 (缺省, 2026-12-17 用户定)**: 产生 cond_halluc
条件 (S5 注入用概率矩阵) 的解码迭代步数。依据: 解码步数切片扫描 6 实现
复核 (test/decode_step_scan/DECODE_STEP_SCAN.md) —— 解码点内部质量/
多样性/S5 触发步数与 50 步在实现方差内等价, 10 步解码耗时 ~1/5。
**此前的全部默认模式结果均为 50 步解码产物**——与 10 步缺省的结果对比时
必须以步数区分标注。

条件注入规则 (2026-12-09 用户定义, 两模式一致):
  1. 序列输入: 单纯形概率的**结晶位置** (top1 >= 共识阈值, 默认 0.5, 与
     监控 TOP1_DECIDED_THRESHOLD 同口径) 视为共识点, 经 partial_masks 硬
     固定为其 argmax 氨基酸; 其余位置填掩码 token `<mask_aa>` (id 32;
     struct 侧掩码为 `<mask_struct>` id 8228).
  2. 注入位点 = DPLM-2 Bit **第一次解码输出**的概率矩阵: 掩码位置的分布
     被单纯形概率**整体替换** (重归一化 + 温度预补偿, 抽样即 p_halluc 本身).
     仅此一次; guided 模式自第 2 步起才施加引导 (首步保持纯注入).
  3. 结构信息输入 (--struct-mode, 三种平行选择):
     consensus (缺省) **跨模态统一掩码** (2026-12-12 用户方案, 2026-12-12
                      暂定缺省): 仅共识位
                      (top1≥0.5) 固定结构 token, 开放位填 <mask_struct>
                      参与联合生成 —— 序列/结构掩码状态逐残基统一, 与
                      hallucination 结构-序列共设计哲学同构 (中间态成熟处
                      锚定, 未成熟处演化);
     free             结构侧全开放 (<mask_struct>).
     注: 引导信号 (guided 模式) 只作用于 aa 侧 —— oracle 梯度来自 aa 设计
     矩阵的复合物 fold, struct 侧无条件化输入 (扩展为 future).

诚实注记 (注入的持续语义): 首步抽样后, 样本仍要过引擎标准的置信度重掩码
调度 (_reparam_decoding: 第 t 步分数最低的 N·(1-t/T) 个位置退回 [MASK]).
即注入的实际效果 = **高置信位置早锚定 + 低置信位置交还模型** —— 共识骨架
来自中间态, 多样性来自模型对剩余位置的自主补全. 单次注入 + 置信度介导的
保留, 正是"不趋同"的实现机制. guided 模式下 step_probs 捕获的是**倾斜后**
的实际采样分布.

序列顺序映射 (pgd 20 维 -> DPLM 词表): 引擎侧顺序为 RES_TYPE_TO_CCD
3 字母字母序的 1 字母 "ARNDCQEGHILKMFPSTWYV" (esm constants.py:127 全表
已核对); DPLM 词表 aa ids 4..23 顺序运行时从 tokenizer 读取
("LAGVSERTIDPKQNFYMHWC"). 映射为固定置换, 代码内断言两侧字母集一致.

跨环境架构 (方案 A, 2026-12-12): guided 模式的 oracle (hallucination 信号
模型, esmbind env) 以**常驻服务进程**存在 (oracle_server.py), 解码进程
(dplm env) 每解码步经 TCP 送 GS+ST 设计 one-hot、取回梯度; 生命周期由
oracle_manager 统一管理 —— 解码进程是唯一 owner (自启 + finally 关闭),
另有 server 空闲超时自退兜底; --oracle-endpoint 可复用外部 oracle.
运行环境: **dplm env** (同 pdb_to_tokens.py), 权重走 refrepos 本地缓存;
oracle 服务进程由 manager 以 esmbind env python 启动.

示例:
  .../envs/dplm/bin/python dplm2bit_cond.py \
      --monitor-pt outputs/3RRQ_single_minibinder_seed0_hs/monitor.pt \
      --step 61 \
      --struct-tokens-json outputs/structures/3RRQ_single__step0061.B.tokens.json \
      --num-seqs 4 --max-iter 10 --seed 42
  # guided (GILC 引导):
  .../envs/dplm/bin/python dplm2bit_cond.py ... --mode guided \
      --target-sequence "<target seq>" [--target-hotspot-ids A:S29 A:P99] \
      --n-samples 5 --guidance-beta 0.0008
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
DPLM_MAIN = (_HERE.parent / "refrepos" / "dplm-main").resolve()

os.environ.setdefault("HF_HOME", str(DPLM_MAIN / "weights" / "hf_home"))
os.environ.setdefault("TORCH_HOME", str(DPLM_MAIN / "weights" / "torch_home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
if str(DPLM_MAIN / "src") not in sys.path:
    sys.path.insert(0, str(DPLM_MAIN / "src"))

import torch  # noqa: E402

# 引擎 20 维 aa 顺序 (RES_TYPE_TO_CCD[2..21] 3 字母字母序, 全表已核对)
FT_ORDER = "ARNDCQEGHILKMFPSTWYV"


# ---- 条件构造 ----


def encode_halves(tokenizer, struct_tokens_str, aa_letters):
    """两个半区的 token 串列表 -> input_tokens [1, 2L] (struct|aa 拼接)."""
    struct_ids = [tokenizer._token_to_id[t] for t in
                  ["<cls_struct>", *struct_tokens_str, "<eos_struct>"]]
    aa_ids = [tokenizer._token_to_id[t] for t in
              ["<cls_aa>", *aa_letters, "<eos_aa>"]]
    input_tokens = torch.tensor([struct_ids + aa_ids]).long()
    return input_tokens


def build_partial_masks(input_tokens, struct_mode, consensus, tokenizer):
    """[B, 2L] bool: True = 条件固定位 (struct 半区按模式 + aa 共识位).

    共识位广播到全部 batch lane (2026-12-09 修复: 原 [0, 1:-1] 只标 lane 0,
    num_seqs>1 时其余 lane 共识失保护).

    struct_mode:
      consensus 跨模态统一掩码 (2026-12-12 用户方案, 暂定缺省): struct
                半区仅固定
                特殊位 (cls/eos) + **共识位** —— 序列/结构掩码状态逐残基
                统一, 开放位的结构 token 填 <mask_struct> 参与联合生成
                (共设计; 引导信号仍只作用于 aa 侧);
      free      struct 半区全开放.
    """
    L_half = input_tokens.shape[1] // 2
    pm = torch.zeros_like(input_tokens, dtype=torch.bool)
    if struct_mode == "fixed":
        pm[:, :L_half] = True  # struct 全部固定 (不掩码)
    elif struct_mode == "consensus":
        pm[:, 0] = True            # <cls_struct>
        pm[:, L_half - 1] = True   # <eos_struct>
        pm[:, :L_half][:, 1:-1][:, consensus] = True  # 共识位 (广播全 lane)
    # aa 共识位: 每条 lane 的半区内 idx 1..L (0 为 cls)
    pm[:, L_half:][:, 1:-1][:, consensus] = True
    return pm


# ---- 首步注入器 (free 与 guided 共用; 区别仅在第 2 步起的引导倾斜) ----


class GuidanceSpec:
    """GILC-DB 引导配置: 跨环境 oracle 客户端 + 超参 (n/beta/tau)."""

    def __init__(self, client, n: int = 5, beta: float = 1.0, tau: float = 1.0):
        self.client = client
        self.n = n
        self.beta = beta
        self.tau = tau


class FirstStepInjector:
    """包装 model.sample_from_logits: (1) 仅第 1 次调用 (首步解码) 把掩码 aa
    位置的分布整体替换为 p_halluc (两模式一致); (2) guided 模式下自第 2 步起
    施加 GILC-DB logit 倾斜 (GS+ST 采样 -> oracle 梯度 -> softmax Jacobian
    截断 -> eta' = eta + g/beta, aa 20 列内倾斜); free 模式原样透传.
    (3) 每步捕获采样前的 aa 概率矩阵 (guided 捕获的是倾斜后的实际采样分布)
    —— 首步捕获的即注入分布; 供反向注入 hallucination 作软起点/方向分析.

    温度预补偿: sample_from_categorical 会做 logits/T, 故写入 log(p)*T,
    使实际抽样分布 = p_halluc 本身 (temperature=0 时走 argmax 分支, 无需补偿).
    """

    def __init__(self, model, p_dplm: torch.Tensor, masked_res_idx: torch.Tensor,
                 device: str, ft_from_dplm: torch.Tensor | None = None,
                 guidance: "GuidanceSpec | None" = None):
        self._orig = model.sample_from_logits
        self.p_log = p_dplm.to(device).clamp_min(1e-12).log()  # [L, 20]
        self.masked_res = masked_res_idx.to(device)            # [M] 残基 idx
        self.ft_from_dplm = (
            ft_from_dplm.to(device) if ft_from_dplm is not None else None
        )
        # DPLM aa 列 j -> FT 列 (perm 的逆置换; GILC 倾斜的列序换算用)
        self.idx_ft_of_dplm = (
            torch.argsort(ft_from_dplm.to(device))
            if ft_from_dplm is not None else None
        )
        self.guidance = guidance
        self.device = device
        self.calls = 0
        self.last_replaced = False
        self.replaced_first = False  # 首步是否执行了分布替换 (持久记录)
        self.guided_calls = 0        # guided: 实际施加倾斜的步数
        self.guidance_log = []       # 每步 oracle losses + |g| 均值
        self.step_probs = []         # 每步 [B, L, 20] FT 序 (cpu float32)

    def _guide(self, full: torch.Tensor) -> torch.Tensor:
        """GILC-DB (Eq.13-15): aa 20 列内 GS+ST 采样 n 条 -> oracle 梯度 ->
        autograd 过 ST 构造 (= softmax Jacobian 截断) -> eta + g/beta.

        注意: DPLM generate 循环在 no_grad 下运行, GS+ST 的图须在
        enable_grad 内局部重建.
        """
        torch = __import__("torch")
        B, Lh, V = full.shape
        L = Lh - 2
        n = self.guidance.n
        idx = self.idx_ft_of_dplm.view(1, 1, 1, -1)     # DPLM aa col j -> FT col
        with torch.enable_grad():
            # 叶子: aa 20 列 logits (DPLM 列序)
            leaf = full[:, 1:-1, 4:24].detach().requires_grad_(True)
            leaf_all = leaf.detach().unsqueeze(0).repeat(
                n, 1, 1, 1).requires_grad_(True)         # [n, B, L, 20]
            u = torch.rand_like(leaf_all).clamp_(1e-6, 1 - 1e-6)
            gumbel = -torch.log(-torch.log(u))           # Gumbel(0,1)
            x_soft = torch.softmax(
                (leaf_all + gumbel) / self.guidance.tau, dim=-1)
            hard = torch.nn.functional.one_hot(
                x_soft.argmax(-1), x_soft.shape[-1]).to(x_soft.dtype)
            x_hat = hard - x_soft.detach() + x_soft       # ST: 前向硬, 梯度软
            # DPLM aa 序 -> FT 序 (oracle 口径): x_ft[..., idx[j]] = x_hat[..., j]
            x_ft = torch.empty_like(x_hat)
            x_ft.scatter_(3, idx.expand_as(x_hat), x_hat)
        grads = self.guidance.client.grad(
            x_ft.reshape(n * B, L, 20).detach())          # [n*B, L, 20] numpy
        g_ft = torch.from_numpy(grads).to(x_hat.device).reshape(n, B, L, 20)
        with torch.enable_grad():
            # FT -> DPLM 链式: d r/d x_hat[j] = d r/d x_ft[idx[j]]
            g_hat = g_ft.gather(3, idx.expand_as(x_hat))
            x_hat.backward(g_hat)                         # leaf_all.grad = Σ_n J^T·grad
        g = (leaf_all.grad / n).mean(dim=0)               # [B, L, 20]
        tilted = full.clone()
        tilted[:, 1:-1, 4:24] = full[:, 1:-1, 4:24] + g / self.guidance.beta
        self.guidance_log.append({
            "call": self.calls,
            "losses": dict(self.guidance.client.last_losses or {}),
            "g_abs_mean": float(g.abs().mean()),
        })
        return tilted

    def __call__(self, aatype_logits, struct_logits, temperature=1.0):
        self.calls += 1
        if self.calls == 1:
            self.replaced_first = True
            B, L_half, V = aatype_logits.shape
            rows = self.masked_res + 1  # 残基 idx -> aa 半区行 (cls 占 0)
            logp = self.p_log[self.masked_res].to(aatype_logits.dtype)
            if temperature and temperature > 0:
                logp = logp * temperature  # 预补偿, 抽样即 p_halluc
            rows_full = torch.full((rows.numel(), V), float("-inf"),
                                   device=aatype_logits.device,
                                   dtype=aatype_logits.dtype)
            rows_full[:, 4:24] = logp  # aa 词 ids 4..23 = DPLM aa 顺序
            full = aatype_logits.clone()
            full[:, rows, :] = rows_full  # 仅替换掩码位置行, 其余原样
            self.last_replaced = True
        elif self.guidance is not None:
            full = self._guide(aatype_logits)  # 第 2 步起 GILC 倾斜
            self.guided_calls += 1
        else:
            full = aatype_logits

        # 每步捕获 (guided = 倾斜后): 残基行, aa 词 ids 4..23 -> softmax
        probs = torch.softmax(full[:, 1:-1, 4:24].float(), dim=-1)
        if self.ft_from_dplm is not None:
            probs = probs[:, :, self.ft_from_dplm]  # DPLM 列序 -> FT 列序
        self.step_probs.append(probs.detach().cpu())

        return self._orig(full, struct_logits, temperature)


# ---- 主流程 (程序化入口) ----


def generate_from_intermediate(
    model,
    p_halluc: torch.Tensor,           # [L, 20] engine FT 顺序
    struct_token_ids=None,            # [L] long 或 None
    struct_mode: str = "fixed",
    consensus_threshold: float = 0.5,
    num_seqs: int = 1,
    max_iter: int = 10,               # 缺省 10 步 (2026-12-17, 见文件头声明)
    seed: int = 42,
    sampling_strategy: str = "annealing@1.1:0.1",
    unmasking_strategy: str = "stochastic1.0",
    guidance: "GuidanceSpec | None" = None,
) -> dict:
    """中间态条件下的 DPLM-2 Bit 条件生成. 返回序列与注入元信息 (内存).

    guidance=None -> free 模式 (现行); GuidanceSpec -> guided (第 2 步起
    GILC-DB 倾斜, 首步保持纯注入).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.eval().to(device)
    tokenizer = model.tokenizer

    L = p_halluc.shape[0]
    p_dplm, consensus, aa_letters, struct_tokens_str, perm = _build_condition(
        tokenizer, p_halluc, struct_token_ids, struct_mode, consensus_threshold
    )

    input_tokens = encode_halves(tokenizer, struct_tokens_str, aa_letters)
    input_tokens = input_tokens.repeat(num_seqs, 1).to(device)
    partial_masks = build_partial_masks(
        input_tokens, struct_mode, consensus, tokenizer
    )

    masked_res_idx = torch.tensor(
        [i for i, c in enumerate(consensus.tolist()) if not c]
    )
    injector = FirstStepInjector(model, p_dplm, masked_res_idx, device,
                                 ft_from_dplm=perm, guidance=guidance)
    model.sample_from_logits = injector  # 实例级包装 (类与 refrepos 不动)

    torch.manual_seed(seed)
    try:
        with torch.cuda.amp.autocast(dtype=torch.bfloat16,
                                     enabled=device == "cuda"):
            outputs = model.generate(
                input_tokens=input_tokens,
                max_iter=max_iter,
                temperature=1.0,
                partial_masks=partial_masks,
                unmasking_strategy=unmasking_strategy,
                sampling_strategy=sampling_strategy,
            )
    finally:
        model.sample_from_logits = injector._orig  # 还原

    # 解码 aa 半区 -> 序列
    dplm_letters = list(tokenizer.all_tokens[4:24])
    aa_ids = outputs["output_tokens"].chunk(2, dim=1)[1]  # [B, L+2]
    sequences = []
    for row in aa_ids.tolist():
        letters = [
            dplm_letters[t - 4] if 4 <= t <= 23 else "?"
            for t in row[1:-1]
        ]
        sequences.append("".join(letters))

    struct_ids_out = outputs["output_tokens"].chunk(2, dim=1)[0]
    token_seqs = [
        ",".join(f"{t - 36:04d}" for t in row[1:-1])
        for row in struct_ids_out.tolist()
    ]
    step_probs = torch.stack(injector.step_probs)  # [T, B, L, 20] FT 序
    return {
        "sequences": sequences,
        "struct_token_seqs": token_seqs,
        "consensus_mask": consensus.tolist(),
        "n_consensus": int(consensus.sum()),
        "n_injected": int(masked_res_idx.numel()),
        "first_step_replaced": injector.replaced_first,
        "n_decode_steps": injector.calls,  # sample_from_logits 每解码步恰好 1 次
        "mode": "guided" if guidance is not None else "free",
        "guided_calls": injector.guided_calls,
        "guidance_log": injector.guidance_log,
        "step_probs": step_probs,          # 每步概率矩阵 (guided = 倾斜后)
        "final_prob": step_probs[-1],      # 末步概率矩阵 —— 反向注入软起点候选
        "L": L,
        "struct_mode": struct_mode,
        "consensus_threshold": consensus_threshold,
    }


def _build_condition(tokenizer, p_halluc, struct_token_ids, struct_mode,
                     consensus_threshold):
    """见 build_condition docstring (返回 p_dplm/共识/字母/struct 串/置换表).

    置换方向 (2026-12-09 修复: 原把 FT->DPLM 表反向用于注入):
      perm[i] = dplm_letters.index(FT_ORDER[i])  —— FT 列 i 的字母在 DPLM 列
      序中的位置 (DPLM->FT 捕获方向用);
      idx[j]  = FT_ORDER.index(dplm_letters[j])  —— DPLM 列 j 字母的 FT 列号
      (FT->DPLM 注入方向用). 两者互逆, 不可混用.
    """
    L = p_halluc.shape[0]
    dplm_letters = list(tokenizer.all_tokens[4:24])
    assert set(dplm_letters) == set(FT_ORDER), (
        f"顺序映射字母集不一致: FT={sorted(FT_ORDER)} "
        f"dplm={sorted(dplm_letters)}"
    )
    perm = torch.tensor([dplm_letters.index(c) for c in FT_ORDER])
    idx = torch.tensor([FT_ORDER.index(c) for c in dplm_letters])
    p_dplm = p_halluc[:, idx]  # 列 j = DPLM 词 id 4+j 字母的概率

    top1, argmax_ft = p_halluc.max(dim=-1)
    consensus = top1 >= consensus_threshold
    aa_letters = [
        FT_ORDER[int(i)] if c else "<mask_aa>"
        for i, c in zip(argmax_ft.tolist(), consensus.tolist())
    ]
    if struct_mode == "fixed":
        assert struct_token_ids is not None and len(struct_token_ids) == L, (
            "fixed 模式需要与 binder 等长的结构 token (pdb_to_tokens 产物)"
        )
        struct_tokens_str = [
            tokenizer.all_tokens[36 + int(i)] for i in struct_token_ids
        ]
    elif struct_mode == "consensus":
        # 跨模态统一掩码 (2026-12-12 用户方案): 仅共识位的结构 token 用
        # 折叠产物真值 (与序列 argmax 同锚), 开放位填 <mask_struct> 参与
        # 联合生成 —— 序列/结构掩码状态逐残基统一
        assert struct_token_ids is not None and len(struct_token_ids) == L, (
            "consensus 模式需要与 binder 等长的结构 token (pdb_to_tokens 产物)"
        )
        struct_tokens_str = [
            tokenizer.all_tokens[36 + int(i)] if c else "<mask_struct>"
            for i, c in zip(struct_token_ids, consensus.tolist())
        ]
    elif struct_mode == "free":
        struct_tokens_str = ["<mask_struct>"] * L
    else:
        raise ValueError(f"未知 struct_mode: {struct_mode!r}")
    return p_dplm, consensus, aa_letters, struct_tokens_str, perm


# ---- CLI ----


def main() -> None:
    p = argparse.ArgumentParser(
        description="hallucination 中间态条件下的 DPLM-2 Bit 生成",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--monitor-pt", help="monitor.pt 路径 (+ --step)")
    src.add_argument("--simplex-pt", help="单纯形概率 .pt ([1,L,20] 或 [L,20])")
    p.add_argument("--step", type=int, default=None,
                   help="--monitor-pt 模式下取第几步的状态")
    p.add_argument("--struct-tokens-json", default=None,
                   help="pdb_to_tokens 产物 JSON (fixed 模式必填)")
    p.add_argument("--struct-mode", choices=["fixed", "free", "consensus"],
                   default="consensus",
                   help="consensus = 跨模态统一掩码 (2026-12-12 暂定缺省: "
                        "仅共识位固定结构 token, 开放位 <mask_struct> 联合"
                        "生成, 序列/结构掩码状态逐残基统一; 3v3v3 定标见 "
                        "test/cons_scan/); fixed = 结构 token 原样全固定 "
                        "(旧规则 3); free = 结构侧全开放")
    p.add_argument("--consensus-threshold", type=float, default=0.5)
    p.add_argument("--model", default="airkingbd/dplm2_bit_650m")
    p.add_argument("--num-seqs", type=int, default=1)
    p.add_argument("--max-iter", type=int, default=10,
                   help="解码迭代步数 (缺省 10, 2026-12-17 定; 6 实现复核"
                        "步数对质量/多样性无贡献, 此前结果为 50 步产物)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sampling-strategy", default="annealing@1.1:0.1")
    p.add_argument("--unmasking-strategy", default="stochastic1.0")
    # ---- 解码模式 (guided = 缺省; free = 平行选择) ----
    p.add_argument("--mode", choices=["free", "guided"], default="guided",
                   help="guided (缺省, 2026-12-12 暂定): 第 2 步起 GILC-DB "
                        "logit 倾斜 (方向分析+强度定标的最优工作配置, "
                        "test/cons_scan/); free = 首步注入后解码自主 (旧缺省)")
    p.add_argument("--target-sequence", default=None,
                   help="guided 必填: oracle fold 的靶序列 (多链 '|')")
    p.add_argument("--target-hotspot-ids", nargs="*", default=None,
                   help="guided 热点 (epitope loss); 缺省 full-coverage inter")
    p.add_argument("--epitope-contact-distance", type=float, default=12.0)
    p.add_argument("--n-samples", type=int, default=5,
                   help="guided: 每解码步 GS+ST 采样条数 (缺省 5, 2026-12-17 "
                        "扫描后维持: n=1-3 崩溃/倾斜过强, n≥4 安全; "
                        "|g| 随 n 衰减, 改 n 须重配 --guidance-beta)")
    p.add_argument("--guidance-beta", type=float, default=0.0008,
                   help="guided: 引导强度分母 beta (eta' = eta + g/beta; "
                        "3v3v3 多实现定标临时最优 0.0008, 单靶 s61; "
                        "待办: 多靶泛化)")
    p.add_argument("--guidance-tau", type=float, default=1.0,
                   help="guided: GS+ST 采样温度 tau")
    p.add_argument("--oracle-endpoint", default=None,
                   help="复用已运行的 oracle (host:port); 缺省自启自关 (owner)")
    p.add_argument("--esmbind-python", default="/home/taoyr/anaconda3/envs/"
                   "esmbind/bin/python",
                   help="oracle 服务进程的 esmbind env python")
    p.add_argument("--oracle-gpu", default=None,
                   help="oracle 进程的 CUDA_VISIBLE_DEVICES (缺省继承)")
    p.add_argument("--oracle-idle-timeout", type=float, default=900.0)
    p.add_argument("--out", default=None, help="JSON 输出路径 (缺省仅打印)")
    p.add_argument("--save-probs", default=None,
                   help="概率矩阵 .pt 输出路径 (step_probs [T,B,L,20] + "
                        "final_prob [B,L,20], FT 列序; guided = 倾斜后)")
    args = p.parse_args()

    from byprot.models.dplm2 import DPLM2Bit

    print(f"[cond] 加载 {args.model} ...", flush=True)
    model = DPLM2Bit.from_pretrained(args.model)
    tokenizer = model.tokenizer

    # ---- 单纯形概率 ----
    if args.monitor_pt is not None:
        assert args.step is not None, "--monitor-pt 需要 --step"
        payload = torch.load(args.monitor_pt, map_location="cpu",
                             weights_only=False)
        idx = {int(s): i for i, s in enumerate(payload["steps"].tolist())}
        p_halluc = payload["states"][idx[args.step]][0].float()  # [L, 20]
        src_label = f"{args.monitor_pt}@{args.step}"
    else:
        t = torch.load(args.simplex_pt, map_location="cpu", weights_only=False)
        s = t["state"] if isinstance(t, dict) else t
        s = s.detach().float().cpu()
        if s.dim() == 4:
            s = s[-1, 0]      # [T, B, L, 20] -> 末步 lane 0
        if s.dim() == 3:
            s = s[0]          # [B, L, 20] -> [L, 20]
        if s.dim() != 2:
            raise SystemExit(f"单纯形张量维度异常: {tuple(s.shape)}")
        p_halluc = s
        src_label = args.simplex_pt

    # ---- 结构 token ----
    struct_ids = None
    if args.struct_mode in ("fixed", "consensus"):
        assert args.struct_tokens_json, \
            f"{args.struct_mode} 模式需要 --struct-tokens-json"
        rec = json.loads(Path(args.struct_tokens_json).read_text())
        struct_ids = torch.tensor(rec["tokens"]).long()
        print(f"[cond] 结构 token: {rec['pdb']} 链 {rec['chain']} "
              f"({len(struct_ids)} 残基; {args.struct_mode} 模式)")

    print(f"[cond] 源={src_label} L={p_halluc.shape[0]} "
          f"struct_mode={args.struct_mode} consensus>={args.consensus_threshold} "
          f"num_seqs={args.num_seqs} max_iter={args.max_iter} seed={args.seed} "
          f"mode={args.mode}")

    result = None
    if args.mode == "guided":
        if not args.target_sequence:
            raise SystemExit("guided 模式需要 --target-sequence (oracle fold 输入)")
        hotspots = args.target_hotspot_ids or []
        from oracle_manager import oracle_service
        with oracle_service(endpoint=args.oracle_endpoint,
                            esmbind_python=args.esmbind_python,
                            gpu=args.oracle_gpu,
                            idle_timeout=args.oracle_idle_timeout) as client:
            client.set_target(args.target_sequence, hotspots,
                              args.epitope_contact_distance,
                              binder_length=p_halluc.shape[0])
            guidance = GuidanceSpec(client, n=args.n_samples,
                                    beta=args.guidance_beta,
                                    tau=args.guidance_tau)
            print(f"[cond] GILC 引导: n={args.n_samples} "
                  f"beta={args.guidance_beta} tau={args.guidance_tau}, "
                  f"r = −Σ w·struct loss (无 plm), 热点 {hotspots or '无'}")
            result = generate_from_intermediate(
                model,
                p_halluc,
                struct_token_ids=struct_ids,
                struct_mode=args.struct_mode,
                consensus_threshold=args.consensus_threshold,
                num_seqs=args.num_seqs,
                max_iter=args.max_iter,
                seed=args.seed,
                sampling_strategy=args.sampling_strategy,
                unmasking_strategy=args.unmasking_strategy,
                guidance=guidance,
            )
    else:
        result = generate_from_intermediate(
            model,
            p_halluc,
            struct_token_ids=struct_ids,
            struct_mode=args.struct_mode,
            consensus_threshold=args.consensus_threshold,
            num_seqs=args.num_seqs,
            max_iter=args.max_iter,
            seed=args.seed,
            sampling_strategy=args.sampling_strategy,
            unmasking_strategy=args.unmasking_strategy,
        )
    print(f"[cond] 注入: 共识固定 {result['n_consensus']} 位, "
          f"首步替换分布 {result['n_injected']} 位 (仅一次), "
          f"解码 {result['n_decode_steps']} 步"
          + (f", 引导倾斜 {result['guided_calls']} 步" if args.mode == "guided"
             else ""))
    for i, seq in enumerate(result["sequences"]):
        print(f"  seq{i}: {seq}")
    if result.get("guidance_log"):
        import numpy as _np
        gm = _np.mean([g["g_abs_mean"] for g in result["guidance_log"]])
        print(f"[cond] 引导 |g| 均值 {gm:.4f} (末步 losses "
              f"{result['guidance_log'][-1]['losses']})")

    if args.save_probs:
        torch.save(
            {
                "step_probs": result["step_probs"],
                "final_prob": result["final_prob"],
                "consensus_mask": result["consensus_mask"],
                "sequences": result["sequences"],
                "mode": result["mode"],
                "source": src_label,
                "args": vars(args),
            },
            args.save_probs,
        )
        print(f"[cond] 概率矩阵 -> {args.save_probs} "
              f"(step_probs {tuple(result['step_probs'].shape)})")
    if args.out:
        meta = {
            k: (f"<tensor shape={list(v.shape)} dtype={v.dtype}>"
                if torch.is_tensor(v) else v)
            for k, v in result.items()
        }
        Path(args.out).write_text(
            json.dumps({**meta, "source": src_label, "args": vars(args)},
                       ensure_ascii=False, indent=2)
        )
        print(f"[cond] JSON -> {args.out}")


if __name__ == "__main__":
    main()
