#!/usr/bin/env python3
"""fusion: DPLM-2 Bit 条件化 hallucination 接续 (cond hall, esmbind env).

在 DPLM-2 Bit 候选概率矩阵给出的新起点上做 hallucination——逐步迭代优化与
引擎 design_binder 完全一致 (pgd 默认模式全套: hotspot_neighborhood +
fold_rescue + 监控), 仅四处 fusion 侧钩子 (refrepos 零改动):

  1. **初始单纯形注入** (跨过标准噪声初始化): wrap
     ``bd.initialize_pgd_probabilities`` —— 标准 init 只取其 proj_mask,
     状态替换为 DPLM 候选矩阵经 ``bd.project_simplex`` 投影到引擎掩码单纯形
     (Cys 列被掩码排除 → 质量自动重分布; 固定位若只有单列允许 → 自动变
     精确 one-hot)。x_prev 从注入态出发, 动量链一致。
  2. **LossMonitor** (同 run_halluc, 只读)。
  3. **早停 + 失败候选闸门**: wrap ``bd.pgd_update`` (monitor 内层包装之外
     再包一层), 每步完整结束后先过失败候选闸门 (绝对水平 AND 判定, 双检查
     点 step 10/80, 阈值由 5 条轨迹推导——运动水平不分离失败候选, 不参与),
     再判 loss 稳定性; 任一触发即抛 ``RunSignal`` (共享自 halluc_monitor)
     中断引擎循环 —— 终态取自 monitor 已记录的逐步单纯形状态 (触发步的
     更新不执行, "损失已稳定 → 不再做下一次更新")。
  4. **窗口择优** (2026-12-10 方案 C: 触发后补测): 优化全程禁用流式置信度
     (distogram head 采样步数无关且 confidence head 不回传梯度——模型源码
     已核实, 优化路径与定标轨迹一致)。早停触发后对最后 pick_window (20) 步
     的动量外推点用信号模型尾窗同款精测折叠 (sampling=50/seed+step) 补测
     iPTM 取最优; 跑满时直接采用引擎自身尾窗择优结果。hero critic 精测不变,
     只作用于挑出的最优序列。

**早停配置 (2026-12-11 min_steps 暂取消, 共享自 halluc_monitor.EarlyStopConfig)**:
loss 稳定 AND 运动衰减双条件合取 —— keys=intra+inter (plm 暂取消), window=5,
rel=0.05, patience=2, **min_steps=0 (暂取消, 2026-12-11; 旧定标 100)**; 运动衰减
= 近 20 步 rel_disp (相对位移) 均值 < 0.055 (**绝对值语义**, 只看运动水平不看
变化量)。min_steps 取消后的早停点完全由双指标定位, 是否能产生合理设计待
更广泛案例验证 (见 test/es_calibration_4lane/CALIBRATION.md)。
判定口径: 监控 keys 的相邻滚动窗口均值变化, 连续 patience 次满足 + 运动门
通过才停 (机械下限 = 2*window 与 move_window 的较大者)。decisions 全程
留痕 (early_stop.json); --es-disable 禁用 (定标用)。

**为什么不跑满 150 步**: 新起点已有基础 (DPLM 候选矩阵), 额外步数会对优化
信号过拟合 —— 趋稳即停。

终评: 窗口择优挑出的最优设计 (早停=补测 iPTM 最优步的动量外推点 argmax;
跑满=引擎尾窗择优序列) 用已加载的 Hero Critic 经 fold_complex 精确折叠
(与 score_critic hero 分支同款: loops=3 / sampling=200 / REMARK 250)。

示例 (conda activate esmbind):
  CUDA_VISIBLE_DEVICES=<空闲卡> python cond_halluc.py \
      --init-probs-pt outputs/3RRQ_cond_step61.probs.pt --init-lane 0 \
      --target-name 3RRQ_single --max-steps 60 --tag dplm_s61
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

_HERE = Path(__file__).resolve().parent
ENGINE_DIR = (_HERE.parent / "refrepos" / "esmfold2-hallucination").resolve()
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import run_stage1 as rs1  # noqa: E402  (配方/data 预设, 只读)

ENGINE_MD5_FILES = ("esmcp/binder_design.py", "ipsae.py")
ENGINE_DIR_FOLD = ENGINE_DIR  # fold_complex 也用同一路径


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


# ---- 早停接口 (阈值占位, 待讨论确认) ----


def install_init_injection(bd, init_probs: torch.Tensor, source: str):
    """wrap initialize_pgd_probabilities: 状态替换为 DPLM 候选矩阵的投影.

    init_probs: [L, 20] (FT 列序, 与引擎 AA_DIMS 顺序一致) 或 [B, L, 20].
    """
    import torch
    orig = bd.initialize_pgd_probabilities

    def inj_init(binder_sequence, gradient_mask, batch_size=1):
        x0, proj_mask = orig(binder_sequence, gradient_mask,
                             batch_size=batch_size)
        x = init_probs.to(device=x0.device, dtype=x0.dtype)
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        assert x.shape == tuple(x0.shape), (
            f"注入矩阵形状 {tuple(x.shape)} 与引擎初始化 {tuple(x0.shape)} 不符 "
            f"(binder 长度须与 DPLM 候选矩阵一致)"
        )
        x = bd.project_simplex(x, proj_mask)  # Cys/固定位由掩码单纯形约束
        print(f"[condhall] 初始单纯形 <- {source} "
              f"(project_simplex 到引擎掩码单纯形; 动量链从注入态出发)")
        return x, proj_mask

    bd.initialize_pgd_probabilities = inj_init


# ---- CLI ----


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DPLM-2 Bit 条件化 hallucination 接续 (默认模式 + 早停接口)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--init-probs-pt", required=True,
                   help="DPLM 候选概率矩阵 (dplm2bit_cond --save-probs 的 .pt: "
                        "用 final_prob; 或裸 tensor [L,20]/[N,L,20])")
    p.add_argument("--init-lane", type=int, default=0,
                   help="多 lane 候选矩阵取第几条 (batch_size=1, 4090 安全)")
    p.add_argument("--probs-key", default="final_prob",
                   help="dict 输入时取的键 (final_prob / step_probs)")
    p.add_argument("--probs-step", type=int, default=None,
                   help="probs-key=step_probs 时取第几步 (缺省末步)")
    p.add_argument("--target-name", default="3RRQ_single")
    p.add_argument("--target-sequence", default=None)
    p.add_argument("--target-hotspot-ids", nargs="*", default=None)
    p.add_argument("--no-hotspots", action="store_true")
    p.add_argument("--binder-sequence", default=None,
                   help="自定义 binder prompt ('#'=可变); 缺省按矩阵长度自动 "
                        "构造全可变 prompt, 长度必须与矩阵一致")
    p.add_argument("--is-antibody", choices=["auto", "true", "false"],
                   default="false",
                   help="缺省 false: auto 依赖 ANARCI/hmmscan (本机未装), 且 "
                        "全可变 prompt 的抗体检测无意义; 抗体 framework 显式传 true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=150,
                   help="优化步数上限 (早停可提前; 运行时改写 bd.STEPS)")
    p.add_argument("--epitope-contact-distance", type=float, default=12.0)
    p.add_argument("--epitope-weight", type=float, default=None)
    # ---- 早停 (定标工作点 2026-12-10: loss 稳定 AND 运动衰减, plm 暂取消) ----
    p.add_argument("--es-keys", nargs="*",
                   default=["intra_contact_loss", "inter_contact_loss"],
                   help="早停监控的 loss 键 (合取: 全部稳定才计一次; 相位无关"
                        "键; plm 已暂取消, 传回即可恢复)")
    p.add_argument("--es-window", type=int, default=5)
    p.add_argument("--es-rel-delta", type=float, default=0.05,
                   help="相邻窗口均值相对变化阈值 (暂定 0.05)")
    p.add_argument("--es-abs-delta", type=float, default=None,
                   help="绝对变化阈值 (未设=仅用相对)")
    p.add_argument("--es-patience", type=int, default=2)
    p.add_argument("--es-min-steps", type=int, default=0,
                   help="早停起始检查步 (2026-12-11 暂取消: 默认 0 = 无下限, "
                        "早停点仅由 loss 稳定 + 运动衰减判据定位; 旧定标值 "
                        "100, 恢复传 --es-min-steps 100)")
    p.add_argument("--es-move-abs", type=float, default=0.055,
                   help="运动衰减绝对阈值: 近 move-window 步 rel_disp 均值"
                        "低于它才允许触发 (绝对值语义; 2026-12-10 定标 0.055)")
    p.add_argument("--es-move-window", type=int, default=20,
                   help="运动衰减判定窗口 (步)")
    p.add_argument("--es-pick-window", type=int, default=20,
                   help="窗口择优步数 (早停触发后对最后 N 步动量外推点补测 "
                        "iPTM 取最优; 跑满时用引擎尾窗原版择优)")
    p.add_argument("--es-disable", action="store_true",
                   help="禁用早停 (跑满 --max-steps; 定标用)")
    # ---- 失败候选闸门 (2026-12-17 语义: 触发=弃案不择优, 精度优先 ——
    #      漏报崩溃可容忍, 错报扼杀成功设计不可容忍; 阈值经 118 run 案例
    #      池重定标, test/failure_gate_recal/GATE_RECAL.md) ----
    p.add_argument("--gate-disable", action="store_true",
                   help="禁用失败候选闸门 (step 10 绝对水平 AND 判定)")
    p.add_argument("--gate-intra", type=float, default=3.0,
                   help="检查点 (step 10) intra 10 步窗口均值阈值")
    p.add_argument("--gate-glob", type=float, default=0.35,
                   help="检查点 (step 10) glob 10 步窗口均值阈值")
    # ---- 环境/输出 ----
    p.add_argument("--hero-critics", nargs="*", default=None)
    p.add_argument("--no-patch-a", action="store_true")
    p.add_argument("--online", action="store_true")
    p.add_argument("--no-monitor", action="store_true")
    p.add_argument("--output-dir", default=str(_HERE / "outputs"))
    p.add_argument("--tag", default=None)
    return p.parse_args()


def _jsonable(obj):
    import numpy as np
    import torch

    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if torch.is_tensor(obj):
        return f"<tensor shape={list(obj.shape)} dtype={obj.dtype}>"
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return f"<{type(obj).__name__}>"


def main() -> None:
    args = parse_args()
    if args.no_monitor:
        raise SystemExit("--no-monitor 不支持: 终态单纯形取自监控逐步状态")
    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    import esmcp.binder_design as bd
    from halluc_monitor import (LossMonitor, install_hooks, RunSignal,
                                EarlyStopConfig, EarlyStopper,
                                FailureGateConfig, FailureGate)

    if not args.no_patch_a:
        rs1.apply_patch_a()

    bd.STEPS = args.max_steps
    print(f"[condhall] bd.STEPS -> {args.max_steps} (上限; 早停可提前)")
    if args.epitope_weight is not None:
        bd.LOSS_WEIGHTS["epitope"] = args.epitope_weight
    if args.hero_critics is None:
        bd.ESMFold2Design.hero_critic_hf_paths = list(rs1.HERO_DEFAULT_4090)
    elif args.hero_critics != ["all"]:
        bd.ESMFold2Design.hero_critic_hf_paths = list(args.hero_critics)

    # ---- 靶 + 热点 (run_halluc 同构) ----
    target_sequence = args.target_sequence
    if args.target_name in rs1.DATA_PRESETS:
        fasta, chain_order = rs1.DATA_PRESETS[args.target_name]
        chains = rs1.fasta_chains(rs1.DATA_DIR / fasta)
        target_sequence = "|".join(chains[c] for c in chain_order)
        print(f"[condhall] data/ 预设 {args.target_name}: 链序 {chain_order}")
    elif target_sequence is None and args.target_name not in bd.TARGET_SEQUENCES:
        raise SystemExit(f"{args.target_name!r} 非预设靶; 请传 --target-sequence.")
    hotspots = args.target_hotspot_ids
    if hotspots is None and not args.no_hotspots \
            and args.target_name in rs1.DATA_PRESETS:
        hotspots = rs1.load_preset_hotspots(args.target_name.split("_")[0])
        print(f"[condhall] 默认模式: 自动装载 preset 热点 {hotspots}")
    if not hotspots:
        print("[condhall] 警告: 无热点 -> inter=full_coverage, "
              "fold_rescue=off, 偏离默认模式")

    # ---- DPLM 候选概率矩阵 ----
    blob = torch.load(args.init_probs_pt, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and args.probs_key in blob:
        t = blob["step_probs"] if args.probs_key == "step_probs" else blob[args.probs_key]
        if args.probs_key == "step_probs":
            t = t[-1] if args.probs_step is None else t[args.probs_step]
        source = f"{args.init_probs_pt}:{args.probs_key}" + (
            f"[{args.probs_step}]" if args.probs_key == "step_probs" else "")
    else:
        t = blob
        source = args.init_probs_pt
    if t.dim() == 3:
        t = t[args.init_lane]
    p_init = t.float().cpu()  # [L, 20] FT 列序
    L = p_init.shape[0]
    print(f"[condhall] 注入源 {source}: lane {args.init_lane}, "
          f"L={L}, 行和 {p_init.sum(-1).mean():.4f}")

    binder_sequence = args.binder_sequence
    if binder_sequence is None:
        binder_sequence = "#" * L
    elif len(binder_sequence) != L:
        raise SystemExit(f"--binder-sequence 长度 {len(binder_sequence)} "
                         f"≠ 注入矩阵长度 {L}")
    is_antibody = {"auto": None, "true": True, "false": False}[args.is_antibody]

    run_name = (f"{args.target_name}_condhall_L{L}_seed{args.seed}"
                f"{'_hs' if hotspots else ''}")
    if args.tag:
        run_name += f"_{args.tag}"
    run_dir = Path(args.output_dir) / run_name

    es_cfg = EarlyStopConfig(
        keys=tuple(args.es_keys), window=args.es_window,
        rel_delta=(None if args.es_disable else args.es_rel_delta),
        abs_delta=(None if args.es_disable else args.es_abs_delta),
        patience=args.es_patience, min_steps=args.es_min_steps,
        move_abs=(None if args.es_disable else args.es_move_abs),
        move_window=args.es_move_window,
    )
    print(f"[condhall] 早停: {'启用 ' + str({k: v for k, v in es_cfg.as_dict().items() if k != 'keys'}) if es_cfg.enabled else '禁用 (阈值占位未设)'}")

    # ---- 失败候选闸门 (绝对水平 AND 判定; 独立于早停, --es-disable 仍生效) ----
    gate = None
    if not args.gate_disable:
        gate_cfg = FailureGateConfig(checkpoints={
            10: {"intra_contact_loss": args.gate_intra,
                 "glob_loss": args.gate_glob},
        })
        gate = FailureGate(gate_cfg)
        print(f"[condhall] 失败候选闸门: 检查点 {gate_cfg.checkpoints} "
              f"(窗口 {gate_cfg.window} 均值 AND 超阈; 阈值 provisional "
              f"—— 失败样本 n=1, 阈值随新案例修订)")
    else:
        print("[condhall] 失败候选闸门: 禁用")

    t0 = time.time()
    design = bd.ESMFold2Design()
    design.load(use_scaling_critics=False)
    print(f"[condhall] 模型加载完成 {time.time() - t0:.0f}s")

    # ---- 钩子 ----
    monitor = None
    if not args.no_monitor:
        from halluc_monitor import (LossMonitor, install_hooks, RunSignal,
                            EarlyStopConfig, EarlyStopper,
                            FailureGateConfig, FailureGate)

        monitor = LossMonitor(run_dir, batch_size=1, run_label=run_name,
                              expect_steps=bd.STEPS)
        monitor.config = {
            "target_name": args.target_name, "seed": args.seed,
            "hotspots": hotspots, "optimizer": "pgd", "steps": bd.STEPS,
            "init_source": source, "init_lane": args.init_lane,
            "early_stop": es_cfg.as_dict(),
            "engine_md5": {f: _md5(ENGINE_DIR / f) for f in ENGINE_MD5_FILES},
        }
        install_hooks(bd, monitor)
        print(f"[condhall] LossMonitor 已挂接 -> {monitor._jsonl_path}")

    install_init_injection(bd, p_init, source)

    stopper = EarlyStopper(es_cfg)
    _pgd_monitor_wrapped = bd.pgd_update  # monitor 内层包装

    def es_pgd(x, x_prev, structure_grad, plm_grad, **kw):
        res = _pgd_monitor_wrapped(x, x_prev, structure_grad, plm_grad, **kw)
        if monitor is not None and monitor.records:
            rec = monitor.records[-1]
            rd = rec.get("rel_disp") or []
            move = sum(rd) / len(rd) if rd else None  # 本步相对位移批均值
            mean_losses = {k: sum(v) / len(v)
                           for k, v in rec["losses"].items()}
            if gate is not None:
                gate_hit = gate.push(mean_losses)
                if gate_hit is not None:
                    raise RunSignal(
                        f"step {gate_hit['step']}: 失败候选闸门触发 "
                        f"(绝对水平 {gate_hit['values']} 全部超过 "
                        f"{gate_hit['thresholds']})",
                        {"reason": "candidate_failed", **gate_hit},
                    )
            if stopper.push(mean_losses, move=move):
                sr = stopper.stop_reason
                raise RunSignal(
                    f"step {sr['step']}: loss 趋稳 + 运动衰减 "
                    f"(streak={sr['streak']}, move_mean={sr.get('move_mean')})"
                )
        return res

    bd.pgd_update = es_pgd  # 外层包装 (monitor 包装之外), 每步完整结束后判定

    # ---- 窗口择优 (2026-12-10 用户确认方案 C: 触发后补测) ----
    # 优化全程不做流式置信度计算。架构依据 (模型源码已核实):
    # distogram_logits 由 trunk z 直接输出 (采样前), num_sampling_steps 只进
    # diffusion head (no_grad), confidence head 输入全部 detach —— 优化信号
    # (distogram + plm) 与置信度读数完全解耦, 路径与定标轨迹一致。
    # 读数只在两处产生:
    #   跑满: 引擎自身尾窗 (step >= STEPS-20, sampling=50) 的原版择优;
    #   早停: 触发后对窗口态重建动量外推点补测 (sampling=50/seed+step 同款)。
    iptm_trace: list[dict] = []
    _sig_ref = {"model": None, "target_one_hot": None}
    _orig_fold_fdg = bd.fold_and_get_distogram

    def fdg_teed(*a, **kw):
        cur_step = len(monitor.records)  # 折叠发生在该步 loss 计算期
        if _sig_ref["model"] is None and a:
            _sig_ref["model"] = a[0]
            _sig_ref["target_one_hot"] = (
                a[2] if len(a) > 2 else kw.get("target_one_hot")
            )
        out = _orig_fold_fdg(*a, **kw)
        if (a and a[0] is _sig_ref["model"] and cur_step < bd.STEPS
                and out.get("iptm") is not None):
            # 仅捕获优化过程中信号模型自身的读数 (引擎尾窗); 排除
            # score_critic 的 hero 终评 (post-hoc 补测读数单独记录)
            iptm_trace.append({
                "step": cur_step,  # 折叠对象 = 该步动量外推点
                "iptm": float(out["iptm"]),
                "ptm": (float(out["ptm"]) if out.get("ptm") is not None
                        else None),
            })
        return out

    bd.fold_and_get_distogram = fdg_teed

    # ---- 引擎循环 (早停经信号中断) ----
    stopped_early = False
    gate_fired = False
    engine_result = None
    try:
        engine_result = design.design(
            target_name=args.target_name,
            binder_name="condhall",
            target_sequence=target_sequence,
            binder_sequence=binder_sequence,
            is_antibody=is_antibody,
            seed=args.seed,
            batch_size=1,
            target_hotspot_ids=hotspots,
            epitope_contact_distance=args.epitope_contact_distance,
            inter_loss_mode=None,        # auto: 热点任务 -> hotspot_neighborhood
            fold_rescue_schedule=None,   # auto: 热点任务 -> True (默认模式)
            optimizer="pgd",
        )
        print("[condhall] 引擎循环正常跑满 (早停未触发)")
    except RunSignal as e:
        stopped_early = True
        # 2026-12-17 用户语义: 闸门触发 (candidate_failed) = 弃案, 与 ES
        # 停机 (触发后补测择优) 分流 —— 崩溃设计择优没有价值
        gate_fired = getattr(e, "info", {}).get("reason") == "candidate_failed"
        print(f"[condhall] {'闸门弃案' if gate_fired else '早停'}触发: {e}")
    finally:
        bd.pgd_update = _pgd_monitor_wrapped  # 还原 (防重复包装)
        bd.fold_and_get_distogram = _orig_fold_fdg  # 还原 (终评不进 trace)

    n_steps = len(monitor.records) if monitor is not None else None
    print(f"[condhall] 实际执行 {n_steps} 步 (上限 {bd.STEPS}, "
          f"早停={'是' if stopped_early else '否'})")

    # ---- 终态 -> 序列 -> 终评 (窗口择优: 早停触发后补测 / 跑满用引擎尾窗) ----
    assert monitor is not None and monitor.states, "无监控状态可取"
    from esm.models.esmfold2.constants import PROTEIN_3TO1

    n_exec = len(monitor.states)
    underlying_state = monitor.states[-1]
    final_x = None
    pick_info = None

    if stopped_early and not gate_fired and _sig_ref["model"] is not None:
        # 方案 C: 触发后补测 —— 最后 pick_window 步的动量外推点用信号模型
        # 尾窗同款精测折叠 (num_loops=1/sampling=50/confidence/seed+step),
        # 取 iPTM 最优; 优化路径零扰动 (全程 sampling=1 distogram 折叠)
        remeasure: list[dict] = []
        t_lo = max(2, n_exec - args.es_pick_window + 1)
        sig_model = _sig_ref["model"]
        tho = _sig_ref["target_one_hot"]
        dev = (tho.device if tho is not None
               else next(sig_model.parameters()).device)
        with torch.no_grad():
            for t in range(t_lo, n_exec + 1):
                x1 = monitor.states[t - 1][0].float()
                x0 = monitor.states[t - 2][0].float()
                ext = (x1 + bd.PGD_MOMENTUM * (x1 - x0)).unsqueeze(0).to(dev)
                res = _orig_fold_fdg(
                    sig_model, target_sequence, tho, ext,
                    num_loops=1, num_sampling_steps=50,
                    calculate_confidence=True, seed=args.seed + t,
                )
                if res.get("iptm") is not None:
                    remeasure.append({
                        "step": t,
                        "iptm": float(res["iptm"]),
                        "ptm": (float(res["ptm"]) if res.get("ptm") is not None
                                else None),
                        "posthoc": True,
                    })
        iptm_trace.extend(remeasure)
        if remeasure:
            best = max(remeasure, key=lambda e: e["iptm"])
            t_best = int(best["step"])
            x1 = monitor.states[t_best - 1][0].float()
            x0 = monitor.states[t_best - 2][0].float()
            final_x = (x1 + bd.PGD_MOMENTUM * (x1 - x0)).unsqueeze(0)
            underlying_state = monitor.states[t_best - 1]
            pick_info = {"source": "posthoc_remeasure",
                         "picked_step": t_best,
                         "picked_iptm": best["iptm"],
                         "pick_window": args.es_pick_window,
                         "n_remeasured": len(remeasure)}
            print(f"[condhall] 补测择优: step {t_best} iPTM={best['iptm']:.4f} "
                  f"({len(remeasure)} 次精测折叠)")
    elif engine_result is not None:
        # 跑满: 直接采用引擎自身尾窗择优结果 (原机制原样, confidence 已在
        # 引擎尾窗逐步计算), 序列 = 尾窗 iPTM 最优步的设计
        best_sequences, _traj, critic_results = engine_result
        hero_entry = next((r for r in critic_results
                           if not r.get("is_scaling_critic")), None)
        if hero_entry is not None:
            seq_tail = hero_entry["designed_sequence"].split("|")[-1]
            final_x = bd.sequence_to_one_hot(seq_tail)[..., 2:22]
            if final_x.dim() == 2:
                final_x = final_x.unsqueeze(0)
            pick_info = {"source": "engine_tail_pick",
                         "picked_iptm": hero_entry.get("iptm")}
            print(f"[condhall] 引擎尾窗择优 (跑满): iPTM={hero_entry.get('iptm')}")
    if stopped_early and gate_fired:
        pick_info = {"source": "gate_discard",
                     "note": "闸门弃案: 触发=崩溃判定, 不做尾窗补测择优"}
        print("[condhall] 闸门弃案: 跳过补测择优 (终态=末态, hero 终评留痕)")

    if final_x is None:
        final_x = underlying_state  # 兜底: 末态
    seq = "".join(
        PROTEIN_3TO1[bd.TOKENS[int(t) + 2]]
        for t in final_x[0].argmax(dim=-1).tolist()
    )
    print(f"[condhall] 终态序列 ({len(seq)} aa): {seq[:60]}...")

    torch.cuda.empty_cache()
    from fold_complex import fold_complex as _fold

    hero_name = bd.ESMFold2Design.hero_critic_hf_paths[0]
    hero_model = design.hf_critic_models[hero_name]
    design_onehot = bd.sequence_to_one_hot(seq)[..., 2:22]
    fold_res = _fold(
        hero_model, target_sequence, design_onehot.to("cuda"), binder_seq=seq,
        is_antibody=bool(is_antibody) if is_antibody is not None else False,
        seed=args.seed,
    )
    mts = fold_res["metrics"]
    print(f"[condhall] 终评 ({hero_name}): iPTM={mts['iptm']:.4f} "
          f"pair={mts.get('pair_chains_iptm') or float('nan'):.4f} "
          f"ipSAE={mts.get('ipsae') or float('nan'):.4f}")

    # ---- 落盘 ----
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "sequences.fasta").write_text(
        f">{run_name}\n{seq}\n" + f">{run_name}_full_complex\n"
        f"{target_sequence}|{seq}\n"
    )
    torch.save({"state": underlying_state, "extrapolated_design": final_x,
                "optimizer": "pgd", "picked": pick_info},
               run_dir / "final_state.pt")
    if monitor is not None:
        monitor.finalize()
    (run_dir / "early_stop.json").write_text(json.dumps(
        {"config": es_cfg.as_dict(),
         "enabled": es_cfg.enabled, "stopped_early": stopped_early,
         "stop_reason": stopper.stop_reason,
         "n_steps_executed": n_steps,
         "pick": pick_info,
         "failure_gate": ({"fired": gate.fired,
                           "decisions": gate.decisions} if gate is not None
                          else "disabled"),
         "decisions": stopper.decisions,
         "iptm_trace": iptm_trace,
         "iptm_trace_note": ("信号模型 iPTM 读数 (step=折叠所属优化步, 折叠"
                             "对象=该步动量外推点, sampling=50 精测; "
                             "posthoc=True = 早停触发后补测, 其余=引擎尾窗)"
                             if iptm_trace else "无")},
        ensure_ascii=False, indent=2))
    engine_tail_best = None
    if engine_result is not None:
        best_sequences, _traj, critic_results = engine_result
        hero_entry = next((r for r in critic_results
                           if not r.get("is_scaling_critic")), None)
        if hero_entry is not None:
            engine_tail_best = {
                "sequence": hero_entry["designed_sequence"].split("|")[-1],
                "iptm": hero_entry.get("iptm"),
                "pair_chains_iptm": hero_entry.get("pair_chains_iptm"),
                "ipsae": hero_entry.get("ipsae"),
                "note": "引擎尾窗 (最后 20 步) iPTM 择优 + Hero Critic 终评",
            }
    (run_dir / "run_config.json").write_text(json.dumps({
        "args": vars(args),
        "mode": {"optimizer": "pgd",
                 "inter_loss_mode": "auto->hotspot_neighborhood" if hotspots
                 else "auto->full_coverage",
                 "fold_rescue": "auto->True" if hotspots else "auto->False",
                 "init_source": source, "init_lane": args.init_lane,
                 "binder_len": L, "stopped_early": stopped_early,
                 "n_steps": n_steps,
                 "early_stop_cfg": es_cfg.as_dict(),
                 "failure_gate_fired": (bool(gate.fired)
                                        if gate is not None else False),
                 "engine_tail_best": engine_tail_best},
        "recipe_source": "refrepos/esmfold2-hallucination 配方 (同 run_halluc); "
                         "钩子: 初始单纯形注入 + LossMonitor + 早停信号",
        "engine": {"path": str(ENGINE_DIR), "source_repo": rs1.SOURCE_REPO,
                   "source_commit": rs1.SOURCE_COMMIT,
                   "md5": {f: _md5(ENGINE_DIR / f) for f in ENGINE_MD5_FILES}},
        "elapsed_s": time.time() - t0,
        "final_fold": {k: _jsonable(v) for k, v in mts.items()},
        "final_sequence": seq,
    }, ensure_ascii=False, indent=2))
    pdb_dir = run_dir / "pdbs"
    pdb_dir.mkdir(exist_ok=True)
    (pdb_dir / f"{hero_name}__final.pdb").write_text(fold_res["annotated_pdb"])
    print(f"[condhall] 完成 {time.time() - t0:.0f}s -> {run_dir}")


if __name__ == "__main__":
    main()
