#!/usr/bin/env python3
"""
Stage 1 (ESMFold2 hallucination binder design) 独立运行脚本 — 本地单卡配方。

复现参考项目 /home/taoyr/projects/pipeline 的 Stage 1: ESMFold2 梯度设计。
引擎文件为该项目 git HEAD fd2cd23 的逐字节副本 (见 README.md 来源表):
  esmcp/binder_design.py   ← pipeline/esmcp/binder_design.py   (设计引擎)
  ipsae.py                 ← pipeline/ipsae.py                 (ipSAE 度量)

本地运行配方 (取自参考项目已跑通的测试脚本, 引擎文件零改动):
  - HF_HUB_OFFLINE=1: 权重全在本地 HF 缓存 ~/.cache/huggingface/hub
    (参考项目 test/e2e/run_e2e.py:26 与 test/module_tests/diag_*.py 同款)
  - Hero critics 限 1 个 (ESMFold2-Experimental-Cutoff2025): 显存 ~20-22GB,
    单张 4090 可容 (run_e2e.py:50-52 补丁; 4 个全载会超 24GB)
  - Patch A (run_e2e.py:54-68): transformers fork 的
    Transition._addmm_residual 位于 autocast 区块外的采样后处理链,
    bf16 激活 × fp32 权重在此裸撞 (eager/compile 双崩), 包一层 autocast
    bf16 修复 —— 本地 GPU 必需
  - 测试靶 3RRQ/4ZQK: data/ 副本 (FASTA + hotspot.txt)

使用 (conda env esmbind)
════════════════════════
  # 冒烟: 5 步快跑验证链路 (约 1 分钟 + 模型加载)
  CUDA_VISIBLE_DEVICES=0 python run_stage1.py --steps 5 --tag smoke

  # 标准设计: 3RRQ 单链靶 (无热点), 默认 pgd 优化器, 150 步 (~15 分钟)
  CUDA_VISIBLE_DEVICES=0 python run_stage1.py --target-name 3RRQ_single

  # 热点引导: 4ZQK 多链靶 + preset 热点 (B:S30 A:E28)
  CUDA_VISIBLE_DEVICES=0 python run_stage1.py --target-name 4ZQK_multi \
      --target-hotspot-ids B:S30 A:E28

  # 对照实验: 旧 biohub logit-SGD 臂
  CUDA_VISIBLE_DEVICES=0 python run_stage1.py --target-name 3RRQ_single \
      --optimizer biohub --tag biohub

输出 (output_dir/<target>_<binder>_seed<seed>[_hs][_<tag>]/)
════════════════════════════════════════════════════════════
  run_config.json      本次运行参数 + 源文件溯源 (md5)
  sequences.fasta      最优设计序列 (full complex 与 binder-only 两种记录)
  design_summary.json  各 critic 条目的全部标量指标
  trajectory.pt        逐步损失/指标轨迹 (torch.save, CPU tensor)
  final_state.pt       设计终态软序列 (pgd: 单纯形概率 / biohub: logits)
  pdbs/*.pdb           Hero Critic 带 REMARK 250 质量标注的 PDB
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

# ── 确保本目录可导入 (binder_design.score_critic 运行时
#    `from ipsae import compute_ipsae`, ipsae.py 在本目录根) ──────────
_here = Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

SOURCE_REPO = "/home/taoyr/projects/pipeline"
SOURCE_COMMIT = "fd2cd23"  # "default optimizer pgd"
# 逐字节副本清单 (md5 溯源; 运行时写进 run_config.json)
COPIED_FILES = [
    "esmcp/binder_design.py",
    "ipsae.py",
    "data/rcsb_pdb_3RRQ.fasta",
    "data/rcsb_pdb_4ZQK.fasta",
    "data/hotspot.txt",
]
RECIPE_SOURCE = (
    "本地运行配方: pipeline/test/e2e/run_e2e.py (HF offline + hero 限 1 + "
    "Patch A) 与 pipeline/test/module_tests/diag_pgd_optimizer.py (design 调用)"
)

DATA_DIR = _here / "data"
# 与 run_e2e.TASKS 同款: 链顺序决定 asym_id → pipeline 链名 A,B,...
# (4ZQK FASTA 中 Chain B 记录在前, chain_order 显式排序规避 B→A 错位)
DATA_PRESETS = {
    "3RRQ_single": ("rcsb_pdb_3RRQ.fasta", ["A"]),
    "4ZQK_multi": ("rcsb_pdb_4ZQK.fasta", ["A", "B"]),  # PD-L1|PD-1 顺序
}
# 单张 4090 的 hero 配置 (run_e2e.py 同款): 省 3 个 fp32 hero 头 (~4.2GB×3)
HERO_DEFAULT_4090 = ["ESMFold2-Experimental-Cutoff2025"]


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1: ESMFold2 hallucination binder design (本地单卡)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--target-name", default="3RRQ_single",
                        help="data/ 预设 (3RRQ_single/4ZQK_multi), 引擎预设靶名 "
                             "(pd-l1/cd45/ctla4/egfr/pdgfr), 或自定义名")
    parser.add_argument("--binder-name", default="minibinder",
                        help="预设 binder 模板 (minibinder/抗体 framework), 或自定义名")
    parser.add_argument("--target-sequence", default=None,
                        help="自定义靶序列, 多链用 '|' 拼接; data/ 预设或引擎预设靶时禁止传入")
    parser.add_argument("--binder-sequence", default=None,
                        help="自定义 binder prompt, '#' 为可变位置; 预设 binder 名时禁止传入")
    parser.add_argument("--is-antibody", choices=["auto", "true", "false"],
                        default="auto", help="抗体标志 (影响 ESMC 正则权重 0.05/0.15 与 CDR proxy)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="4090 显存约束, 保持 1 (e2e 同款)")
    parser.add_argument("--target-hotspot-ids", nargs="*", default=None,
                        help="链限定热点, 如 B:S30 A:E28 (<chain>:<residue><idx>, "
                             "链内 1-indexed); 指定后自动启用 epitope loss + "
                             "邻域 inter + fold-rescue (auto 语义)")
    parser.add_argument("--epitope-contact-distance", type=float, default=12.0)
    parser.add_argument("--optimizer", choices=["biohub", "pgd"], default="pgd",
                        help="序列更新规则: pgd = 单纯形投影梯度下降 (默认); "
                             "biohub = 旧 logit-SGD + 余弦温度退火 (显式回退)")
    parser.add_argument("--inter-loss-mode",
                        choices=["auto", "full_coverage", "hotspot_neighborhood"],
                        default="auto",
                        help="inter contact loss 域: auto = 热点任务走邻域分支")
    parser.add_argument("--fold-rescue-schedule", choices=["auto", "on", "off"],
                        default="auto",
                        help="fold-rescue 三阶段权重调度: auto = 热点任务默认启用")
    parser.add_argument("--steps", type=int, default=None,
                        help="覆盖优化步数 (运行时改写模块常量 bd.STEPS, 引擎默认 150); "
                             "冒烟测试用, 如 --steps 5")
    parser.add_argument("--epitope-weight", type=float, default=None,
                        help="覆盖 epitope loss 权重 (运行时改写 bd.LOSS_WEIGHTS, "
                             "引擎默认 0.5; e2e --epitope-weight 同款)")
    parser.add_argument("--use-scaling-critics", action="store_true",
                        help="启用 15 个 scaling critics 诊断 (瞬态显存峰 ~+25GB/critic, "
                             "4090 不可容; pipeline 默认关闭)")
    parser.add_argument("--hero-critics", nargs="*", default=None,
                        help=f"Hero Critic 列表 (默认单卡配置 {HERO_DEFAULT_4090}); "
                             "传 'all' 使用引擎默认 4 个 (需 >24GB 显存)")
    parser.add_argument("--no-patch-a", action="store_true",
                        help="跳过 Patch A (本地 GPU 默认必需; 仅上游 Modal 环境 "
                             "或有朝一日 fork 修复后关闭)")
    parser.add_argument("--online", action="store_true",
                        help="不设 HF_HUB_OFFLINE (默认离线, 权重全在本地缓存)")
    parser.add_argument("--output-dir", default="./outputs")
    parser.add_argument("--tag", default=None, help="输出目录名后缀")
    return parser.parse_args()


def _resolve_cli(value: str | None):
    """CLI 字符串 → 引擎参数 (auto → None, 引擎内解析)。"""
    if value is None or value == "auto":
        return None
    if value == "on":
        return True
    if value == "off":
        return False
    return value


# ---- data/ 预设 (run_e2e.load_target / load_hotspots 同款) ----


def fasta_chains(p: Path) -> dict[str, str]:
    """解析 FASTA 的 ``|Chain X|`` 记录, 去掉 X 残基。"""
    from Bio import SeqIO

    out: dict[str, str] = {}
    for r in SeqIO.parse(p, "fasta"):
        m = re.search(r"\|Chain (\S+)\|", r.description)
        out[m.group(1)] = str(r.seq).replace("X", "")
    return out


def load_preset_hotspots(pdb_key: str) -> list[str]:
    """hotspot.txt: 偶数行 = PDB 名, 奇数行 = 空格分隔热点列表。"""
    lines = (DATA_DIR / "hotspot.txt").read_text().split("\n")
    table = {
        lines[i].strip(): lines[i + 1].split()
        for i in range(0, len(lines) - 1, 2)
    }
    return table[pdb_key]


# ---- Patch A (run_e2e.py:54-68 原样移植, 不改引擎文件) ----


def apply_patch_a() -> None:
    """Transition._addmm_residual 包 autocast bf16。

    该方法位于 autocast 区块之外的采样后处理链 (experimental:1079 →
    common:2716 → 2673), bf16 激活 × fp32 权重在此裸撞 (compile 期
    inductor pad_mm 基准测试与 eager 均崩)。包一层 autocast bf16 让
    addmm 两侧自动转换, 语义与模型其余部分的 autocast 契约一致。
    """
    import torch
    from transformers.models.esmfold2 import modeling_esmfold2_common as _common

    orig = _common.Transition._addmm_residual

    def _addmm_residual_ac(self, x, hidden):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return orig(self, x, hidden)

    _common.Transition._addmm_residual = _addmm_residual_ac


def _jsonable(obj):
    """递归转为 JSON 可序列化 (numpy 标量 → python 标量; tensor 只记形状)。"""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, torch.Tensor):  # noqa: F821  (main 内已导入)
        return f"<tensor shape={list(obj.shape)} dtype={obj.dtype}>"
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return f"<{type(obj).__name__}>"


def save_outputs(run_dir: Path, args: argparse.Namespace, best_sequences,
                 trajectory, critic_results, elapsed_s: float) -> None:
    import torch

    run_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir = run_dir / "pdbs"
    pdb_dir.mkdir(exist_ok=True)

    # run_config.json — 参数 + 溯源
    config = {
        "args": vars(args),
        "auto_resolved_inside_design_binder": (
            "inter_loss_mode/fold_rescue_schedule 传 None 时引擎内按热点任务解析"
        ),
        "recipe_source": RECIPE_SOURCE,
        "elapsed_s": elapsed_s,
        "provenance": {
            "source_repo": SOURCE_REPO,
            "source_commit": SOURCE_COMMIT,
            "copied_files": {f: {"md5": _md5(_here / f)} for f in COPIED_FILES},
        },
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False)
    )

    # sequences.fasta — full complex + binder-only
    fasta_lines: list[str] = []
    for b, seq in enumerate(best_sequences):
        header = f">{args.target_name}_{args.binder_name}_seed{args.seed}_b{b}"
        fasta_lines += [header, seq]
        fasta_lines += [f"{header}_binder_only", seq.split("|")[-1]]
    (run_dir / "sequences.fasta").write_text("\n".join(fasta_lines) + "\n")

    # design_summary.json — 全部标量指标 (排除 complex/pdb/大 tensor)
    summary = []
    for entry in critic_results:
        record = {
            k: _jsonable(v)
            for k, v in entry.items()
            if k not in ("complex", "annotated_pdb", "logits")
        }
        record["annotated_pdb_saved"] = entry.get("annotated_pdb") is not None
        summary.append(record)
    (run_dir / "design_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )

    # trajectory.pt / final_state.pt
    torch.save(trajectory, run_dir / "trajectory.pt")
    final_state: dict[int, torch.Tensor] = {}
    for entry in critic_results:
        b = entry.get("batch_idx")
        if "logits" in entry and b is not None and b not in final_state:
            final_state[b] = entry["logits"]
    if final_state:
        torch.save(
            {"optimizer": args.optimizer,
             "state": torch.stack([final_state[b] for b in sorted(final_state)])},
            run_dir / "final_state.pt",
        )

    # pdbs/*.pdb — Hero Critic REMARK 250 标注 PDB
    for entry in critic_results:
        pdb_text = entry.get("annotated_pdb")
        if not pdb_text:
            continue
        name = f"{entry['critic_name']}__b{entry['batch_idx']}.pdb"
        (pdb_dir / name).write_text(pdb_text)


def main() -> None:
    args = parse_args()

    # ---- 本地运行环境 (必须在引擎 import 前落定) ----
    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 权重全在本地缓存

    import torch
    import esmcp.binder_design as bd

    if not args.no_patch_a:
        apply_patch_a()

    # ---- 运行时常量覆盖 (只改模块属性, 引擎文件逐字节不动) ----
    if args.steps is not None:
        bd.STEPS = args.steps
        print(f"[Stage1] bd.STEPS -> {args.steps} (运行时覆盖, 引擎默认 150)")
    if args.epitope_weight is not None:
        bd.LOSS_WEIGHTS["epitope"] = args.epitope_weight
        print(f"[Stage1] LOSS_WEIGHTS['epitope'] -> {args.epitope_weight} "
              f"(运行时覆盖, 引擎默认 0.5)")

    # ---- Hero Critic 配置 (类属性覆盖, run_e2e.py 同款) ----
    if args.hero_critics is None:
        bd.ESMFold2Design.hero_critic_hf_paths = list(HERO_DEFAULT_4090)
    elif args.hero_critics == ["all"]:
        pass  # 引擎默认 4 个 (需 >24GB 显存)
    else:
        bd.ESMFold2Design.hero_critic_hf_paths = list(args.hero_critics)

    # ---- 靶解析: data/ 预设 → 显式序列 → 引擎预设 ----
    target_sequence = args.target_sequence
    if args.target_name in DATA_PRESETS:
        if target_sequence is not None:
            raise SystemExit(
                f"{args.target_name!r} 是 data/ 预设靶; 禁止再传 --target-sequence."
            )
        fasta, chain_order = DATA_PRESETS[args.target_name]
        chains = fasta_chains(DATA_DIR / fasta)
        missing = [c for c in chain_order if c not in chains]
        if missing:
            raise SystemExit(f"FASTA {fasta} 缺少链 {missing}: {list(chains)}")
        target_sequence = "|".join(chains[c] for c in chain_order)
        print(f"[Stage1] data/ 预设 {args.target_name}: "
              f"链序 {chain_order} -> {len(target_sequence)} aa (含 '|')")
    elif target_sequence is None and args.target_name not in bd.TARGET_SEQUENCES:
        raise SystemExit(
            f"{args.target_name!r} 不是 data/ 预设或引擎预设靶; "
            "请传 --target-sequence."
        )

    # ---- 热点 ----
    hotspots = args.target_hotspot_ids
    if args.target_name in DATA_PRESETS and not hotspots:
        pdb_key = args.target_name.split("_")[0]
        hint = load_preset_hotspots(pdb_key)
        print(f"[Stage1] 提示: {args.target_name} 有 preset 热点 {hint} "
              f"(hotspot.txt); 未传 --target-hotspot-ids, 本次按无热点运行")

    is_antibody = {"auto": None, "true": True, "false": False}[args.is_antibody]

    run_name = f"{args.target_name}_{args.binder_name}_seed{args.seed}"
    if hotspots:
        run_name += "_hs"
    if args.tag:
        run_name += f"_{args.tag}"
    run_dir = Path(args.output_dir) / run_name

    print(f"[Stage1] target={args.target_name} binder={args.binder_name} "
          f"seed={args.seed} optimizer={args.optimizer} "
          f"hero={bd.ESMFold2Design.hero_critic_hf_paths} -> {run_dir}")
    t0 = time.time()

    design = bd.ESMFold2Design()
    design.load(use_scaling_critics=args.use_scaling_critics)
    print(f"[Stage1] 模型加载完成 {time.time() - t0:.0f}s")

    best_sequences, trajectory, critic_results = design.design(
        target_name=args.target_name,
        binder_name=args.binder_name,
        target_sequence=target_sequence,
        binder_sequence=args.binder_sequence,
        is_antibody=is_antibody,
        seed=args.seed,
        batch_size=args.batch_size,
        target_hotspot_ids=hotspots,
        epitope_contact_distance=args.epitope_contact_distance,
        inter_loss_mode=_resolve_cli(args.inter_loss_mode),
        fold_rescue_schedule=_resolve_cli(args.fold_rescue_schedule),
        optimizer=args.optimizer,
    )
    elapsed_s = time.time() - t0

    # 设计完成: 释放 inversion models + ESMC (~30GB), 引擎不再需要
    del design.inversion_models
    del design.esmc_model
    torch.cuda.empty_cache()

    save_outputs(run_dir, args, best_sequences, trajectory, critic_results,
                 elapsed_s)

    # 终端摘要: Hero Critic 结果按 iPTM 排序
    hero = [r for r in critic_results if not r.get("is_scaling_critic")]
    hero.sort(key=lambda r: (r.get("iptm") or -1.0), reverse=True)
    print(f"\n{'=' * 68}")
    print(f"Stage 1 done in {elapsed_s:.0f}s ({elapsed_s / 60:.1f} min) "
          f"-> {run_dir}")
    print(f"{'=' * 68}")
    if hero:
        print(f"  {'critic':<44} {'iPTM':>6} {'pair':>6} {'ipSAE':>6}")
        fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else "  n/a"
        for r in hero:
            print(f"  {r['critic_name']:<44} "
                  f"{fmt(r.get('iptm')):>6} "
                  f"{fmt(r.get('pair_chains_iptm')):>6} "
                  f"{fmt(r.get('ipsae')):>6}")
        binder_seq = hero[0]["designed_sequence"].split("|")[-1]
        print(f"\n  best binder ({len(binder_seq)} aa): {binder_seq}")
    else:
        for b, seq in enumerate(best_sequences):
            print(f"  b{b}: {seq.split('|')[-1]}")


if __name__ == "__main__":
    main()
