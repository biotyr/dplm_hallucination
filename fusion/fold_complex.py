#!/usr/bin/env python3
"""fusion fold 脚本 — 复合物结构预测 (仿 Stage-1 Hero Critic 终评).

对 (target | binder) 复合物做一次精确折叠, 完全复用引擎的 Hero Critic
评分路径 (refrepos 只读 import):
  fold_and_get_distogram(num_loops=3, num_sampling_steps=200,
                         calculate_confidence=True)
  -> build_complex -> pdb_with_quality_remarks (REMARK 250 标注:
     iPTM / pTM / pair_chains_iptm / ipSAE / distogram proxy)

用途 (2026-12-08): 对 hallucination **中间态** 的 binder 做结构预测,
产物作为潜在 DPLM-2 Bit 条件的原料 (结构 -> struct_tokenizer -> tokens).
结构文件统一存放在 fusion/outputs/structures/ 下.

binder 输入两种模式:
  1. --monitor-pt <monitor.pt> --steps 61 149 [--soft]
       默认折叠 argmax 序列 one-hot (与 score_critic 完全同构);
       --soft 直接折叠该步单纯形概率 (优化时视角, x_new 本身).
  2. --binder-seq <序列>   单条显式序列 (label=manual).

示例 (conda activate esmbind):
  CUDA_VISIBLE_DEVICES=<空闲卡> python fold_complex.py \
      --target-name 3RRQ_single \
      --monitor-pt outputs/3RRQ_single_minibinder_seed0_hs/monitor.pt \
      --steps 61 149
  CUDA_VISIBLE_DEVICES=<空闲卡> python fold_complex.py \
      --target-name 3RRQ_single --binder-seq MKT...

产物 outputs/structures/:
  <target>__<label>[_soft].pdb   REMARK 250 标注的复合物 PDB
  fold_summary.jsonl             每次折叠一条记录 (全部标量指标 + 溯源)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# refrepos 只读纪律 (同 run_halluc.py)
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

_HERE = Path(__file__).resolve().parent
ENGINE_DIR = (_HERE.parent / "refrepos" / "esmfold2-hallucination").resolve()
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import run_stage1 as rs1  # noqa: E402  (配方与 data 预设, 只读 import)

STRUCTURES_DIR = _HERE / "outputs" / "structures"
DEFAULT_HERO = "ESMFold2-Experimental-Cutoff2025"


def _md5(path: Path) -> str:
    import hashlib

    return hashlib.md5(path.read_bytes()).hexdigest()


# ---- 核心折叠函数 (程序化调用入口) ----


def load_hero(hero_critic: str = DEFAULT_HERO, lm_dropout: float = 0.25):
    """加载单个 Hero Critic (与 score_critic 的 hero 配置同款)."""
    import esmcp.binder_design as bd

    return bd._load_hf_model(
        hero_critic, lm_dropout=lm_dropout, cache_esmc=False, device="cuda"
    )


def fold_complex(
    model,
    target_sequence: str,
    binder_design,        # [1, L_binder, 20] (soft 概率或 one-hot, aa 20 维)
    binder_seq: str = "",
    is_antibody: bool = False,
    seed: int = 0,
    num_loops: int = 3,
    num_sampling_steps: int = 200,
):
    """一次 Hero Critic 精确折叠, 返回 {annotated_pdb, metrics, complex, fold}.

    与 binder_design.score_critic 的 hero 分支逐项同构:
    折叠 -> build_complex -> 各置信度指标 -> REMARK 250 标注.
    """
    import torch
    import esmcp.binder_design as bd
    from ipsae import compute_ipsae

    device = "cuda"
    target_one_hot = bd.build_target_one_hot(target_sequence, device=device)
    target_length = len(target_sequence.replace("|", ""))
    target_chain_lengths = [len(c) for c in target_sequence.split("|")]

    fold = bd.fold_and_get_distogram(
        model,
        target_sequence,
        target_one_hot,
        binder_design,
        num_loops=num_loops,
        num_sampling_steps=num_sampling_steps,
        calculate_confidence=True,
        seed=seed,
    )
    pred_complex = bd.build_complex(fold["inputs"], fold["output"])

    iptm_proxy_scores = bd.compute_distogram_iptm_proxy(
        fold["distogram_logits"], target_length, binder_seq, is_antibody
    )
    iptm_t, ptm_t = fold.get("iptm"), fold.get("ptm")
    iptm = iptm_t.item() if iptm_t is not None else None
    ptm = ptm_t.item() if ptm_t is not None else None

    pair_detail = None
    pair_matrix = fold["output"].get("pair_chains_iptm")
    if pair_matrix is not None:
        pair_detail = bd.merge_pair_chains_iptm(
            pair_matrix[0], target_chain_lengths
        )
    ipsae_detail = None
    pae_matrix = fold["output"].get("pae")
    if pae_matrix is not None:
        ipsae_detail = compute_ipsae(pae_matrix[0], target_chain_lengths)

    annotated_pdb = bd.pdb_with_quality_remarks(
        pred_complex.to_pdb_string(),
        iptm=iptm,
        ptm=ptm,
        distogram_binding_confidence=iptm_proxy_scores.get(
            "distogram_iptm_proxy"
        ),
        pair_chains_iptm=(
            pair_detail["merged_t2b"] if pair_detail else None
        ),
        pair_chains_iptm_b2t=(
            pair_detail["merged_b2t"] if pair_detail else None
        ),
        pair_chains_iptm_chains=(
            ",".join(
                f"{lb}:{v['t2b']:.4f}"
                for lb, v in pair_detail["chains"].items()
            )
            if pair_detail
            else None
        ),
        ipsae=ipsae_detail["ipsae_t2b"] if ipsae_detail else None,
        ipsae_b2t=ipsae_detail["ipsae_b2t"] if ipsae_detail else None,
        ipsae_anchor=ipsae_detail["anchor_t2b"] if ipsae_detail else None,
    )
    metrics = {
        "iptm": iptm,
        "ptm": ptm,
        "pair_chains_iptm": (
            pair_detail["merged_t2b"] if pair_detail else None
        ),
        "pair_chains_iptm_detail": pair_detail,
        "ipsae": ipsae_detail["ipsae_t2b"] if ipsae_detail else None,
        "ipsae_detail": ipsae_detail,
        **iptm_proxy_scores,
    }
    return {"annotated_pdb": annotated_pdb, "metrics": metrics,
            "complex": pred_complex, "fold": fold}


# ---- CLI ----


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="fusion fold: (target|binder) 复合物 Hero Critic 精确折叠",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--target-name", default="3RRQ_single",
                   help="data/ 预设 (3RRQ_single/4ZQK_multi), 引擎预设靶名, 或自定义名")
    p.add_argument("--target-sequence", default=None,
                   help="自定义靶序列, 多链用 '|'; 预设靶时禁止传入")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--monitor-pt", default=None,
                   help="monitor.pt 路径: 折叠 --steps 指定的中间态")
    g.add_argument("--state-pt", default=None,
                   help="run_halluc inline 产物 captured_state.pt "
                        "(state [1,L,20] + step): 折叠该单一中间态")
    g.add_argument("--binder-seq", default=None,
                   help="显式 binder 序列 (label=manual)")
    p.add_argument("--steps", nargs="*", type=int, default=None,
                   help="--monitor-pt 模式下要折叠的步号列表 (必填)")
    p.add_argument("--soft", action="store_true",
                   help="折叠该步单纯形概率本身 (默认折叠 argmax one-hot, "
                        "与 score_critic 同构)")
    p.add_argument("--is-antibody", action="store_true",
                   help="binder 为抗体 (影响 CDR proxy)")
    p.add_argument("--hero-critic", default=DEFAULT_HERO)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-loops", type=int, default=3)
    p.add_argument("--num-sampling-steps", type=int, default=200)
    p.add_argument("--no-patch-a", action="store_true")
    p.add_argument("--online", action="store_true")
    p.add_argument("--save-tensors", action="store_true",
                   help="另存 distogram/pae/coords (.pt, 较大; 供后续结构->token "
                        "实验)")
    p.add_argument("--out-dir", default=str(STRUCTURES_DIR))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.monitor_pt is not None and not args.steps:
        raise SystemExit("--monitor-pt 模式需要 --steps <步号列表>.")

    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    import esmcp.binder_design as bd
    from extract_intermediate import _argmax_sequence

    if not args.no_patch_a:
        rs1.apply_patch_a()

    # ---- 靶解析 (run_halluc 同构) ----
    target_sequence = args.target_sequence
    if args.target_name in rs1.DATA_PRESETS:
        if target_sequence is not None:
            raise SystemExit(f"{args.target_name!r} 是 data/ 预设靶; "
                             "禁止再传 --target-sequence.")
        fasta, chain_order = rs1.DATA_PRESETS[args.target_name]
        chains = rs1.fasta_chains(rs1.DATA_DIR / fasta)
        target_sequence = "|".join(chains[c] for c in chain_order)
        print(f"[fold] data/ 预设 {args.target_name}: 链序 {chain_order}")
    elif target_sequence is None and args.target_name not in bd.TARGET_SEQUENCES:
        raise SystemExit(f"{args.target_name!r} 不是预设靶; 请传 --target-sequence.")

    # ---- binder 任务列表 ----
    jobs: list[dict] = []  # {label, design [1,L,20], binder_seq, source}
    if args.state_pt is not None:
        blob = torch.load(args.state_pt, map_location="cpu",
                          weights_only=False)
        state = blob["state"]  # [1, L, 20]
        step = int(blob.get("step", 0))
        label = f"step{step:04d}"
        if args.soft:
            design = state
        else:
            design = bd.sequence_to_one_hot(
                _argmax_sequence(state)
            )[..., 2:22]
        jobs.append({"label": label, "design": design,
                     "binder_seq": _argmax_sequence(state),
                     "source": args.state_pt})
    elif args.monitor_pt is not None:
        payload = torch.load(args.monitor_pt, map_location="cpu",
                             weights_only=False)
        steps_idx = {int(s): i for i, s in enumerate(payload["steps"].tolist())}
        for step in args.steps:
            if step not in steps_idx:
                raise SystemExit(f"步号 {step} 不在 monitor 记录中 "
                                 f"({min(steps_idx)}..{max(steps_idx)})")
            state = payload["states"][steps_idx[step]]  # [1, L, 20]
            label = f"step{step:04d}" + ("_soft" if args.soft else "")
            if args.soft:
                design = state
            else:
                design = bd.sequence_to_one_hot(
                    _argmax_sequence(state)
                )[..., 2:22]
            jobs.append({"label": label, "design": design,
                         "binder_seq": _argmax_sequence(state),
                         "source": f"{args.monitor_pt}@{step}"})
    else:
        seq = args.binder_seq
        design = bd.sequence_to_one_hot(seq)[..., 2:22]
        jobs.append({"label": "manual", "design": design,
                     "binder_seq": seq, "source": "cli"})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "fold_summary.jsonl"

    print(f"[fold] hero={args.hero_critic} loops={args.num_loops} "
          f"sampling={args.num_sampling_steps} seed={args.seed} "
          f"jobs={len(jobs)} -> {out_dir}")
    t0 = time.time()
    model = load_hero(args.hero_critic)

    for j in jobs:
        design = j["design"].to("cuda")
        binder_seq = j["binder_seq"] or _argmax_sequence(design.detach().cpu())
        print(f"[fold] {j['label']} (binder {len(binder_seq)} aa) "
              f"来源 {j['source']} ...", flush=True)
        result = fold_complex(
            model,
            target_sequence,
            design,
            binder_seq=binder_seq,
            is_antibody=args.is_antibody,
            seed=args.seed,
            num_loops=args.num_loops,
            num_sampling_steps=args.num_sampling_steps,
        )
        pdb_path = out_dir / f"{args.target_name}__{j['label']}.pdb"
        pdb_path.write_text(result["annotated_pdb"])
        record = {
            "label": j["label"],
            "pdb": str(pdb_path),
            "target": args.target_name,
            "binder_seq": binder_seq,
            "source": j["source"],
            "soft_fold": args.soft,
            "hero_critic": args.hero_critic,
            "num_loops": args.num_loops,
            "num_sampling_steps": args.num_sampling_steps,
            "seed": args.seed,
            "engine_md5": _md5(ENGINE_DIR / "esmcp" / "binder_design.py"),
            **rs1._jsonable(result["metrics"]),
        }
        with summary_path.open("a") as f:
            f.write(json.dumps(rs1._jsonable(record), ensure_ascii=False) + "\n")
        mts = result["metrics"]
        print(f"[fold] {j['label']}: iPTM={mts['iptm']:.4f} "
              f"pair={mts.get('pair_chains_iptm') or float('nan'):.4f} "
              f"ipSAE={mts.get('ipsae') or float('nan'):.4f} -> {pdb_path.name}")
        del result
        torch.cuda.empty_cache()

    print(f"[fold] 完成 {len(jobs)} 个复合物, 用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
