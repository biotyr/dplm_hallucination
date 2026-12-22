#!/usr/bin/env python3
"""run_halluc — hallucination 默认模式 runner (inline 条件化前置跑).

**inline 模式 (默认)**: 阈值介导的中间态捕获 + 早停, 全程内存, 不落轨迹
(2026-12-09 重构; 为单 main 脚本统一铺路):
  - 每步监控 (LossMonitor, persist=False 时纯内存) 驱动两个判定器:
      * ThresholdObserver: 提取阈值 (暂定 loss 组, 结晶度比例接口) **首次
        全部满足** → 捕获该步单纯形状态为中间态 (clone, 内存), 默认立即停止
        (--no-stop-on-capture 可继续跑);
      * EarlyStopper: 损失趋稳 (暂定配置 intra+inter+plm/win5/rel0.05/pat2)
        → 安全网停止 —— 提取阈值始终未达时兜底, 捕获末态并告警
        (--ex-require 可改为硬失败)。
  - 产物: run_config.json + captured_state.pt (单状态, 非轨迹);
    --save-monitor 才落 monitor_log.jsonl/monitor.pt; --fold-captured 用
    已加载 Hero Critic 对捕获态 argmax 序列做终评 (与 score_critic 同款)。
  - 捕获的中间态即 DPLM-2 Bit 条件化链路的交接物 (函数式调用可直接取内存)。

**--legacy-full**: 旧行为保留 —— 跑满/指定步数, 监控+轨迹落盘, 引擎全量产物
(sequences/design_summary/pdbs/trajectory/final_state), 无提取/早停
(离线分析与基线对照用)。

默认模式 (不变): optimizer=pgd + inter_loss_mode=hotspot_neighborhood +
fold_rescue=True —— data/ 预设靶自动装载 preset 热点, 引擎 auto 解析落在
默认模式; --no-hotspots 退出 (偏离默认并告警)。

引擎与本地配方复用 refrepos/esmfold2-hallucination 只读副本 (HF offline +
hero 限 1 + Patch A; sys.dont_write_bytecode 防止 __pycache__ 写入)。

示例 (conda activate esmbind):
  CUDA_VISIBLE_DEVICES=<空闲卡> python run_halluc.py --tag inline
  CUDA_VISIBLE_DEVICES=<空闲卡> python run_halluc.py --legacy-full
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

_HERE = Path(__file__).resolve().parent
ENGINE_DIR = (_HERE.parent / "refrepos" / "esmfold2-hallucination").resolve()
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import run_stage1 as rs1  # noqa: E402  (配方/data 预设, 只读)

ENGINE_MD5_FILES = ("esmcp/binder_design.py", "ipsae.py")


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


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


# ---- 共享 setup (两模式同款) ----


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="hallucination 默认模式 runner (inline 捕获+早停 / legacy 全跑)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--legacy-full", action="store_true",
                   help="旧行为: 跑满 --max-steps, 轨迹落盘, 引擎全量产物, "
                        "无提取/早停")
    p.add_argument("--target-name", default="3RRQ_single",
                   help="data/ 预设 (3RRQ_single/4ZQK_multi), 引擎预设靶名, "
                        "或自定义名")
    p.add_argument("--target-sequence", default=None,
                   help="自定义靶序列, 多链用 '|'; 预设靶时禁止传入")
    p.add_argument("--binder-name", default="minibinder",
                   help="(仅 legacy) 预设 binder 模板或自定义名")
    p.add_argument("--binder-sequence", default=None,
                   help="自定义 binder prompt ('#'=可变; legacy 全跑/inline "
                        "均支持, inline 需与阈值语境匹配)")
    p.add_argument("--is-antibody", choices=["auto", "true", "false"],
                   default="false",
                   help="缺省 false: auto 依赖 ANARCI/hmmscan (本机未装)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=1,
                   help="4090 显存约束, 保持 1")
    p.add_argument("--target-hotspot-ids", nargs="*", default=None,
                   help="显式热点 (<chain>:<residue><idx>); 默认 data/ 预设靶"
                        "自动装载 preset 热点")
    p.add_argument("--no-hotspots", action="store_true")
    p.add_argument("--epitope-contact-distance", type=float, default=12.0)
    p.add_argument("--epitope-weight", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=150,
                   help="优化步数上限 (inline: 捕获/早停可提前)")
    # ---- inline 提取阈值 (暂定 loss 组, 结晶度接口) ----
    p.add_argument("--ex-intra", type=float, default=1.5)
    p.add_argument("--ex-inter", type=float, default=2.0)
    p.add_argument("--ex-epitope", type=float, default=0.5)
    p.add_argument("--ex-glob", type=float, default=0.3)
    p.add_argument("--ex-plm", type=float, default=None,
                   help="plm 提取阈值 (2026-12-09 暂取消: 默认 None=不判定; "
                        "plm 压线 2.75 为跨 run 脆弱腿)")
    p.add_argument("--ex-n-decided", type=float, default=None,
                   help="结晶度阈值: 已定位置比例 (0-1], 占位 None 待定标")
    p.add_argument("--ex-top1-mean", type=float, default=None,
                   help="结晶度阈值: 平均 top1 概率 (占位 None)")
    p.add_argument("--ex-min-step", type=int, default=0)
    p.add_argument("--ex-disable", action="store_true",
                   help="禁用 inline 提取 (只跑早停/上限)")
    p.add_argument("--no-stop-on-capture", action="store_true",
                   help="捕获后继续跑 (早停/上限接管)")
    p.add_argument("--ex-require", action="store_true",
                   help="提取阈值始终未达时硬失败 (缺省: 捕获末态并告警)")
    # ---- inline 早停 (暂定配置) ----
    p.add_argument("--es-disable", action="store_true")
    p.add_argument("--es-window", type=int, default=5)
    p.add_argument("--es-rel-delta", type=float, default=0.05)
    p.add_argument("--es-patience", type=int, default=2)
    p.add_argument("--es-min-steps", type=int, default=30)
    # ---- 环境/输出 ----
    p.add_argument("--hero-critics", nargs="*", default=None)
    p.add_argument("--no-patch-a", action="store_true")
    p.add_argument("--online", action="store_true")
    p.add_argument("--save-monitor", action="store_true",
                   help="(inline) 落盘 monitor_log.jsonl/monitor.pt (缺省纯内存)")
    p.add_argument("--save-captured", action="store_true", default=True,
                   help="(inline) 落盘捕获的中间态 captured_state.pt")
    p.add_argument("--no-save-captured", dest="save_captured",
                   action="store_false")
    p.add_argument("--fold-captured", action="store_true",
                   help="对捕获态 argmax 序列做 Hero Critic 终评")
    p.add_argument("--output-dir", default=str(_HERE / "outputs"))
    p.add_argument("--tag", default=None)
    return p.parse_args()


def resolve_target(args, bd):
    """data/ 预设 → 显式序列 → 引擎预设; 返回 (target_sequence, hotspots)."""
    target_sequence = args.target_sequence
    if args.target_name in rs1.DATA_PRESETS:
        if target_sequence is not None:
            raise SystemExit(
                f"{args.target_name!r} 是 data/ 预设靶; 禁止再传 --target-sequence.")
        fasta, chain_order = rs1.DATA_PRESETS[args.target_name]
        chains = rs1.fasta_chains(rs1.DATA_DIR / fasta)
        missing = [c for c in chain_order if c not in chains]
        if missing:
            raise SystemExit(f"FASTA {fasta} 缺少链 {missing}: {list(chains)}")
        target_sequence = "|".join(chains[c] for c in chain_order)
        print(f"[run_halluc] data/ 预设 {args.target_name}: "
              f"链序 {chain_order} -> {len(target_sequence)} aa (含 '|')")
    elif target_sequence is None and args.target_name not in bd.TARGET_SEQUENCES:
        raise SystemExit(
            f"{args.target_name!r} 不是 data/ 预设或引擎预设靶; "
            "请传 --target-sequence.")

    hotspots = args.target_hotspot_ids
    if hotspots is None and not args.no_hotspots \
            and args.target_name in rs1.DATA_PRESETS:
        hotspots = rs1.load_preset_hotspots(args.target_name.split("_")[0])
        print(f"[run_halluc] 默认模式: 自动装载 preset 热点 {hotspots}")
    if not hotspots:
        print("[run_halluc] 警告: 无热点 -> inter=full_coverage, "
              "fold_rescue=off, 偏离默认模式")
    return target_sequence, hotspots


def setup_engine(args):
    """环境 + 常量覆盖 (模型加载延迟到 target 解析后); 返回 bd 模块."""
    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import esmcp.binder_design as bd

    if not args.no_patch_a:
        rs1.apply_patch_a()

    bd.STEPS = args.max_steps
    print(f"[run_halluc] bd.STEPS -> {args.max_steps} "
          f"({'上限; inline 可提前' if not args.legacy_full else '跑满'})")
    if args.epitope_weight is not None:
        bd.LOSS_WEIGHTS["epitope"] = args.epitope_weight
        print(f"[run_halluc] LOSS_WEIGHTS['epitope'] -> {args.epitope_weight}")
    if args.hero_critics is None:
        bd.ESMFold2Design.hero_critic_hf_paths = list(rs1.HERO_DEFAULT_4090)
    elif args.hero_critics != ["all"]:
        bd.ESMFold2Design.hero_critic_hf_paths = list(args.hero_critics)
    return bd


def load_models(bd):
    """引擎模型加载 (inversion + hero + ESMC)."""
    design = bd.ESMFold2Design()
    design.load(use_scaling_critics=False)
    print("[run_halluc] 模型加载完成")
    return design


# ---- inline 模式 ----


def run_inline(args, bd, design, target_sequence, hotspots):
    from halluc_monitor import (LossMonitor, install_hooks, RunSignal,
                                EarlyStopConfig, EarlyStopper,
                                ThresholdObserver)
    import torch

    run_name = (f"{args.target_name}_inline_seed{args.seed}"
                f"{'_hs' if hotspots else ''}")
    if args.tag:
        run_name += f"_{args.tag}"
    run_dir = Path(args.output_dir) / run_name

    es_cfg = EarlyStopConfig(window=args.es_window,
                             rel_delta=(None if args.es_disable
                                        else args.es_rel_delta),
                             patience=args.es_patience,
                             min_steps=args.es_min_steps)
    observer = None
    if not args.ex_disable:
        observer = ThresholdObserver(
            loss_thresholds={
                "intra_contact_loss": args.ex_intra,
                "inter_contact_loss": args.ex_inter,
                "epitope_loss": args.ex_epitope,
                "glob_loss": args.ex_glob,
                "plm_loss": args.ex_plm,   # 2026-12-09 暂取消 (默认 None)
                "total_loss": None,
            },
            crystal_thresholds={"n_decided": args.ex_n_decided,
                                "top1_mean": args.ex_top1_mean},
            min_step=args.ex_min_step,
        )
    print(f"[run_halluc] inline: 提取阈值={'启用' if observer else '禁用'}"
          f"{'' if observer is None else ' (暂定 loss 组, 瞬时口径, 全部满足即捕获)'}"
          f" | 早停={'启用 ' + str(es_cfg.as_dict()) if es_cfg.enabled else '禁用'}"
          f" | 捕获即停={not args.no_stop_on_capture}")

    t0 = time.time()
    monitor = LossMonitor(run_dir, batch_size=args.batch_size,
                          run_label=run_name, expect_steps=bd.STEPS,
                          persist=args.save_monitor)
    monitor.config = {
        "target_name": args.target_name, "seed": args.seed,
        "hotspots": hotspots, "optimizer": "pgd", "steps": bd.STEPS,
        "mode": "inline", "early_stop": es_cfg.as_dict(),
        "extraction": {"intra": args.ex_intra, "inter": args.ex_inter,
                       "epitope": args.ex_epitope, "glob": args.ex_glob,
                       "plm": args.ex_plm, "n_decided": args.ex_n_decided,
                       "top1_mean": args.ex_top1_mean,
                       "min_step": args.ex_min_step},
        "engine_md5": {f: _md5(ENGINE_DIR / f) for f in ENGINE_MD5_FILES},
    }
    install_hooks(bd, monitor)

    stopper = EarlyStopper(es_cfg)
    captured: dict | None = None
    stop_reason = None
    _pgd_m = bd.pgd_update  # monitor 内层包装

    def ctrl_pgd(x, x_prev, structure_grad, plm_grad, **kw):
        nonlocal captured, stop_reason
        res = _pgd_m(x, x_prev, structure_grad, plm_grad, **kw)
        if monitor.records:
            rec = monitor.records[-1]
            L_rec = monitor.states[-1].shape[-2]
            if captured is None and observer is not None:
                ok, metrics = observer.check(rec, L_rec)
                if ok:
                    captured = {"state": monitor.states[-1].clone(),
                                "step": rec["step"], "metrics": metrics,
                                "phase": rec["phase"]}
                    print(f"[run_halluc] 中间态捕获 @step {rec['step']} "
                          f"(phase {rec['phase']}): "
                          f"{ {k: round(v, 3) for k, v in metrics.items()} }",
                          flush=True)
                    if not args.no_stop_on_capture:
                        raise RunSignal("intermediate_captured",
                                        {"step": rec["step"]})
            if args.no_stop_on_capture or captured is None:
                # 未捕获 (或捕获后继续跑): 早停作为安全网/收敛判定
                mean_losses = {k: sum(v) / len(v)
                               for k, v in rec["losses"].items()}
                if stopper.push(mean_losses):
                    stop_reason = stopper.stop_reason
                    raise RunSignal("early_stop", stop_reason)
        return res

    bd.pgd_update = ctrl_pgd

    is_antibody = {"auto": None, "true": True,
                   "false": False}[args.is_antibody]
    binder_sequence = args.binder_sequence  # None = 引擎按 binder_name 工厂解析
    try:
        design.design(
            target_name=args.target_name,
            binder_name=(args.binder_name or "inline"),
            target_sequence=target_sequence,
            binder_sequence=binder_sequence,
            is_antibody=is_antibody,
            seed=args.seed,
            batch_size=args.batch_size,
            target_hotspot_ids=hotspots,
            epitope_contact_distance=args.epitope_contact_distance,
            inter_loss_mode=None,        # auto: 热点任务 -> hotspot_neighborhood
            fold_rescue_schedule=None,   # auto: 热点任务 -> True (默认模式)
            optimizer="pgd",
        )
        print("[run_halluc] 引擎循环跑满上限 (捕获/早停均未触发)")
    except RunSignal as e:
        print(f"[run_halluc] 停止: {e.reason} @"
              f"{e.info.get('step', '?')}")
    finally:
        bd.pgd_update = _pgd_m

    n_steps = len(monitor.records)
    if captured is None:
        if args.ex_require:
            raise SystemExit(
                f"[run_halluc] 提取阈值始终未达 ({n_steps} 步); --ex-require "
                "模式下硬失败")
        last_rec = monitor.records[-1]
        captured = {"state": monitor.states[-1].clone(),
                    "step": last_rec["step"], "metrics": {},
                    "phase": last_rec["phase"]}
        print(f"[run_halluc] 警告: 提取阈值未达, 兜底捕获末态 "
              f"@step {captured['step']}")
        if observer is not None:
            print(f"[run_halluc] 各条件首次满足步: "
                  f"{observer.first_met or '无'}")
            print(f"[run_halluc] 末步指标 vs 阈值: "
                  f"{ {k: round(v, 3) for k, v in captured.get('metrics', {}).items()} }"
                  f" <- (兜底态无 metrics; 末步实际值见下)")
            last_vals = {k: round(sum(v) / len(v), 3)
                         for k, v in last_rec["losses"].items()}
            print(f"[run_halluc] 末步 loss: {last_vals}")
    monitor.finalize()

    # 捕获态 -> argmax 序列 (引擎 TOKENS 映射, canonical)
    from esm.models.esmfold2.constants import PROTEIN_3TO1

    seq = "".join(
        PROTEIN_3TO1[bd.TOKENS[int(t) + 2]]
        for t in captured["state"][0].argmax(dim=-1).tolist()
    )
    print(f"[run_halluc] 中间态: step {captured['step']}, phase "
          f"{captured['phase']}, argmax 序列 ({len(seq)} aa): {seq[:50]}...")

    run_dir.mkdir(parents=True, exist_ok=True)
    if args.save_captured:
        torch.save({"state": captured["state"], "step": captured["step"],
                    "phase": captured["phase"], "metrics": captured["metrics"],
                    "argmax_sequence": seq, "source": run_name},
                   run_dir / "captured_state.pt")
        print(f"[run_halluc] 捕获态 -> {run_dir / 'captured_state.pt'}")

    (run_dir / "run_config.json").write_text(json.dumps({
        "args": vars(args),
        "mode": "inline",
        "engine": {"path": str(ENGINE_DIR), "source_repo": rs1.SOURCE_REPO,
                   "source_commit": rs1.SOURCE_COMMIT,
                   "md5": {f: _md5(ENGINE_DIR / f) for f in ENGINE_MD5_FILES}},
        "early_stop": stop_reason,
        "n_steps_executed": n_steps,
        "captured": {"step": captured["step"], "phase": captured["phase"],
                     "metrics": captured["metrics"]},
        "elapsed_s": time.time() - t0,
    }, ensure_ascii=False, indent=2))

    if args.fold_captured:
        from fold_complex import fold_complex as _fold

        hero_name = bd.ESMFold2Design.hero_critic_hf_paths[0]
        design_onehot = bd.sequence_to_one_hot(seq)[..., 2:22]
        fold_res = _fold(
            design.hf_critic_models[hero_name], target_sequence,
            design_onehot.to("cuda"), binder_seq=seq,
            is_antibody=bool(is_antibody) if is_antibody is not None else False,
            seed=args.seed,
        )
        mts = fold_res["metrics"]
        print(f"[run_halluc] 捕获态终评 ({hero_name}): iPTM={mts['iptm']:.4f} "
              f"pair={mts.get('pair_chains_iptm') or float('nan'):.4f} "
              f"ipSAE={mts.get('ipsae') or float('nan'):.4f}")
        (run_dir / "captured_fold.json").write_text(json.dumps(
            {k: _jsonable(v) for k, v in mts.items()},
            ensure_ascii=False, indent=2))
        pdb_dir = run_dir / "pdbs"
        pdb_dir.mkdir(exist_ok=True)
        (pdb_dir / f"{hero_name}__captured.pdb").write_text(
            fold_res["annotated_pdb"])

    print(f"[run_halluc] inline 完成 {time.time() - t0:.0f}s -> {run_dir}")
    return {"state": captured["state"], "step": captured["step"],
            "sequence": seq, "metrics": captured["metrics"],
            "phase": captured["phase"], "run_dir": run_dir}



# ---- legacy 模式 (旧行为: 全跑 + 轨迹落盘) ----


def run_legacy(args, bd, design, target_sequence, hotspots):
    import torch

    if args.binder_name in bd.BINDER_PROMPT_FACTORIES:
        binder_sequence = None
        is_antibody = {"auto": None, "true": True,
                       "false": False}[args.is_antibody]
    elif args.binder_sequence is not None:
        binder_sequence = args.binder_sequence
        is_antibody = {"auto": None, "true": True,
                       "false": False}[args.is_antibody]
        if is_antibody is None:
            is_antibody = False  # 本机无 ANARCI; 显式 true 才走抗体路径
    else:
        raise SystemExit("legacy 模式需要 --binder-name (预设) 或 "
                         "--binder-sequence")

    run_name = f"{args.target_name}_{args.binder_name}_seed{args.seed}"
    if hotspots:
        run_name += "_hs"
    if args.tag:
        run_name += f"_{args.tag}"
    run_dir = Path(args.output_dir) / run_name

    t0 = time.time()
    from halluc_monitor import LossMonitor, install_hooks

    monitor = LossMonitor(run_dir, batch_size=args.batch_size,
                          run_label=run_name, expect_steps=bd.STEPS,
                          persist=True)
    monitor.config = {
        "target_name": args.target_name, "seed": args.seed,
        "hotspots": hotspots, "optimizer": "pgd", "steps": bd.STEPS,
        "mode": "legacy_full",
        "engine_md5": {f: _md5(ENGINE_DIR / f) for f in ENGINE_MD5_FILES},
    }
    install_hooks(bd, monitor)
    print(f"[run_halluc] legacy-full: 轨迹落盘 -> {monitor._jsonl_path}")

    is_antibody_resolved = is_antibody
    best_sequences, trajectory, critic_results = design.design(
        target_name=args.target_name,
        binder_name=args.binder_name,
        target_sequence=target_sequence,
        binder_sequence=binder_sequence,
        is_antibody=is_antibody_resolved,
        seed=args.seed,
        batch_size=args.batch_size,
        target_hotspot_ids=hotspots,
        epitope_contact_distance=args.epitope_contact_distance,
        inter_loss_mode=None,
        fold_rescue_schedule=None,
        optimizer="pgd",
    )

    del design.inversion_models
    del design.esmc_model
    torch.cuda.empty_cache()
    monitor.finalize()
    _save_legacy_outputs(run_dir, args, hotspots, best_sequences,
                         trajectory, critic_results, time.time() - t0)
    print(f"[run_halluc] legacy 完成 {time.time() - t0:.0f}s -> {run_dir}")


def _save_legacy_outputs(run_dir, args, hotspots, best_sequences,
                         trajectory, critic_results, elapsed_s):
    """旧 run_halluc 的产物集合 (原样保留)."""
    import torch

    run_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir = run_dir / "pdbs"
    pdb_dir.mkdir(exist_ok=True)

    config = {
        "args": vars(args),
        "mode": "legacy_full",
        "default_mode": {
            "optimizer": "pgd",
            "inter_loss_mode": ("auto -> hotspot_neighborhood (热点任务)"
                                if hotspots else
                                "auto -> full_coverage (无热点; 偏离默认)"),
            "fold_rescue_schedule": ("auto -> True (热点任务)" if hotspots
                                     else "auto -> False (无热点; 偏离默认)"),
            "hotspots": hotspots,
        },
        "recipe_source": (
            "refrepos/esmfold2-hallucination/run_stage1.py 本地配方 "
            "(HF offline + hero 限 1 + Patch A); 引擎文件零改动"),
        "engine": {
            "path": str(ENGINE_DIR), "source_repo": rs1.SOURCE_REPO,
            "source_commit": rs1.SOURCE_COMMIT,
            "md5": {f: _md5(ENGINE_DIR / f) for f in ENGINE_MD5_FILES}},
        "elapsed_s": elapsed_s,
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False))

    fasta_lines: list[str] = []
    for b, seq in enumerate(best_sequences):
        header = f">{args.target_name}_{args.binder_name}_seed{args.seed}_b{b}"
        fasta_lines += [header, seq]
        fasta_lines += [f"{header}_binder_only", seq.split("|")[-1]]
    (run_dir / "sequences.fasta").write_text("\n".join(fasta_lines) + "\n")

    summary = []
    for entry in critic_results:
        record = {k: _jsonable(v) for k, v in entry.items()
                  if k not in ("complex", "annotated_pdb", "logits")}
        record["annotated_pdb_saved"] = entry.get("annotated_pdb") is not None
        summary.append(record)
    (run_dir / "design_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))

    torch.save(trajectory, run_dir / "trajectory.pt")
    final_state: dict[int, torch.Tensor] = {}
    for entry in critic_results:
        b = entry.get("batch_idx")
        if "logits" in entry and b is not None and b not in final_state:
            final_state[b] = entry["logits"]
    if final_state:
        torch.save({"optimizer": "pgd",
                    "state": torch.stack(
                        [final_state[b] for b in sorted(final_state)])},
                   run_dir / "final_state.pt")

    for entry in critic_results:
        pdb_text = entry.get("annotated_pdb")
        if pdb_text:
            (pdb_dir / f"{entry['critic_name']}__b{entry['batch_idx']}.pdb"
             ).write_text(pdb_text)


def main() -> None:
    args = parse_args()
    bd = setup_engine(args)
    target_sequence, hotspots = resolve_target(args, bd)
    design = load_models(bd)

    if args.legacy_full:
        run_legacy(args, bd, design, target_sequence, hotspots)
    else:
        run_inline(args, bd, design, target_sequence, hotspots)


if __name__ == "__main__":
    main()
