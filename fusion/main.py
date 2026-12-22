#!/usr/bin/env python3
"""fusion main — 条件化设计全流程统一编排.

串起四大块 (各阶段为既有脚本的 subprocess 调用, 双 conda 环境自动路由,
产物集中于统一 run 目录, 支持断点续跑):

  S1 halluc   (esmbind) run_halluc.py inline 模式
     提取阈值介导: 暂定 loss 组全部满足 → 捕获中间态单纯形 → 立即停止
     → phase1/**/captured_state.pt          [plm 已暂取消判定]
  S2 fold     (esmbind) fold_complex.py --state-pt
     中间态 argmax 序列 + target → Hero Critic 精确折叠 → structures/*.pdb
  S3 tokens   (dplm)    pdb_to_tokens.py --chain last --roundtrip
     折叠产物 binder 链 (末链) → 结构 token (4位逗号文本 + JSON)
  S4 dplm     (dplm)    dplm2bit_cond.py --simplex-pt
     中间态 (共识硬固定 + 首步分布替换) → DPLM-2 Bit 多候选概率矩阵
     → dplm_candidates.{json,probs.pt}
  S5 condhall (esmbind) cond_halluc.py --init-probs-pt
     候选矩阵为新起点的条件化 hallucination (早停暂定配置) → 最终设计
     (iPTM/pair/ipSAE 终评) → phase5/**/run_config.json + pdbs

  两种设计模式 (2026-12-17, 并列不互替; 实测见 README "两种设计模式"):
    多样性设计模式 (缺省) = guided + consensus + 10 步 —— 多样性乘法;
    加速设计模式 = free + fixed + 20 步 (--dplm-mode free --gen-max-iter 20,
    --struct-mode fixed) —— 质量更高/解码 ~13s/run, 多样性单家族.

运行 (conda activate esmbind — main 自身跑在 esmbind, dplm 阶段自动切 env):
  CUDA_VISIBLE_DEVICES=<空闲卡> python main.py --tag e1
  CUDA_VISIBLE_DEVICES=<空闲卡> python main.py --stop-after 3 --tag e1
  断点续跑: 同 --tag 重跑, 已完成阶段 (产物存在) 自动跳过; --force 全部重跑
"""

from __future__ import annotations

import argparse
import glob as globmod
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

ENGINE_DIR = (_HERE.parent / "refrepos" / "esmfold2-hallucination").resolve()
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
import run_stage1 as rs1  # noqa: E402  (guided S4 的靶/热点解析, 只读)

ESMBIND_PY = Path(sys.executable)  # main 自身在 esmbind 内运行
DEFAULT_DPLM_PY = Path("/home/taoyr/anaconda3/envs/dplm/bin/python")

STAGE_NAMES = ("halluc", "fold", "tokens", "dplm", "condhall")


class StopPipeline(Exception):
    """流水线截断 (--stop-after / --skip 后续不运行)."""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="fusion 全流程统一编排 (中间态→折叠→token→DPLM→cond_halluc)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--target-name", default="3RRQ_single")
    p.add_argument("--target-sequence", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None, help="run 目录名后缀 (缺省时间戳)")
    p.add_argument("--output-dir", default=str(_HERE / "outputs"))
    p.add_argument("--gpu", default=None, help="传给子进程 CUDA_VISIBLE_DEVICES")
    p.add_argument("--dplm-python", default=str(DEFAULT_DPLM_PY),
                   help="dplm env python (S3/S4)")
    # 阶段选择
    p.add_argument("--stop-after", type=int, default=5,
                   help="跑到第几阶段为止 (1-5)")
    p.add_argument("--skip", default="",
                   help="逗号分隔跳过的阶段名或序号 (如 'fold,4')")
    p.add_argument("--force", action="store_true",
                   help="忽略已有产物, 全部重跑 (缺省断点续跑)")
    # 各阶段参数 (常用项透传)
    p.add_argument("--p1-max-steps", type=int, default=150,
                   help="S1 上限 (捕获即停, 暂定阈值通常更早)")
    p.add_argument("--es-disable", action="store_true",
                   help="S1/S5 禁用早停")
    p.add_argument("--p5-max-steps", type=int, default=150,
                   help="S5 上限 (早停暂定配置通常更早)")
    p.add_argument("--gen-num-seqs", type=int, default=4,
                   help="S4 DPLM 候选条数")
    p.add_argument("--gen-max-iter", type=int, default=10,
                   help="S4 DPLM 解码步数 (缺省 10, 2026-12-17 用户定: 6 "
                        "实现切片复核质量/多样性/S5 触发与 50 步等价; 此前"
                        "全部默认模式结果为 50 步解码产物, 对比须以步数区分)")
    p.add_argument("--dplm-mode", choices=["free", "guided"], default="guided",
                   help="S4 解码模式: guided (缺省) = 多样性设计模式 "
                        "(GILC 引导 + consensus 掩码 + oracle 常驻服务); "
                        "free = 无引导 —— 配 --struct-mode fixed "
                        "--gen-max-iter 20 即加速设计模式 (质量更高/"
                        "解码 ~13s/run, 多样性单家族; 2026-12-17 承认)")
    p.add_argument("--guidance-n-samples", type=int, default=5,
                   help="guided: 每解码步 GS+ST 采样条数 (缺省 5, 2026-12-17 "
                        "扫描后维持; 改 n 须重配 --guidance-beta)")
    p.add_argument("--guidance-beta", type=float, default=0.0008,
                   help="guided: 引导强度分母 beta (3v3v3 定标临时最优)")
    p.add_argument("--init-lane", type=int, default=0,
                   help="S5 取 DPLM 候选的第几条")
    p.add_argument("--fold-captured", action="store_true",
                   help="S1 附带对捕获态的 Hero 终评 (S2 之外的质量读数)")
    p.add_argument("--no-hotspots", action="store_true")
    return p.parse_args()


def run_stage(name: str, idx: int, cmd: list[str], log_path: Path,
              env_extra: dict | None = None) -> float:
    """运行一个阶段子进程: 日志实时流式打印 + 落盘; 失败终止流水线."""
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    print(f"\n{'=' * 70}\n[main] S{idx} {name}: {shlex.join(cmd)}\n{'=' * 70}",
          flush=True)
    t0 = time.time()
    with log_path.open("w") as logf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                bufsize=1, env=env)
        assert proc.stdout is not None
        for line in proc.stdout:
            logf.write(line)
            print("    " + line.rstrip(), flush=True)
        proc.wait()
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print(f"[main] S{idx} {name} 失败 (exit {proc.returncode}), "
              f"日志: {log_path}", flush=True)
        raise SystemExit(f"阶段 {name} 失败")
    print(f"[main] S{idx} {name} 完成 {elapsed:.0f}s", flush=True)
    return elapsed


def glob_one(pattern: str) -> Path:
    hits = sorted(globmod.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(f"未找到产物: {pattern}")
    return Path(hits[0])


def resolve_target_for_oracle(args) -> tuple[str, list | None]:
    """guided S4 所需的靶序列与热点: 显式序列优先, 否则 data/ 预设解析."""
    if args.target_sequence:
        seq = args.target_sequence
    elif args.target_name in rs1.DATA_PRESETS:
        fasta, chain_order = rs1.DATA_PRESETS[args.target_name]
        chains = rs1.fasta_chains(rs1.DATA_DIR / fasta)
        seq = "|".join(chains[c] for c in chain_order)
    else:
        raise SystemExit(f"guided S4 需要 --target-sequence 或 data/ 预设靶: "
                         f"{args.target_name!r}")
    hotspots = None
    if not args.no_hotspots and args.target_name in rs1.DATA_PRESETS:
        hotspots = rs1.load_preset_hotspots(args.target_name.split("_")[0])
    return seq, hotspots


def main() -> None:
    args = parse_args()
    dplm_py = Path(args.dplm_python)
    if not dplm_py.exists():
        raise SystemExit(f"dplm python 不存在: {dplm_py}")
    esm_py = ESMBIND_PY
    skip_raw = {s.strip() for s in args.skip.split(",") if s.strip()}
    skip = set()
    for s in skip_raw:
        skip.add(s)
        if s.isdigit():
            skip.add(STAGE_NAMES[int(s) - 1])

    tag = args.tag or time.strftime("%m%d_%H%M%S")
    run_dir = Path(args.output_dir) / f"main_{args.target_name}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir = run_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    struct_dir = run_dir / "structures"
    p5_cfg: Path | None = None

    state_path = run_dir / "pipeline_state.json"
    state = {"run_dir": str(run_dir), "target": args.target_name,
             "seed": args.seed, "tag": tag, "dplm_mode": args.dplm_mode,
             "guidance": ({"n_samples": args.guidance_n_samples,
                           "beta": args.guidance_beta}
                          if args.dplm_mode == "guided" else None),
             "stages": {}}
    env_gpu = {"CUDA_VISIBLE_DEVICES": args.gpu} if args.gpu else None

    def record(idx: int, name: str, status: str, artifacts=None, elapsed=None):
        state["stages"][name] = {"index": idx, "status": status,
                                 "artifacts": artifacts or {},
                                 "elapsed_s": elapsed}
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))

    def gate(idx: int, name: str) -> None:
        if idx > args.stop_after:
            raise StopPipeline(f"--stop-after {args.stop_after} "
                               f"(S{idx} 未运行)")

    def artifact_ok(idx: int, name: str, check, artifact_names: dict) -> bool:
        """断点续跑: 产物存在且未被 skip/force → 跳过该阶段."""
        if args.force or name in skip:
            return False
        try:
            check()
        except Exception as e:
            return False
        print(f"[main] S{idx} {name} 跳过 (产物已存在, 断点续跑)")
        record(idx, name, "skipped", artifact_names)
        return True

    # ---------- S1 halluc (esmbind): inline 中间态捕获 ----------
    idx, name = 1, "halluc"
    cap_glob = str(run_dir / "phase1" / "**" / "captured_state.pt")
    try:
        gate(idx, name)
    except StopPipeline as e:
        print(f"[main] S{idx} {name}: {e}")
        record(idx, name, "not_run")
    else:
        cap: Path | None = None
        if not args.force and name not in skip:
            hits = sorted(globmod.glob(cap_glob, recursive=True))
            if hits:
                cap = Path(hits[0])
                print(f"[main] S1 {name} 跳过 (产物已存在: {cap})")
                record(idx, name, "skipped",
                       {"captured_state": str(cap)})
        if cap is None:
            cmd = [str(esm_py), str(_HERE / "run_halluc.py"),
                   "--target-name", args.target_name,
                   "--seed", str(args.seed),
                   "--max-steps", str(args.p1_max_steps),
                   "--output-dir", str(run_dir / "phase1"), "--tag", "p1"]
            if args.target_sequence:
                cmd += ["--target-sequence", args.target_sequence]
            if args.no_hotspots:
                cmd += ["--no-hotspots"]
            if args.es_disable:
                cmd += ["--es-disable"]
            if args.fold_captured:
                cmd += ["--fold-captured"]
            elapsed = run_stage(name, idx, cmd, log_dir / "s1_halluc.log",
                                env_gpu)
            cap = Path(sorted(globmod.glob(cap_glob, recursive=True))[0])
            record(idx, name, "done", {"captured_state": str(cap)}, elapsed)

    # ---------- S2 fold (esmbind): 中间态折叠 ----------
    idx, name = 2, "fold"
    pdb_glob = str(struct_dir / "*.pdb")
    try:
        gate(idx, name)
    except StopPipeline as e:
        print(f"[main] S{idx} {name}: {e}")
        record(idx, name, "not_run")
    else:
        fold_pdb: Path | None = None
        if not args.force and name not in skip:
            hits = sorted(globmod.glob(pdb_glob))
            if hits:
                fold_pdb = Path(hits[0])
                print(f"[main] S2 {name} 跳过 (产物已存在: {fold_pdb})")
                record(idx, name, "skipped", {"pdb": str(fold_pdb)})
        if fold_pdb is None:
            cmd = [str(esm_py), str(_HERE / "fold_complex.py"),
                   "--target-name", args.target_name,
                   "--state-pt", str(cap),
                   "--out-dir", str(struct_dir),
                   "--seed", str(args.seed)]
            if args.target_sequence:
                cmd += ["--target-sequence", args.target_sequence]
            elapsed = run_stage(name, idx, cmd, log_dir / "s2_fold.log",
                                env_gpu)
            fold_pdb = Path(sorted(globmod.glob(pdb_glob))[0])
            record(idx, name, "done", {"pdb": str(fold_pdb)}, elapsed)

    # ---------- S3 tokens (dplm): 结构 -> 结构 token ----------
    idx, name = 3, "tokens"
    tok_json = struct_dir / "binder.tokens.json"
    tok_fasta = struct_dir / "binder.tokens.fasta"
    try:
        gate(idx, name)
    except StopPipeline as e:
        print(f"[main] S{idx} {name}: {e}")
        record(idx, name, "not_run")
    else:
        if not args.force and name not in skip and tok_json.exists():
            print(f"[main] S3 {name} 跳过 (产物已存在: {tok_json})")
            record(idx, name, "skipped", {"tokens": str(tok_json)})
        else:
            cmd = [str(dplm_py), str(_HERE / "pdb_to_tokens.py"),
                   "--pdb", str(fold_pdb), "--chain", "last",
                   "--roundtrip",
                   "--out", str(tok_json), "--fasta", str(tok_fasta)]
            elapsed = run_stage(name, idx, cmd, log_dir / "s3_tokens.log",
                                env_gpu)
            record(idx, name, "done",
                   {"tokens": str(tok_json), "fasta": str(tok_fasta)},
                   elapsed)

    # ---------- S4 dplm (dplm): 条件化生成候选概率矩阵 ----------
    idx, name = 4, "dplm"
    probs_path = run_dir / "dplm_candidates.probs.pt"
    cands_json = run_dir / "dplm_candidates.json"
    try:
        gate(idx, name)
    except StopPipeline as e:
        print(f"[main] S{idx} {name}: {e}")
        record(idx, name, "not_run")
    else:
        if not args.force and name not in skip and probs_path.exists():
            print(f"[main] S4 {name} 跳过 (产物已存在: {probs_path})")
            record(idx, name, "skipped",
                   {"probs": str(probs_path), "candidates": str(cands_json)})
        else:
            cmd = [str(dplm_py), str(_HERE / "dplm2bit_cond.py"),
                   "--simplex-pt", str(cap),
                   "--struct-tokens-json", str(tok_json),
                   "--num-seqs", str(args.gen_num_seqs),
                   "--max-iter", str(args.gen_max_iter),
                   "--seed", str(args.seed),
                   "--save-probs", str(probs_path),
                   "--out", str(cands_json)]
            if args.dplm_mode == "guided":
                seq, hotspots = resolve_target_for_oracle(args)
                cmd += ["--mode", "guided",
                        "--struct-mode", "consensus",
                        "--target-sequence", seq,
                        "--n-samples", str(args.guidance_n_samples),
                        "--guidance-beta", str(args.guidance_beta)]
                if hotspots:
                    cmd += ["--target-hotspot-ids"] + list(hotspots)
            elapsed = run_stage(name, idx, cmd, log_dir / "s4_dplm.log",
                                env_gpu)
            record(idx, name, "done",
                   {"probs": str(probs_path), "candidates": str(cands_json),
                    "dplm_mode": args.dplm_mode},
                   elapsed)

    # ---------- S5 condhall (esmbind): 条件化 hallucination 最终设计 ----------
    idx, name = 5, "condhall"
    p5_glob = str(run_dir / "phase5" / "**" / "run_config.json")
    try:
        gate(idx, name)
    except StopPipeline as e:
        print(f"[main] S{idx} {name}: {e}")
        record(idx, name, "not_run")
    else:
        if not args.force and name not in skip and (
                hits5 := sorted(globmod.glob(p5_glob, recursive=True))):
            p5_cfg = Path(hits5[0])
            print(f"[main] S5 {name} 跳过 (产物已存在: {p5_cfg})")
            record(idx, name, "skipped", {"run_config": str(p5_cfg)})
        else:
            cmd = [str(esm_py), str(_HERE / "cond_halluc.py"),
                   "--init-probs-pt", str(probs_path),
                   "--init-lane", str(args.init_lane),
                   "--target-name", args.target_name,
                   "--seed", str(args.seed),
                   "--max-steps", str(args.p5_max_steps),
                   "--output-dir", str(run_dir / "phase5"), "--tag", "p5"]
            if args.target_sequence:
                cmd += ["--target-sequence", args.target_sequence]
            if args.no_hotspots:
                cmd += ["--no-hotspots"]
            if args.es_disable:
                cmd += ["--es-disable"]
            elapsed = run_stage(name, idx, cmd, log_dir / "s5_condhall.log",
                                env_gpu)
            p5_cfg = Path(sorted(
                globmod.glob(p5_glob, recursive=True))[0])
            record(idx, name, "done", {"run_config": str(p5_cfg)}, elapsed)

    # ---------- 汇总 ----------
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
    print(f"\n{'=' * 70}\n[main] 流水线结束 -> {run_dir}")
    for sname in STAGE_NAMES:
        st = state["stages"].get(sname, {})
        print(f"  S{st.get('index', '?')} {sname:<9} {st.get('status', '?')}")
    if p5_cfg is not None:
        p5 = json.loads(p5_cfg.read_text())
        print(f"  最终设计: {str(p5.get('final_sequence', '?'))[:60]}...")
        ff = p5.get("final_fold", {})
        print(f"  终评:     iPTM={ff.get('iptm')} "
              f"pair={ff.get('pair_chains_iptm')} ipSAE={ff.get('ipsae')}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
