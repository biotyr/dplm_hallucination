# fusion/extract_intermediate.py
"""hallucination 中间态提取 — 阈值驱动的轨迹回溯 (loss / 结晶度双族条件).

用途 (2026-12-08): 在 LossMonitor 记录的优化轨迹上, 按 "各项 loss + 结晶度"
两族阈值找 **最早同时满足全部条件** 的优化步, 返回该步的 pgd 单纯形概率
``x [B, L, 20]`` —— 供后续作为 DPLM 的部分条件 (partial_masks 侧) 使用.

接口形态: **函数调用, 结果留在内存, 不写任何文件** (提取本身零落盘;
全轨迹的单纯形概率已由 monitor.pt 持久化, 提取只做回溯). 典型流程:

    from halluc_monitor import LossMonitor, install_hooks
    from extract_intermediate import extract_intermediate_state
    import esmcp.binder_design as bd

    monitor = LossMonitor(run_dir, batch_size=1, expect_steps=bd.STEPS)
    install_hooks(bd, monitor)
    best_sequences, trajectory, critic_results = design.design(...)

    res = extract_intermediate_state(
        monitor,                                   # 也可传 monitor.pt 路径
        # loss_thresholds=None 即用暂定默认:
        #   intra 1.5 / inter 2.0 / epitope 0.5 / glob 0.3 / plm 2.75 /
        #   total 不设 (接入 DPLM 后再探索)
        crystal_thresholds={"n_decided": 0.5},     # 比例: 已定位置 ≥ L/2
        min_step=10,
    )
    if res.found:
        x = res.state          # [B, L, 20] float32, 该步单纯形概率 (clone)
        step = res.step        # 对应引擎优化步

阈值语义:
  - **合取**: 一步需同时满足全部 *已设值* 的条件; value=None 的条件视为
    占位 (不生效) —— 阈值定标前可先摆好接口.
  - **默认阈值**: loss_thresholds=None 启用 DEFAULT_LOSS_THRESHOLDS
    (2026-12-08 暂定: intra 1.5 / inter 2.0 / epitope 0.5 / glob 0.3 /
    plm 2.75 / total 不设); 传 dict 整体替换.
  - **direction**: "le" (指标 ≤ 阈值, loss 族默认) / "ge" (≥, 结晶度族默认).
  - **n_decided 阈值 = binder 长度比例** (0-1], 如 0.5 = ≥L/2 —— 随 binder
    实际长度自适应; 监控记录仍是绝对计数 (top1 ≥ 0.8 计 "已定"),
    提取归一在 _normalize_source 完成.
  - **window**: None = 瞬时值; k = 末 k 步滚动均值 (含当前步, 与引擎
    fold_rescue 的 state["intra"][-k:] 口径一致). require_full_window=True
    (默认) 时窗口未满的步不参与判定 (防止 step0 单点窗口误触发).
  - **指标口径**: batch-mean (与 fold_rescue 的 batch-mean intra 一致);
    实践中 batch_size=1, 即 lane 本身.
  - **min_step**: 结果步号下界 (防止过早状态被选中; 比较对象为引擎步号).

提取对象: 该步 **更新后的单纯形状态 x_new** (与 top1_mean/n_decided 同源).
被折叠的动量外推点 (x + 0.25·(x − x_prev)) 是另一个量, 可由 states[t−1],
states[t−2] 重建 —— 如需 "折叠视角" 再扩展.

定标辅助 (阈值数值后续测试获得):
  - ``summarize_series(source)``: 打印全部可阈值指标的 min/max/first/last
    @step (直接对 monitor.pt 使用) —— 定标前的数据鸟瞰;
  - 未命中时结果里的 ``condition_report`` 给出每个条件的首次满足步与全程
    最优值, ``nearest`` 给出满足条件数最多的步 —— 阈值靠哪个方向调, 一眼可见.

条件名白名单: loss 族 = 监控里实际出现的 loss 键 (缺项如无热点 run 的
epitope_loss 会报错并列出可用名); 结晶度族 = {"top1_mean", "n_decided"}.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import torch

from halluc_monitor import LossMonitor  # noqa: F401  (类型判断用)

CRYSTAL_METRICS = ("top1_mean", "n_decided")
DIRECTIONS = ("le", "ge")

# loss 阈值暂定值 (2026-12-08 用户定标; 接入 DPLM 后再探索).
# loss_thresholds=None 时启用本组默认; 传 dict 则整体替换.
# "total_loss": None 为占位 —— 用户明确不设 total 阈值.
DEFAULT_LOSS_THRESHOLDS = {
    "intra_contact_loss": 1.5,
    "inter_contact_loss": 2.0,
    "epitope_loss": 0.5,
    "glob_loss": 0.3,
    "plm_loss": 2.75,
    "total_loss": None,
}


# ---- 阈值接口 ---------------------------------------------------------------


@dataclass(frozen=True)
class LossThreshold:
    """单项 loss 阈值. value=None 为占位 (不生效, 阈值待定标)."""

    name: str            # 监控 losses 键, 如 "intra_contact_loss"
    value: float | None = None
    direction: str = "le"        # "le": ≤阈值 (loss 降到位); "ge": ≥
    window: int | None = None    # None=瞬时; k=末 k 步滚动均值 (含当前步)


@dataclass(frozen=True)
class CrystalThreshold:
    """单项结晶度阈值. value=None 为占位 (不生效, 阈值待定标).

    metric="n_decided" 时 value 按 **binder 长度比例** 解释 (0-1],
    如 0.5 = 已定位置数 ≥ L/2 —— 阈值随 binder 实际长度自适应
    (2026-12-08 用户定标; 监控记录仍是绝对计数, 提取时归一).
    """

    metric: str          # "top1_mean" | "n_decided" (后者按比例解释)
    value: float | None = None
    direction: str = "ge"        # "ge": ≥阈值 (结晶到位); "le": ≤
    window: int | None = None    # None=瞬时; k=末 k 步滚动均值 (含当前步)


@dataclass
class IntermediateState:
    """提取结果. found=False 时 state/step 为 None, 看 condition_report/nearest."""

    found: bool
    step: int | None = None                 # 引擎优化步号
    state: torch.Tensor | None = None       # [B, L, 20] 单纯形概率 (clone)
    metrics: dict[str, float] = field(default_factory=dict)  # 判定用指标值@该步
    phase: int | None = None                # 该步生效的 fold-rescue 阶段
    sequence: str | None = None             # argmax 序列 (with_sequence=True)
    condition_report: list[dict] = field(default_factory=list)
    nearest: dict | None = None             # 未命中时: 满足条件数最多的步


# ---- 输入归一 ---------------------------------------------------------------


def _norm_loss(spec) -> list[LossThreshold]:
    if spec is None:
        return []
    if isinstance(spec, dict):
        return [
            LossThreshold(name=k, value=None if v is None else float(v))
            for k, v in spec.items()
        ]
    return list(spec)


def _norm_crystal(spec) -> list[CrystalThreshold]:
    if spec is None:
        return []
    if isinstance(spec, dict):
        return [
            CrystalThreshold(metric=k, value=None if v is None else float(v))
            for k, v in spec.items()
        ]
    return list(spec)


@dataclass
class _Series:
    """归一化的轨迹序列 (batch-mean; n_decided 已归一为 binder 长度比例)."""

    steps: list[int]                    # 引擎步号
    loss: dict[str, list[float]]
    crystal: dict[str, list[float]]     # n_decided 存比例 (0-1], 其余原值
    phase: list[int]
    batch_size: int
    binder_length: int                  # L = 单纯形概率的位置数 (binder 残基数)
    state_getter: object                # t -> [B, L, 20] tensor

    @property
    def n(self) -> int:
        return len(self.steps)


def _mean(lanes) -> float:
    return sum(lanes) / len(lanes)


def _normalize_source(source) -> _Series:
    if isinstance(source, LossMonitor):
        recs = source.records
        if not recs or not source.states:
            raise ValueError("LossMonitor 无记录/无状态; 先完成一次设计运行")
        binder_length = int(source.states[0].shape[-2])
        # 各序列长度必须一致 (缺项按 NaN 记, 保证对齐)
        loss = {
            name: [
                _mean(r["losses"][name])
                if name in r["losses"]
                else float("nan")
                for r in recs
            ]
            for name in {k for r in recs for k in r["losses"]}
        }
        crystal = {}
        for m in CRYSTAL_METRICS:
            if all(m in r for r in recs):
                crystal[m] = [_mean(r[m]) for r in recs]
        return _Series(
            steps=[int(r["step"]) for r in recs],
            loss=loss,
            crystal=_as_ratio(crystal, binder_length),
            phase=[int(r["phase"]) for r in recs],
            batch_size=source.batch_size,
            binder_length=binder_length,
            state_getter=lambda t: source.states[t],
        )
    if isinstance(source, dict):
        payload = source
    elif isinstance(source, (str, Path)):
        payload = torch.load(Path(source), map_location="cpu", weights_only=False)
    else:
        raise TypeError(
            f"source 类型不支持: {type(source).__name__} "
            "(LossMonitor | monitor.pt dict | monitor.pt 路径)"
        )
    if payload.get("states") is None:
        raise ValueError("monitor.pt 无 states (单纯形概率未留存)")
    binder_length = int(payload["states"].shape[2])
    return _Series(
        steps=[int(s) for s in payload["steps"].tolist()],
        loss={
            name: mat.mean(dim=1).tolist()
            for name, mat in payload["losses"].items()
        },
        crystal=_as_ratio(
            {
                m: payload[m].mean(dim=1).tolist()
                for m in CRYSTAL_METRICS
                if m in payload
            },
            binder_length,
        ),
        phase=[int(p) for p in payload["phase"].tolist()],
        batch_size=payload["losses"][next(iter(payload["losses"]))].shape[1],
        binder_length=binder_length,
        state_getter=lambda t: payload["states"][t],
    )


def _as_ratio(crystal: dict[str, list[float]], binder_length: int) -> dict:
    """n_decided 绝对计数 -> binder 长度比例 (阈值随 binder 长度自适应)."""
    if "n_decided" in crystal and binder_length > 0:
        crystal["n_decided"] = [v / binder_length for v in crystal["n_decided"]]
    return crystal


# ---- 条件求值 ---------------------------------------------------------------


def _eval_at(series: _Series, kind: str, name: str, window: int | None,
             t: int, require_full_window: bool) -> float | None:
    base = series.loss[name] if kind == "loss" else series.crystal[name]
    if window is None:
        return base[t]
    lo = max(0, t - window + 1)
    if require_full_window and (t - lo + 1) < window:
        return None  # 窗口未满: 该步不参与判定
    seg = base[lo : t + 1]
    return sum(seg) / len(seg)


def _passes(v: float | None, target: float, direction: str) -> bool:
    if v is None or v != v:  # None / NaN 均视为未满足
        return False
    return v <= target if direction == "le" else v >= target


# ---- 主入口 -----------------------------------------------------------------


def extract_intermediate_state(
    source,
    loss_thresholds=None,
    crystal_thresholds=None,
    *,
    min_step: int = 0,
    require_full_window: bool = True,
    with_sequence: bool = False,
) -> IntermediateState:
    """在监控轨迹上找最早满足全部阈值条件的步, 返回该步单纯形概率.

    Parameters
    ----------
    source
        LossMonitor 实例 (进程内) / monitor.pt 的 payload dict / monitor.pt 路径.
    loss_thresholds
        None = 启用 DEFAULT_LOSS_THRESHOLDS (暂定: intra 1.5 / inter 2.0 /
        epitope 0.5 / glob 0.3 / plm 2.75 / total 不设);
        传 list[LossThreshold] 或 {name: value} 简写则整体替换
        (value=None 占位不生效).
    crystal_thresholds
        None = 不设结晶度条件; list[CrystalThreshold] 或 {metric: value} 简写.
        "n_decided" 的 value 按 **binder 长度比例** 解释 (0-1], 如 0.5 = ≥L/2.
    min_step
        结果步号下界 (引擎步号).
    require_full_window
        滚动窗口条件是否要求窗口填满才可判定 (默认 True).
    with_sequence
        结果附带 argmax 序列字符串 (惰性 import 引擎 TOKENS 映射).

    Returns
    -------
    IntermediateState
        found=True 时 state 为该步单纯形概率的 clone; found=False 时
        condition_report / nearest 提供定标诊断.
    """
    series = _normalize_source(source)
    if loss_thresholds is None:
        loss_thresholds = dict(DEFAULT_LOSS_THRESHOLDS)
    loss_conds = _norm_loss(loss_thresholds)
    crystal_conds = _norm_crystal(crystal_thresholds)

    # ---- 校验 (含占位条件: 名字拼错立即报错) ----
    seen = set()
    active = []  # (key, kind, name, value, direction, window)
    report: list[dict] = []
    for kind, conds in (("loss", loss_conds), ("crystal", crystal_conds)):
        pool = series.loss if kind == "loss" else series.crystal
        avail = sorted(pool)
        for c in conds:
            name = c.name if kind == "loss" else c.metric
            if c.direction not in DIRECTIONS:
                raise ValueError(f"{kind} 条件 {name!r}: direction 只支持 {DIRECTIONS}")
            if name not in pool:
                raise ValueError(
                    f"{kind} 条件 {name!r} 不在本轨迹记录中; 可用: {avail}"
                )
            if (kind, name) in seen:
                raise ValueError(f"{kind} 条件 {name!r} 重复")
            seen.add((kind, name))
            if c.window is not None and (
                not isinstance(c.window, int) or c.window < 1
            ):
                raise ValueError(f"{kind} 条件 {name!r}: window 须为正整数或 None")
            if c.value is None:
                report.append(
                    {"kind": kind, "name": name,
                     "status": "placeholder (value=None, 不生效)"}
                )
                continue
            key = name
            active.append((key, kind, name, float(c.value), c.direction, c.window))

    if not active:
        raise ValueError(
            "未提供任何生效阈值 (全部 value=None); 先用 summarize_series 定标"
        )
    if series.n == 0:
        raise ValueError("监控轨迹为空")

    # ---- 全轨迹求值 ----
    first_met: dict[str, int | None] = {k: None for k, *_ in active}
    best: dict[str, tuple[float, int]] = {}  # key -> (value, step)
    ok_by_t: list[bool] = []
    sat_by_t: list[int] = []
    for t in range(series.n):
        sat = 0
        ok = True
        for key, kind, name, value, direction, window in active:
            v = _eval_at(series, kind, name, window, t, require_full_window)
            if v is not None and v == v:
                cur = best.get(key)
                better = (
                    cur is None
                    or (v < cur[0] if direction == "le" else v > cur[0])
                )
                if better:
                    best[key] = (v, series.steps[t])
                if _passes(v, value, direction):
                    sat += 1
                    if first_met[key] is None:
                        first_met[key] = series.steps[t]
                else:
                    ok = False
            else:
                ok = False
        ok_by_t.append(ok)
        sat_by_t.append(sat)

    # ---- 选中: 最早 (步号 ≥ min_step) 且全部条件满足 ----
    hit = next(
        (t for t in range(series.n)
         if series.steps[t] >= min_step and ok_by_t[t]),
        None,
    )
    report.extend(
        {
            "kind": kind,
            "name": name,
            "target": value,
            "direction": direction,
            "window": window,
            "first_met_step": first_met[key],
            "best_value": best.get(key, (None, None))[0],
            "best_step": best.get(key, (None, None))[1],
        }
        for key, kind, name, value, direction, window in active
    )

    if hit is None:
        max_sat = max(sat_by_t)
        nearest_t = sat_by_t.index(max_sat)
        return IntermediateState(
            found=False,
            condition_report=report,
            nearest={
                "step": series.steps[nearest_t],
                "satisfied": max_sat,
                "total": len(active),
                "metrics": {
                    key: _eval_at(series, kind, name, window, nearest_t,
                                  require_full_window)
                    for key, kind, name, _, _, window in active
                },
            },
        )

    metrics = {
        key: _eval_at(series, kind, name, window, hit, require_full_window)
        for key, kind, name, _, _, window in active
    }
    state = series.state_getter(hit).detach().clone()
    seq = _argmax_sequence(state) if with_sequence else None
    return IntermediateState(
        found=True,
        step=series.steps[hit],
        state=state,
        metrics=metrics,
        phase=series.phase[hit],
        sequence=seq,
        condition_report=report,
    )


def _argmax_sequence(state: torch.Tensor) -> str:
    """[B, L, 20] 单纯形概率 -> argmax 序列 (引擎 TOKENS/PROTEIN_3TO1 映射)."""
    import sys

    try:
        import esmcp.binder_design as bd
    except ModuleNotFoundError:
        # 独立分析场景 (不经 run_halluc.py): 自举 refrepos 引擎路径,
        # 沿用 refrepos 零写入纪律
        engine = (
            Path(__file__).resolve().parent.parent
            / "refrepos" / "esmfold2-hallucination"
        )
        sys.dont_write_bytecode = True
        if str(engine) not in sys.path:
            sys.path.insert(0, str(engine))
        import esmcp.binder_design as bd
    from esm.models.esmfold2.constants import PROTEIN_3TO1

    token_ids = state.argmax(dim=-1)[0]  # [L] (20 维 aa 轴)
    return "".join(
        PROTEIN_3TO1[bd.TOKENS[int(t) + 2]] for t in token_ids.tolist()
    )


# ---- 定标辅助 ---------------------------------------------------------------


def summarize_series(source) -> None:
    """打印轨迹上全部可阈值指标的鸟瞰 (定标阈值前先看这个)."""
    series = _normalize_source(source)
    print(f"[extract] 轨迹: {series.n} 步 (步号 {series.steps[0]}.."
          f"{series.steps[-1]}), batch_size={series.batch_size}")
    print(f"[extract] {'指标':<24} {'min@step':>16} {'max@step':>16} "
          f"{'first':>10} {'last':>10}")
    rows = [("loss", k, v) for k, v in sorted(series.loss.items())]
    rows += [("crystal", k, v) for k, v in sorted(series.crystal.items())]
    for kind, name, vals in rows:
        clean = [(v, t) for t, v in enumerate(vals) if v == v]
        if not clean:
            continue
        vmin = min(clean, key=lambda p: p[0])
        vmax = max(clean, key=lambda p: p[0])
        print(
            f"[extract] {name:<24} "
            f"{vmin[0]:>10.4f}@{series.steps[vmin[1]]:<4d} "
            f"{vmax[0]:>10.4f}@{series.steps[vmax[1]]:<4d} "
            f"{vals[0]:>10.4f} {vals[-1]:>10.4f}"
        )


def main() -> None:
    p = argparse.ArgumentParser(
        description="中间态提取定标辅助: 对 monitor.pt 打印指标鸟瞰 "
        "(阈值提取本身走 Python API extract_intermediate_state)"
    )
    p.add_argument("monitor_pt", nargs="?", default=None,
                   help="monitor.pt 路径; 缺省时打印本帮助")
    args = p.parse_args()
    if args.monitor_pt is None:
        p.print_help()
        return
    summarize_series(args.monitor_pt)


if __name__ == "__main__":
    main()
