# fusion/halluc_monitor.py
"""LossMonitor — ESMFold2 hallucination 优化的逐步 loss / 状态监控.

目的 (2026-12-08): 监视每步各项 loss (intra/inter/glob/epitope/plm/total) 的
具体数值, 并留存 pgd 单纯形概率, 作为后续 "阈值提取部分优化中间态" 方案的
数据基座. 本模块只做记录, 不做任何触发 / 干预决策.

接入机制 (引擎零改动): ``binder_design.design_binder`` 的 run_step 每步依次
调用 4 个模块级函数 (均以裸名走模块全局命名空间查找):

    compute_structure_losses            -> 各项 loss [B]
    update_fold_rescue_schedule (热点)  -> 入参带引擎 global_step (权威步号)
    compute_esmc_pseudoperplexity_nll   -> plm_loss [B]
    pgd_update                          -> 单纯形状态更新, 返回新态

``install_hooks`` 在模块对象上把它们替换为 "调用原函数 + 喂监控" 的包装 ——
与 run_stage1.py 运行时覆盖 bd.STEPS 同一机制, 引擎文件逐字节不动.

记录口径 (monitor_log.jsonl 每步一行, 实时 flush):
  step              引擎 global_step (fold_rescue 运行时来自钩子入参;
                    无 fold_rescue 时为内部计数, 两者一致)
  losses.*          intra/inter/glob/epitope/plm/total, 每 batch lane 数值
  phase             该步 loss 计算时生效的 fold-rescue 阶段 (引擎语义: 相变
                    自下一步起生效); phase_after = 本步触发的相变 (如有)
  intra_last5_mean / intra_last10_mean
                    intra 批均值滚动窗口 (含当前步), 与引擎 fold_rescue 的
                    检查窗口 (state["intra"][-5:] / [-10:], 先 append 再取)
                    同口径 —— 后续阈值设计直接沿用这两个量
  disp              ‖x_new − x‖_F  本步单纯形状态实际位移 (每 lane)
  rel_disp          disp / ‖x_new‖_F  相对位移 (运动衰减早停判据的输入,
                    2026-12-10; 定标: 近 20 步均值 < 0.055 = 游走期)
  vel               ‖x − x_prev‖_F  动量输入 (折叠外推点距 = PGD_MOMENTUM·vel)
  top1_mean         每位置最大概率的 batch 平均 (结晶度)
  n_decided         top1 ≥ TOP1_DECIDED_THRESHOLD (0.5) 的位置数
  t_s               自监控启动的累计秒数

monitor.pt (finalize 时): losses {name: [T,B]} / disp/vel/top1_mean/
n_decided [T,B] / intra_last5_mean / intra_last10_mean [T] / phase [T] /
states [T,B,L,20] float32 (单纯形概率全程留存 —— 后续阈值提取的原始素材) /
events (fold-rescue 事件原样) / config (运行元信息).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

# 汇总打印与 monitor.pt 的首选列序 (缺列自动跳过, 顺序外的按字典序殿后)
LOSS_ORDER = (
    "intra_contact_loss",
    "inter_contact_loss",
    "glob_loss",
    "epitope_loss",
    "plm_loss",
    "total_loss",
)

# "位置已被Argmax决定" 的概率阈值 (仅监控统计, 不参与任何引擎行为)
# 2026-12-09: 0.8 -> 0.5 (用户定标: 20 选 1 下单选项独占 0.5 已明确表达
# 模型偏好; 均匀基线 0.05, 0.5 = 10 倍均匀)
TOP1_DECIDED_THRESHOLD = 0.5


def _lanes(v) -> list[float]:
    """[B] tensor 或标量 -> 每 lane float 列表 (detach+cpu, 不触碰 autograd 图)."""
    if torch.is_tensor(v):
        return [
            float(x) for x in v.detach().float().cpu().reshape(-1).tolist()
        ]
    return [float(v)]


class LossMonitor:
    """每步记录 loss / 相变 / 单纯形状态; 只读旁观, 不改变引擎行为."""

    def __init__(
        self,
        out_dir,
        batch_size: int,
        run_label: str = "",
        expect_steps: int | None = None,
        persist: bool = True,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = int(batch_size)
        self.expect_steps = expect_steps
        self.run_label = run_label
        self.persist = persist  # False = 全程内存 (inline 流程不落轨迹)

        if persist:
            self._jsonl_path = self.out_dir / "monitor_log.jsonl"
            self._jsonl = self._jsonl_path.open("w")
        else:
            self._jsonl_path = None
            self._jsonl = None
        self._pending: dict | None = None  # 组装中的当前步 record

        self.records: list[dict] = []
        self.states: list[torch.Tensor] = []  # 每步 x_new [B,L,20] cpu float32
        self.phase = 1  # 当前生效的 fold-rescue 阶段
        self.events: list[dict] = []  # fold-rescue 事件 (引擎原样快照)
        self.config: dict = {}  # 运行元信息 (runner 填充)
        self.t0 = time.time()

    # ---- 引擎钩子入口 (install_hooks 按 run_step 内调用顺序接入) ----

    def on_losses(self, losses: dict) -> None:
        """compute_structure_losses 返回后: 记录各项 loss."""
        self._pending = {
            "step": len(self.records),
            "phase": self.phase,
            "losses": {k: _lanes(v) for k, v in losses.items()},
        }

    def on_rescue(self, engine_step, phase_before, phase_after, events) -> None:
        """update_fold_rescue_schedule 返回后: 对齐引擎步号 + 相变/事件."""
        if self._pending is not None:
            self._pending["step"] = int(engine_step)  # 引擎权威步号
        if phase_after != phase_before:
            self.phase = int(phase_after)
            if self._pending is not None:
                self._pending["phase_after"] = int(phase_after)
            print(
                f"[monitor] step {engine_step}: fold-rescue phase "
                f"{phase_before} -> {phase_after}",
                flush=True,
            )
        self.events = [dict(e) for e in events]

    def on_plm(self, plm_loss) -> None:
        """compute_esmc_pseudoperplexity_nll 返回后: 补记 plm_loss."""
        if self._pending is not None:
            self._pending["losses"]["plm_loss"] = _lanes(plm_loss)

    def on_state(self, x, x_prev, x_new) -> None:
        """pgd_update 返回后: 记录位移/结晶度并留存单纯形概率, 落一行 JSONL.

        x = 本步更新前状态, x_prev = 上一步状态 (动量输入), x_new = 更新后
        状态 —— 与引擎 ``pgd_update(x, x_prev, ...) -> (x, x_new)`` 对应.
        """
        rec = self._pending
        if rec is None:  # 调用序异常的保底 (正常序: losses -> rescue -> plm -> pgd)
            rec = {"step": len(self.records), "phase": self.phase, "losses": {}}
        x_cur = x.detach().float().cpu()
        x_prev_c = x_prev.detach().float().cpu()
        x_new_c = x_new.detach().float().cpu()
        top1 = x_new_c.max(dim=-1).values  # [B, L]
        x_norm = x_new_c.norm(dim=(-1, -2)).clamp_min(1e-8)
        rec.update(
            {
                "disp": _lanes((x_new_c - x_cur).norm(dim=(-1, -2))),
                "vel": _lanes((x_cur - x_prev_c).norm(dim=(-1, -2))),
                # 相对位移 = ‖x_new − x‖ / ‖x_new‖ (运动衰减判据的输入,
                # 2026-12-10; 单纯形行范数 ≤1, ‖x‖_F ~ O(√L))
                "rel_disp": _lanes(
                    (x_new_c - x_cur).norm(dim=(-1, -2)) / x_norm
                ),
                "top1_mean": _lanes(top1.mean(dim=-1)),
                "n_decided": _lanes(
                    (top1 >= TOP1_DECIDED_THRESHOLD).sum(dim=-1)
                ),
            }
        )
        self._flush(rec, x_new_c)

    # ---- 内部 ----

    def _flush(self, rec: dict, state: torch.Tensor) -> None:
        rec = dict(rec)
        rec["t_s"] = round(time.time() - self.t0, 1)
        # intra 滚动窗口 (batch-mean), 与引擎 fold_rescue 检查口径一致:
        # 引擎先 append 当前步再取 state["intra"][-5:]/[-10:], 故窗口含当前步
        means = [
            sum(lanes) / len(lanes)
            for r in self.records
            if (lanes := r["losses"].get("intra_contact_loss"))
        ]
        cur = rec["losses"].get("intra_contact_loss")
        if cur:
            means.append(sum(cur) / len(cur))
        if means:
            rec["intra_last5_mean"] = round(
                sum(means[-5:]) / len(means[-5:]), 6
            )
            rec["intra_last10_mean"] = round(
                sum(means[-10:]) / len(means[-10:]), 6
            )
        self.records.append(rec)
        self.states.append(state)
        if self._jsonl is not None:
            self._jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._jsonl.flush()
        self._pending = None

    # ---- 收尾 ----

    def _stack(self, field: str) -> torch.Tensor:
        rows = []
        for r in self.records:
            lanes = r.get(field) or []
            rows.append(
                [float(v) for v in lanes[: self.batch_size]]
                + [float("nan")]
                * max(0, self.batch_size - len(lanes))
            )
        return torch.tensor(rows, dtype=torch.float32)

    def _stack_losses(self) -> dict[str, torch.Tensor]:
        names: set[str] = set()
        for r in self.records:
            names.update(r["losses"].keys())
        out = {}
        for name in sorted(names):
            rows = []
            for r in self.records:
                lanes = r["losses"].get(name) or []
                rows.append(
                    [float(v) for v in lanes[: self.batch_size]]
                    + [float("nan")]
                    * max(0, self.batch_size - len(lanes))
                )
            out[name] = torch.tensor(rows, dtype=torch.float32)
        return out

    def finalize(self, save: bool = True) -> dict | None:
        """汇总张量落盘 monitor.pt 并打印摘要 (persist=False 时跳过落盘)."""
        n = len(self.records)
        if self._jsonl is not None:
            self._jsonl.close()
        if n == 0:
            print("[monitor] 无记录 (0 steps); 跳过汇总")
            return None
        if self.expect_steps is not None and n != int(self.expect_steps):
            print(
                f"[monitor] WARNING: 记录 {n} 步 != 预期 {self.expect_steps}"
            )

        losses = self._stack_losses()
        states = torch.stack(self.states) if self.states else None
        payload = {
            "config": self.config,
            "run_label": self.run_label,
            "steps": torch.tensor([int(r["step"]) for r in self.records]),
            "phase": torch.tensor([int(r["phase"]) for r in self.records]),
            "phase_after": torch.tensor(
                [int(r.get("phase_after", r["phase"])) for r in self.records]
            ),
            "losses": losses,
            "disp": self._stack("disp"),
            "rel_disp": self._stack("rel_disp"),
            "vel": self._stack("vel"),
            "top1_mean": self._stack("top1_mean"),
            "n_decided": self._stack("n_decided"),
            "intra_last5_mean": torch.tensor(
                [
                    float(r.get("intra_last5_mean", float("nan")))
                    for r in self.records
                ]
            ),
            "intra_last10_mean": torch.tensor(
                [
                    float(r.get("intra_last10_mean", float("nan")))
                    for r in self.records
                ]
            ),
            "states": states,  # [T, B, L, 20] float32
            "events": self.events,
        }
        if save and self.persist:
            torch.save(payload, self.out_dir / "monitor.pt")
        self._print_summary(n, losses, payload["phase"])
        return payload

    def _print_summary(self, n: int, losses: dict, phase: torch.Tensor) -> None:
        names = [m for m in LOSS_ORDER if m in losses] + sorted(
            set(losses) - set(LOSS_ORDER)
        )
        print(f"[monitor] ===== 汇总: {n} steps ({self.run_label}) =====")
        print(
            f"[monitor] {'loss (batch-mean)':<24} {'前10均值':>10} "
            f"{'后10均值':>10} {'min@step':>14} {'max@step':>14}"
        )
        for name in names:
            mat = losses[name]  # [T, B]
            step_mean = mat.nanmean(dim=1)  # [T]
            flat = mat.reshape(-1)
            big = torch.where(
                torch.isnan(flat),
                torch.full_like(flat, float("-inf")),
                flat,
            )
            small = torch.where(
                torch.isnan(flat),
                torch.full_like(flat, float("inf")),
                flat,
            )
            imin = int(torch.argmin(small).item())
            imax = int(torch.argmax(big).item())
            k = min(10, n)
            first = step_mean[:k].mean().item()
            last = step_mean[-k:].mean().item()
            print(
                f"[monitor] {name:<24} {first:>10.4f} {last:>10.4f} "
                f"{flat[imin].item():>10.4f}@{imin // self.batch_size:<3d} "
                f"{flat[imax].item():>10.4f}@{imax // self.batch_size:<3d}"
            )
        timeline = []
        for t, ph in enumerate(phase.tolist()):
            if timeline and timeline[-1][0] == ph:
                timeline[-1][2] = t
            else:
                timeline.append([ph, t, t])
        print(
            "[monitor] phase 时间线: "
            + " ".join(f"P{ph}[{a}..{b}]" for ph, a, b in timeline)
        )
        idxs = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
        top1 = self._stack("top1_mean").nanmean(dim=1)
        decided = self._stack("n_decided").nanmean(dim=1)
        fmt = lambda v: f"{v:.3f}" if v == v else "nan"
        print(
            "[monitor] top1_mean: "
            + " ".join(f"{fmt(top1[i].item())}@{i}" for i in idxs)
            + f"  |  n_decided(>={TOP1_DECIDED_THRESHOLD}): "
            + " ".join(f"{decided[i].item():.0f}@{i}" for i in idxs)
        )


def install_hooks(bd, monitor: LossMonitor) -> None:
    """在 binder_design 模块对象上挂监控钩子 (运行时替换, 引擎文件零改动).

    仅支持 pgd 臂 (on_state 的位移/状态语义绑定 pgd_update 的参数序).
    """
    if getattr(bd, "_fusion_monitor_installed", False):
        raise RuntimeError(
            "fusion 监控钩子已安装过 (单进程只支持一次设计; 重复 install 会"
            "双层包装)"
        )
    orig = {
        "losses": bd.compute_structure_losses,
        "rescue": bd.update_fold_rescue_schedule,
        "plm": bd.compute_esmc_pseudoperplexity_nll,
        "pgd": bd.pgd_update,
    }

    def _teed_losses(distogram_logits, binder_length, **kw):
        out = orig["losses"](distogram_logits, binder_length, **kw)
        monitor.on_losses(out)
        return out

    def _teed_rescue(state, weights, step, intra_mean):
        before = state["phase"]
        orig["rescue"](state, weights, step, intra_mean)
        monitor.on_rescue(step, before, state["phase"], state["events"])

    def _teed_plm(esmc_model, binder_design, score_mask, batch_size=4, n_passes=4):
        out = orig["plm"](
            esmc_model,
            binder_design,
            score_mask,
            batch_size=batch_size,
            n_passes=n_passes,
        )
        monitor.on_plm(out)
        return out

    def _teed_pgd(x, x_prev, structure_grad, plm_grad, **kw):
        x_prev_new, x_new = orig["pgd"](
            x, x_prev, structure_grad, plm_grad, **kw
        )
        monitor.on_state(x, x_prev, x_new)
        return x_prev_new, x_new

    bd.compute_structure_losses = _teed_losses
    bd.update_fold_rescue_schedule = _teed_rescue
    bd.compute_esmc_pseudoperplexity_nll = _teed_plm
    bd.pgd_update = _teed_pgd
    bd._fusion_monitor_installed = True


# ---- inline 运行控制 (2026-12-09: 阈值介导早停与中间态捕获, 全程内存) ----


class RunSignal(Exception):
    """inline 运行的控制信号 (从引擎循环钩子内抛出, 编排层捕获).

    reason: "intermediate_captured" (中间态已捕获) | "early_stop" (损失趋稳);
    info: 步号/指标/触发原因等 (内存字典, 不落盘).
    """

    def __init__(self, reason: str, info: dict | None = None):
        self.reason = reason
        self.info = info or {}
        super().__init__(f"{reason}: {self.info}")


class EarlyStopConfig:
    """早停配置 (2026-12-09 用户采纳; plm 暂时取消判定):

    keys=intra+inter (相位无关键——权重跨 fold-rescue 相位恒定, 合取),
    window=5, rel=0.05, patience=2.
    plm_loss 2026-12-09 起暂时取消判定 (用户指示; 接口保留, 传 keys 即可恢复).

    **运动衰减条件 (2026-12-10 用户确认, 绝对值语义)**: move_abs 非 None 时
    启用 —— 近 move_window 步的 rel_disp (相对位移) 均值 < move_abs 才允许
    触发, 与 loss 稳定为 AND. 绝对值口径只看运动水平本身、不看变化量, 避免
    把"运动大幅下降"(负向大变化) 误判为进入稳定态.
    min_steps 历史定标 (2026-12-10, 5 条轨迹): min_steps=100 时
    lane0@117 / lane1@104 / s61@134, 无瞬态误触发; **2026-12-11 起用户
    暂取消 min_steps (cond_halluc 缺省 0)**——早停点完全由双判据定位
    (定标与多实现确认见 test/es_calibration_4lane/CALIBRATION.md 与
    test/cons_scan/CONS_SCAN.md)。
    """

    keys: tuple[str, ...] = ("intra_contact_loss", "inter_contact_loss")
    window: int = 5
    rel_delta: float | None = 0.05
    abs_delta: float | None = None
    patience: int = 2
    min_steps: int = 30
    move_abs: float | None = None   # 运动衰减绝对阈值 (None = 条件禁用)
    move_window: int = 20

    @property
    def enabled(self) -> bool:
        return self.rel_delta is not None or self.abs_delta is not None

    def __init__(self, keys=None, window=5, rel_delta=0.05, abs_delta=None,
                 patience=2, min_steps=30, move_abs=None, move_window=20):
        self.keys = tuple(keys) if keys is not None else self.keys
        self.window = window
        self.rel_delta = rel_delta
        self.abs_delta = abs_delta
        self.patience = patience
        self.min_steps = min_steps
        self.move_abs = move_abs
        self.move_window = move_window

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


class FailureGateConfig:
    """失败候选闸门配置 (2026-12-17 用户定语义 + 118 run 案例池重定标,
    见 test/failure_gate_recal/GATE_RECAL.md)。

    **语义 (2026-12-17)**: 触发 = 弃案 (编排层跳过尾窗补测择优, 终态留痕)
    —— 漏报崩溃可容忍, 错报扼杀成功设计不可容忍, 故精度优先。

    检查点上各配置 key 的窗口均值**全部**超过阈值 (AND) 才判定失败
    —— 保守逻辑, 防单键毛刺误杀好候选 (好轨迹单键早期尖峰常见, 如
    lane3 intra@30=3.09 / s61 inter@30=3.79)。
    **仅保留 step 10 检查点**: 118 run 案例池上 @10 (intra>3.0 AND
    glob>0.35) 命中 6/8 失败 (含闸门前案例 lane2) 且对 101 成功 + 6 灰区
    run **零触发**; 原 step 80 (glob>0.60) 的唯一历史触发是对成功 run 的
    误报 (b0.0005_s44 glob 0.6097, 而成功 glob@80 max=0.611 无分离),
    且不带来任何失败命中 —— 移除。
    残余 2 例漏报 (cs_b1e4 / n2_s42) 的早期可观测状态与成功 run 不可分
    (S5 侧特征与解码期 oracle loss 均在成功包络内), 属信息上限, 见
    GATE_RECAL.md。
    **运动水平不参与判定**: 成功轨迹 lane3 的 rel_disp 曲线与失败
    lane2 重合 (0.095 vs 0.090 @120), 数据上不分离。
    """

    def __init__(self, checkpoints=None, window=10):
        self.checkpoints = checkpoints or {
            10: {"intra_contact_loss": 3.0, "glob_loss": 0.35},
        }
        self.window = window


class FailureGate:
    """失败候选闸门: 按配置检查点消费逐步 loss, 触发返回判定 dict.

    push(losses) 在每个配置检查点步计算窗口均值并与阈值比较 (AND);
    首次命中后置 fired 并返回判定 (此后不再重复判定). decisions 只在
    检查点步记录 (留痕 early_stop.json).
    """

    def __init__(self, cfg: "FailureGateConfig"):
        self.cfg = cfg
        self.series: dict[str, list[float]] = {}
        self._n = 0
        self.decisions: list[dict] = []
        self.fired: dict | None = None

    def push(self, batch_mean_losses: dict[str, float]) -> dict | None:
        self._n += 1
        for k, v in batch_mean_losses.items():
            self.series.setdefault(k, []).append(float(v))
        cps = self.cfg.checkpoints.get(self._n)
        if cps is None or self.fired is not None:
            return None
        w = self.cfg.window
        values, ok = {}, True
        for k, thr in cps.items():
            s = self.series.get(k) or []
            win = s[-min(w, len(s)):] if s else []
            m = sum(win) / len(win) if win else float("nan")
            values[k] = round(m, 4)
            if not win or m <= thr:
                ok = False
        self.decisions.append({"step": self._n, "values": values,
                               "thresholds": dict(cps), "fired": ok})
        if ok:
            self.fired = {"step": self._n, "values": values,
                          "thresholds": dict(cps)}
            return self.fired
        return None


class EarlyStopper:
    """每步消费监控批均值 (+ 可选运动水平), 按配置判定; decisions 全程留痕.

    push(losses, move=None): move = 该步 rel_disp 的批均值 (None = 本步无
    运动数据, 运动门未满足 —— 保守不触发). 运动门 (move_abs 非 None 时):
    近 move_window 步 move 均值 < move_abs; 与 loss 稳定 AND 才触发.
    """

    def __init__(self, cfg: "EarlyStopConfig"):
        self.cfg = cfg
        self.series: dict[str, list[float]] = {k: [] for k in cfg.keys}
        self.move_series: list[float] = []
        self.decisions: list[dict] = []
        self._streak = 0
        self.stop_reason: dict | None = None

    def push(self, batch_mean_losses: dict[str, float],
             move: float | None = None) -> bool:
        """记录一步 (loss + 可选运动水平) 并判定; 返回是否触发早停."""
        for k in self.cfg.keys:
            self.series[k].append(
                float(batch_mean_losses.get(k, float("nan")))
            )
        if move is not None:
            self.move_series.append(float(move))
        step = len(self.series[self.cfg.keys[0]])
        decision: dict = {"step": step, "checked": False}
        trigger = False

        # 运动门 (绝对值语义): 近 move_window 步均值 < move_abs
        move_ok = True
        if self.cfg.move_abs is not None:
            mw = self.cfg.move_window
            if len(self.move_series) >= mw:
                move_mean = sum(self.move_series[-mw:]) / mw
                move_ok = move_mean < self.cfg.move_abs
                decision["move_mean"] = round(move_mean, 5)
            else:
                move_ok = False
            decision["move_ok"] = move_ok

        if self.cfg.enabled and step >= self.cfg.min_steps:
            w = self.cfg.window
            if step >= 2 * w:
                deltas, stable = {}, True
                for k in self.cfg.keys:
                    s = self.series[k]
                    prev_w = sum(s[-2 * w : -w]) / w
                    cur_w = sum(s[-w:]) / w
                    d_abs = cur_w - prev_w
                    d_rel = d_abs / (abs(prev_w) + 1e-8)
                    deltas[k] = {"abs": round(d_abs, 6), "rel": round(d_rel, 6)}
                    if self.cfg.abs_delta is not None \
                            and abs(d_abs) >= self.cfg.abs_delta:
                        stable = False
                    if self.cfg.rel_delta is not None \
                            and abs(d_rel) >= self.cfg.rel_delta:
                        stable = False
                decision.update({"checked": True, "deltas": deltas,
                                 "stable": stable})
                self._streak = self._streak + 1 if stable else 0
                decision["streak"] = self._streak
                if stable and self._streak >= self.cfg.patience and move_ok:
                    self.stop_reason = {"step": step, "deltas": deltas,
                                        "streak": self._streak,
                                        "move_mean": decision.get("move_mean"),
                                        "move_window": self.cfg.move_window}
                    decision["trigger"] = True
                    trigger = True
        self.decisions.append(decision)
        return trigger


class ThresholdObserver:
    """inline 中间态阈值判定 (与 extract_intermediate 同语义, 瞬时口径).

    loss 阈值方向固定 "le" (≤), 结晶度固定 "ge" (≥); value=None 的条件为
    占位不生效; n_decided 阈值按 binder 长度比例解释 (0-1]). 缺失键视为
    不满足 (inline 容错, 与 extract_intermediate 的报错语义不同).
    """

    def __init__(self, loss_thresholds: dict[str, float | None],
                 crystal_thresholds: dict[str, float | None],
                 min_step: int = 0):
        self.loss = dict(loss_thresholds or {})
        self.crystal = dict(crystal_thresholds or {})
        self.min_step = min_step
        self.first_met: dict[str, int | None] = {}  # 各条件首次满足步 (定标诊断)

    def check(self, record: dict, binder_len: int) -> tuple[bool, dict]:
        """对一步 monitor record 判定; 返回 (是否全部满足, 指标值)."""
        if record["step"] < self.min_step:
            return False, {}
        metrics: dict[str, float] = {}
        ok = True
        for name, val in self.loss.items():
            if val is None:
                continue
            lanes = record["losses"].get(name)
            if not lanes:
                return False, metrics
            v = sum(lanes) / len(lanes)
            metrics[name] = v
            if v <= val:
                self.first_met.setdefault(name, record["step"])
            else:
                ok = False
        for m, val in self.crystal.items():
            if val is None:
                continue
            lanes = record.get(m)
            if not lanes:
                return False, metrics
            v = sum(lanes) / len(lanes)
            if m == "n_decided":
                v = v / max(1, binder_len)  # 绝对计数 -> 长度比例
            metrics[m] = v
            if v >= val:
                self.first_met.setdefault(m, record["step"])
            else:
                ok = False
        return ok, metrics
