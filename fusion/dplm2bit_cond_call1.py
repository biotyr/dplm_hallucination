#!/usr/bin/env python3
"""call-1 引导变体 (实验脚本, 不修改 dplm2bit_cond.py 源码).

动机: 时间线分析 (test/direction_analysis/) 证实单纯形概率的最大跳变
发生在 DPLM **第一次模型应用** (t=1→2); 缺省 guided 模式首步 = 纯注入
(p_halluc 原样替换, 第 2 步起才 GILC 倾斜)。本变体把 oracle 梯度倾斜
**提前到首步注入分布本身** —— 第一次模型应用即处理倾斜后的采样
("首步模型应用即倾斜", 待办 #2)。

实现: monkey-patch FirstStepInjector.__call__ (重写方法体, 与源码逐行
一致, 唯一差异 = calls==1 分支注入后追加 self._guide(full) —— 注入
分布先过 GS+ST 采样→oracle 梯度→η'=η+g/β 倾斜再采样)。捕获语义不变
(step_probs 第 1 步捕获的即倾斜后注入分布); 引导生命周期 (oracle
自启自关, owner=解码进程) 不变。CLI 与 dplm2bit_cond.py 完全相同
(缺省 = cons + guided β0.0008 + n5 + 10 步)。

运行 (dplm env):
  python dplm2bit_cond_call1.py \
      --monitor-pt outputs/3RRQ_single_minibinder_seed0_hs/monitor.pt \
      --step 61 --struct-tokens-json <binder.tokens.json> \
      --struct-mode consensus --mode guided \
      --target-sequence "<target>" [--target-hotspot-ids A:S29 A:P99]
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import torch  # noqa: E402
import dplm2bit_cond as dc  # noqa: E402


def _call1(self, aatype_logits, struct_logits, temperature=1.0):
    """源码 FirstStepInjector.__call__ 的重写.

    唯一差异 = calls==1 分支在注入后追加 self._guide(full) (首步注入
    分布即倾斜); 其余 (替换逻辑/捕获/返回) 与源码逐行一致.
    """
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
        if self.guidance is not None:   # ---- call-1 变体唯一差异 ----
            full = self._guide(full)    # 注入分布即 GILC 倾斜
            self.guided_calls += 1
    elif self.guidance is not None:
        full = self._guide(aatype_logits)
        self.guided_calls += 1
    else:
        full = aatype_logits

    # 每步捕获 (call-1 = 第 1 步即倾斜后): 残基行, aa 词 ids 4..23
    probs = torch.softmax(full[:, 1:-1, 4:24].float(), dim=-1)
    if self.ft_from_dplm is not None:
        probs = probs[:, :, self.ft_from_dplm]  # DPLM 列序 -> FT 列序
    self.step_probs.append(probs.detach().cpu())

    return self._orig(full, struct_logits, temperature)


dc.FirstStepInjector.__call__ = _call1

if __name__ == "__main__":
    dc.main()
