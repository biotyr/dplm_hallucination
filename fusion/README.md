# fusion — 方法融合工作区

我们自己的研究代码全部放在本目录（refrepos 只读）。当前组件：**默认模式
Stage-1 hallucination runner + loss 监控**（2026-12-08）。

## 组件

| 文件 | 说明 |
|---|---|
| `run_halluc.py` | hallucination 默认模式 runner。**inline 模式（默认）**：阈值介导的中间态捕获 + 早停，全程内存不落轨迹；**--legacy-full**：旧行为（跑满 + 轨迹落盘 + 引擎全量产物） |
| `halluc_monitor.py` | 共享监控/决策层：LossMonitor（persist 开关）+ ThresholdObserver（inline 提取阈值判定）+ EarlyStopConfig/Stopper + RunSignal（运行时钩子，引擎零改动） |
| `extract_intermediate.py` | **legacy**：离线轨迹回溯提取（主流程已内联进 run_halluc inline 模式；保留用于旧 monitor.pt 的再分析） |
| `fold_complex.py` | 复合物折叠（仿 Stage-1 Hero Critic 终评）：target\|binder 精确折叠 + REMARK 250 标注 PDB；产物统一在 `outputs/structures/` |
| `pdb_to_tokens.py` | PDB → 结构 token（复用 dplm-main 现有流程 `process_pdb_file`/`load_from_pdb`/`VQModel.tokenize`；dplm env 运行；多链 PDB 须 `--chain` 选链；`--roundtrip` 自检重建 RMSD） |
| `dplm2bit_cond.py` | 以 hallucination 中间态为条件运行 DPLM-2 Bit（dplm env 运行）：**缺省 = guided + consensus 结构掩码 + β0.0008**（2026-12-12 暂定，3v3v3 定标）；平行选择 `--mode free`（无引导自主解码）/ `--struct-mode fixed`（结构全固定，旧规则 3）——注入语义全模式一致 |
| `oracle_server.py` | GILC oracle 常驻服务（**esmbind env**）：信号模型 fold+loss+grad（**无 plm**，自然性由 DPLM 先验承担）；stdlib TCP 长度前缀帧 + numpy 字节（规避 torch 2.2/2.8 差异）；SET_TARGET/GRAD/PING/SHUTDOWN；分块反传控显存；空闲超时自退 |
| `oracle_manager.py` | oracle 生命周期管理（纯 stdlib，双 env 可 import）：**guided 解码进程是唯一 owner**（自启 + finally SHUTDOWN + SIGTERM/KILL 兜底）；`oracle_service` context manager；`--oracle-endpoint` 复用外部实例；自动弹出来自客户端的 HF_HOME 劫持 |
| `cond_halluc.py` | DPLM-2 Bit 条件化 hallucination 接续（esmbind env）：候选概率矩阵注入初始单纯形 + 引擎原版逐步优化 + 双判据早停 + 失败闸门 + 触发后补测择优 + hero 终评 |
| `main.py` | **全流程统一编排**：S1 halluc(inline 捕获) → S2 fold → S3 tokens → S4 dplm(`--dplm-mode free/guided`) → S5 condhall；subprocess 调用 + 双 env 自动路由 + 统一 run 目录 + 断点续跑（产物存在自动跳过；`--force` 重跑；`--stop-after N` 截断；`--skip fold,4` 跳阶段）；`pipeline_state.json` + 各阶段日志落盘 |

## 默认模式

- `optimizer=pgd`、`inter_loss_mode=hotspot_neighborhood`、`fold_rescue=True`；
- 数据预设靶（`3RRQ_single` / `4ZQK_multi`）自动装载 `data/hotspot.txt` 热点
  （3RRQ → `A:S29 A:P99`；4ZQK → `B:S30 A:E28`），引擎的 `auto` 解析
  （热点任务 → 邻域 inter + fold-rescue）恰好落在默认模式；
- `--no-hotspots` 退出热点任务（偏离默认，脚本打印警告）；
- 引擎与本地配方复用 `refrepos/esmfold2-hallucination` 只读副本
  （HF offline + hero 限 1 + Patch A，同 `run_stage1.py`；本脚本置
  `sys.dont_write_bytecode`，import 不向 refrepos 写 `__pycache__`）。

## 监控设计（后续"阈值提取中间态"的数据基座）

**接入机制**：`binder_design.design_binder` 的 `run_step` 每步依次调用 4 个
模块级函数（裸名走模块全局查找）：

```
compute_structure_losses → update_fold_rescue_schedule(带引擎步号)
→ compute_esmc_pseudoperplexity_nll → pgd_update
```

`halluc_monitor.install_hooks(bd, monitor)` 在模块对象上把它们替换为
"调用原函数 + 喂监控"的包装（与 `run_stage1.py` 运行时覆盖 `bd.STEPS` 同一
机制）——**引擎文件逐字节不动**，行为与裸引擎完全一致。

**每步记录**（`monitor_log.jsonl` 一行，实时 flush，可 `tail -f`；最终汇总
进 `monitor.pt`）：

| 字段 | 语义 |
|---|---|
| `step` | 引擎 `global_step`（fold_rescue 运行时来自钩子入参，权威） |
| `losses.*` | intra / inter / glob / epitope / plm / total，每 batch lane 数值 |
| `phase` / `phase_after` | 该步生效的 fold-rescue 阶段（相变自下一步生效）/ 本步触发的相变 |
| `intra_last5_mean` / `intra_last10_mean` | intra 批均值滚动窗口，与引擎 fold_rescue 检查口径（`state["intra"][-5:]` / `[-10:]`）一致——后续阈值设计直接沿用 |
| `disp` | ‖x_new − x‖_F 本步单纯形状态实际位移 |
| `vel` | ‖x − x_prev‖_F 动量输入（折叠外推点距 = 0.25·vel） |
| `top1_mean` / `n_decided` | 结晶度：每位置最大概率均值 / top1≥0.95 位置数 |
| `states`（仅 monitor.pt） | x_new `[T,B,L,20]` float32——单纯形概率全程留存 |

**设计边界**：监控只记录、不干预；阈值提取与中间态回注是后续独立组件，
将在 monitor 数据之上另行实现。

## 中间态提取：inline（run_halluc 默认）+ legacy 离线

**inline（主流程，2026-12-09 重构）**：中间态阈值判定与 hallucination 监控结合，
介导**捕获**与**早停**两个行为——每步结束后 `ThresholdObserver` 检查提取阈值
（暂定 loss 组瞬时合取，结晶度比例接口；`--ex-*` 配置），首次全部满足 →
捕获该步单纯形状态（内存 clone）并立即停止（`--no-stop-on-capture` 可继续）；
提取始终未达时 `EarlyStopper`（暂定配置）兜底停止并捕获末态告警
（`--ex-require` 可硬失败）。**不落轨迹**（`--save-monitor` 才落盘），产物
`captured_state.pt`（单状态）+ `run_config.json`；`--fold-captured` 对捕获态
argmax 序列做 Hero 终评。程序化入口 `run_inline(...) -> dict`（state/step/
sequence/metrics 全内存）。

**定标警示（实测）**：绝对 loss 阈值跨 run 不可迁移——GPU 非确定性使同种子
轨迹差异显著。实测新鲜轨迹上暂定阈值各 key 的满足率：intra 13/150、inter
58/150、epitope 45/150、glob 68/150、**plm 1/150（脆弱腿：压线 2.75，另一条
轨迹上 0/150 从未满足）**。阈值定标须多轨迹统计，或改用相对/自适应口径。
**plm 已于 2026-12-09 暂取消判定**（早停 keys 与提取阈值双双移除，接口保留）。

## 全流程统一编排（main.py）

```bash
CUDA_VISIBLE_DEVICES=<空闲卡> python main.py --tag e1          # 全流程
python main.py --stop-after 3 --tag e1                          # 截断 (调试)
python main.py --tag e1                                          # 断点续跑
python main.py --force --tag e1                                  # 全部重跑
```

阶段流：`S1 run_halluc inline`（阈值捕获中间态，捕获即停）→ `S2 fold_complex
--state-pt`（折叠）→ `S3 pdb_to_tokens --chain last`（结构 token，dplm env）
→ `S4 dplm2bit_cond --simplex-pt`（候选概率矩阵，dplm env）→ `S5 cond_halluc`
（最终设计 + 终评）。每阶段独立日志（`<run>/logs/`），状态汇总
`pipeline_state.json`。实测（3RRQ, tag e1）：S1 134s（捕获@42）→ S2 30s →
S3 12s → S4 14s → S5 141s（早停@39）→ 终评 iPTM 0.770/pair 0.487/ipSAE
0.642，全程 ~5.5 min。

## legacy 离线提取（extract_intermediate.py）

在监控轨迹上按 **loss 族 + 结晶度族** 阈值找**最早同时满足全部条件**的优化步，
返回该步单纯形概率 `x [B, L, 20]`——纯函数调用、内存返回、零落盘（全轨迹
概率已由 monitor.pt 持久化，提取只做回溯）。

```python
from extract_intermediate import extract_intermediate_state, summarize_series

res = extract_intermediate_state(
    monitor,                    # 或 monitor.pt 路径（离线分析）
    # loss_thresholds=None 即用暂定默认（2026-12-08）：
    #   intra 1.5 / inter 2.0 / epitope 0.5 / glob 0.3 / plm 2.75 / total 不设
    crystal_thresholds={"n_decided": 0.5},   # 比例：已定位置 ≥ binder长度/2
    min_step=10,
)
if res.found:
    x = res.state        # 该步 x_new 的 clone → DPLM 部分条件（内存中）
    step, phase = res.step, res.phase
```

语义要点：
- **合取**：全部已设值条件同步满足；`value=None` 为占位（接口先立、数值待定标）；
- **默认阈值**：`loss_thresholds=None` 启用 `DEFAULT_LOSS_THRESHOLDS` 暂定组；
  传 dict 整体替换；
- **direction**：loss 族默认 `le`（≤），结晶度族默认 `ge`（≥），可显式覆盖；
- **n_decided 阈值 = binder 长度比例**（0-1]，如 0.5 = ≥L/2，随 binder 实际
  长度自适应；监控侧"已定"判定阈值为 top1 ≥ **0.5**（2026-12-09 由 0.95→0.8→0.5，
  20 选 1 下单选项独占 0.5 已明确模型偏好；均匀基线 0.05），记录仍是绝对计数、
  提取时归一；
- **window**：`None` 瞬时值 / `k` 末 k 步滚动均值（含当前步，fold_rescue 口径；
  `require_full_window=True` 默认防 step0 单点误触发）；
- **提取对象**：该步更新后的 `x_new`（与结晶度指标同源）；被折叠的动量外推点
  可由 `states[t-1], states[t-2]` 重建，如需"折叠视角"再扩展。

定标辅助（阈值数值后续测试获得）：
- `summarize_series(monitor.pt路径)` / `python extract_intermediate.py <monitor.pt>`：
  打印全部可阈值指标的 min/max/first/last @step 鸟瞰；
- 未命中时 `res.condition_report` 给出每个条件的首次满足步与全程最优值，
  `res.nearest` 给出满足条件数最多的步——阈值往哪调一眼可见。

## 中间态条件化的 DPLM-2 Bit 生成（dplm2bit_cond.py）

注入规则（2026-12-09 用户定义）：
1. **共识硬固定**：单纯形概率 top1 ≥ 阈值（默认 0.5，同监控结晶口径）的位置经
   `partial_masks` 固定为其 argmax 氨基酸；其余位置填 `<mask_aa>`（id 32）；
2. **首步分布替换**：DPLM-2 Bit 第一次解码输出时，掩码位置的 aa 概率分布被
   p_halluc **整体替换**（重归一化 + 温度预补偿，抽样即 p_halluc 本身）——
   仅此一次，后续解码完全不干涉（多样性来源）；
3. **结构侧**：缺省 `--struct-mode consensus`（跨模态统一掩码：仅共识位
   固定结构 token，开放位 `<mask_struct>` 联合生成，序列/结构掩码逐残基
   统一）；`fixed` = 全固定（旧规则 3）；`free` = 全开放。

**注入的持续语义（诚实注记）**：首步样本仍过引擎标准的置信度重掩码调度
（第 t 步分数最低的 N·(1−t/T) 位退回 [MASK]）——实际效果 = 高置信位置早锚定
+ 低置信位置交还模型，共识骨架来自中间态、多样性来自模型自主补全。

```bash
# dplm env; 步 61 中间态 + 其折叠结构 token, 批量 4 条多样化起点
# (缺省解码 10 步, 2026-12-17; 历史冒烟为 50 步)
.../envs/dplm/bin/python dplm2bit_cond.py \
    --monitor-pt outputs/3RRQ_single_minibinder_seed0_hs/monitor.pt --step 61 \
    --struct-tokens-json outputs/structures/3RRQ_single__step0061.B.tokens.json \
    --num-seqs 4 --max-iter 10 --seed 42 --out outputs/3RRQ_cond_step61.json
```

实测（3RRQ step61 历史冒烟, 30 共识 / 128 注入 / 50 步 / 4 条）：共识位 30/30 全 lane
与输入一致（探针全程零翻写）；开放位 52/128 在 4 条间出现不同字母；两两同一性
均值 0.80；同 seed 确定性复现 ✓。程序化入口
`generate_from_intermediate(model, p_halluc, struct_token_ids, ...) -> dict`
（内存返回，含 sequences / consensus_mask / 注入元信息）。

**概率矩阵捕获（2026-12-09 追加，反向注入软起点用）**：注入器同时记录**每步**
采样前的 aa 概率矩阵（非法 id 屏蔽 + top-p 截断后、退火温度**之前**，T=1
softmax 口径；首步捕获的即注入分布，其后为模型自主分布），FT 列序返回：
`step_probs [T,B,L,20]` / `final_prob [B,L,20]`。CLI `--save-probs <.pt>` 落盘。
语义注记：末步 `final_prob` 的 argmax 与输出序列偶有 ~5% 位不同——序列按退火
末温 T=0.1 采样，近并列 top-2 会偶发翻转，属设计内；软起点信息量实测：末步
开放位 top1 均值 0.72（仅 31/128 位 >0.9），熵 0.61→0.31 单调锐化但仍保有
不确定性。映射矩阵方向有二且互逆（注入 FT→DPLM 用 `idx`，捕获 DPLM→FT 用
`perm`），曾反向误用已修复并单测钉死。

## 两种设计模式（2026-12-17，用户定夺，并列不互替）

| 模式 | 配方 | 实测（s61 案例，10 设计） | 定位 |
|---|---|---|---|
| **多样性设计模式（缺省）** | `--mode guided --struct-mode consensus --guidance-beta 0.0008 --max-iter 10` | ipSAE 0.752±0.065 / iPTM 0.836±0.031；**2-3 结构家族**、序列同一性 0.16-0.18；解码 ~6-7 min/run，每设计 ~10 min | 多样性乘法所在——同一中间态产出多个独立设计 |
| **加速设计模式** | `--mode free --struct-mode fixed --max-iter 20` | **ipSAE 0.821±0.053 / iPTM 0.883±0.031**；单结构家族（TM 0.79、序列同一性 0.54）；解码 wall **13-14s/run**，每设计 ~3.6 min（~2.7×） | 质量/速度优先，单设计族场景；oracle 倾斜的方向错配污染被移除（质量反升） |

选择依据 = 目标函数：要多样性用缺省；要质量+速度用加速模式（实测依据
test/free_fixed_stepscan/FF_STEPSCAN.md；模式×步数 2×2 补全进行中）。

### guided 模式：GILC 引导式解码（2026-12-12，方向统一机制）

动机：方向分析（`test/direction_analysis/`）实测 DPLM 解码方向与
hallucination 优化方向**近正交**（跨模型余弦 ~0.11-0.15 vs 侧内 0.67-0.81）。
GILC-DB（Dou et al., ICML 2026）在每个解码步从模型信念 GS+ST 采样 n 条硬
序列，由可微 oracle（= hallucination 的信号机器：信号模型 fold + 结构 loss
的梯度，**无 plm**——自然性由 DPLM 先验承担）打分取梯度，经 softmax
Jacobian 截断得 logit 修正 g，以 `eta' = eta + g/beta` 把采样分布指数倾斜向
高奖励方向；B.2 证明严格等价于 reward-tilted 最优后验，零训练。

- **注入语义两模式一致**：共识硬固定 + 首步分布替换完全相同，guided 自
  **第 2 步**起才倾斜；`step_probs` 捕获的是倾斜后的实际采样分布；
- **跨环境架构（方案 A）**：oracle 信号模型（esmbind）与 DPLM（dplm）因
  `esm` 同名包冲突无法同环境 → oracle 常驻服务进程，解码进程每步 TCP
  送 GS+ST 设计 one-hot、取回梯度；guided 解码进程是 oracle 的唯一 owner
  （自启 + finally SHUTDOWN + 空闲超时/kill 双兜底），独立运行与 main.py
  走同一套生命周期代码；
- **oracle 细节**：直载 fold 模型**不带 ESMC-6B**（`_load_hf_model` 会强制
  载入 ~12GB ESMC，fold/loss 不需要）；Patch A 必打（bf16 dtype 崩）；逐条
  反传（chunk=1，2026-12-17 由 2 改 1：带梯度前向的峰值激活随折叠 token 数
  线性增长，为适配更大蛋白）控显存——与同卡 DPLM 进程共享 24GB；
- 冒烟实测（5 步 / n=5 / beta=1）：链路全通，**|g| 均值 ~3e-4**——beta=1
  下倾斜量实际可忽略——引导尺度已定标（3v3v3 多实现：consensus 条件
  β0.0008 真峰，已设为缺省；见 test/cons_scan/CONS_SCAN.md）。
  每步解码耗时 0.24s → ~22s（oracle 往返 + 5 次分块 fold 反传），缺省
  10 步 guided 解码 ≈ 2.5 min/条（历史 50 步 ≈ 18 min/条）。

```bash
# dplm env; guided 解码 (oracle 自启自关)
.../envs/dplm/bin/python dplm2bit_cond.py --mode guided \
    --simplex-pt <captured_state.pt> \
    --struct-tokens-json <binder.tokens.json> \
    --target-sequence "<target seq>" [--target-hotspot-ids A:S29 A:P99] \
    --n-samples 5 --guidance-beta 0.0008 --num-seqs 2 --max-iter 10
# 复用外部 oracle (调试): --oracle-endpoint 127.0.0.1:<port>
```

## 条件化 hallucination 接续（cond_halluc.py）

在 DPLM 候选概率矩阵的新起点上跑引擎原版 hallucination（默认模式全套：
pgd + hotspot_neighborhood + fold_rescue + 监控），逐步迭代与 design_binder
完全一致，仅三处 fusion 钩子（refrepos 零改动）：

1. **初始单纯形注入**：wrap `bd.initialize_pgd_probabilities` —— 候选矩阵经
   `bd.project_simplex` 投影到引擎掩码单纯形（Cys 质量自动重分布、固定位
   自动 one-hot），动量链从注入态出发；
2. **LossMonitor**（同 run_halluc）；
3. **早停 + 失败闸门**：wrap `bd.pgd_update`，每步完整结束后先过失败
   候选闸门（绝对水平 AND 判定，双检查点 step 10/80），再判双判据早停
   （loss 窗口稳定 AND 运动衰减，2026-12-11 起 min_steps=0 暂取消）；
   任一触发即抛 `RunSignal` 中断引擎循环，终态经触发后补测择优（信号模型
   iPTM）挑出最优设计。`--es-disable` 禁用早停（闸门独立生效），decisions
   全程留痕 `early_stop.json`。

设计动机：新起点已有基础，跑满 150 步会对优化信号过拟合——趋稳即停。

```bash
# DPLM 候选 (dplm2bit_cond --save-probs 产物) -> 条件化 hallucination
CUDA_VISIBLE_DEVICES=<空闲卡> python cond_halluc.py \
    --init-probs-pt outputs/3RRQ_cond_step61.probs.pt --init-lane 0 \
    --target-name 3RRQ_single --max-steps 60 --tag dplm_s61
```

实测：8 步冒烟确认注入生效（终态序列 ≈ DPLM 候选 + 少量优化位移）；
60 步全程终评 **iPTM 0.820 / pair 0.546 / ipSAE 0.715**（对照原始 150 步
0.869/0.611/0.804）——条件化起点的效率信号（初步）。终评复用已加载的
Hero Critic 走 fold_complex（与 score_critic hero 分支同款）。注意：
`--is-antibody` 缺省 false（auto 依赖本机未装的 ANARCI/hmmscan）。

## 运行

```bash
conda activate esmbind

# 冒烟（~1 分钟 + 模型加载）
CUDA_VISIBLE_DEVICES=<空闲卡> python run_halluc.py --steps 5 --tag smoke

# 默认模式完整设计（3RRQ 热点引导, 150 步）
CUDA_VISIBLE_DEVICES=<空闲卡> python run_halluc.py

# 多链靶（4ZQK, preset 热点 B:S30 A:E28 自动装载）
CUDA_VISIBLE_DEVICES=<空闲卡> python run_halluc.py --target-name 4ZQK_multi
```

其它参数：`--steps` / `--epitope-weight`（运行时改写模块常量）、
`--binder-sequence`（`#` = 可变位置）、`--seed`、`--batch-size`、
`--hero-critics`、`--no-monitor`。

## 产物

`outputs/<target>_<binder>_seed<seed>_hs[_<tag>]/`：

| 文件 | 内容 |
|---|---|
| `run_config.json` | 参数 + 默认模式解析结果 + 引擎 md5 溯源（source_repo/commit） |
| `monitor_log.jsonl` | 每步监控流（进程中断也有已写部分） |
| `monitor.pt` | 终态汇总张量：losses `{name:[T,B]}`、phase `[T]`、events、**states `[T,B,L,20]`** 等 |
| `sequences.fasta` / `design_summary.json` / `trajectory.pt` / `final_state.pt` / `pdbs/*.pdb` | 同 run_stage1（引擎轨迹、终态单纯形概率、REMARK 250 PDB） |

`monitor.pt` 仅在正常结束时落盘；中途崩溃靠 `monitor_log.jsonl` 保留已有记录。
