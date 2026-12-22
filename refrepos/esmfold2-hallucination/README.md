# esmfold2-hallucination — Stage 1 复现子文件夹（本地单卡配方）

复现参考项目 `/home/taoyr/projects/pipeline` 的 **Stage 1: ESMFold2 梯度设计
（hallucination binder design）**。引擎文件为参考项目 git HEAD `fd2cd23` 的
逐字节副本；本地运行配方取自参考项目已跑通的测试脚本（`test/e2e/run_e2e.py`、
`test/module_tests/diag_*.py`）。参考项目本体保持只读。

## 文件清单与来源

| 本文件夹文件 | 来源 | 说明 |
|---|---|---|
| `esmcp/binder_design.py` | `pipeline/esmcp/binder_design.py`（逐字节副本，md5 `91fdb7ae…`） | 设计引擎：150 步梯度循环、distogram 损失族、pgd/biohub 双优化器、热点机制、Hero Critic 精测、`ESMFold2Design` 加载器 |
| `ipsae.py` | `pipeline/ipsae.py`（逐字节副本，md5 `545a1f7a…`） | ipSAE 度量（d0res 主分数）；`binder_design.score_critic` 运行时 `from ipsae import ...`，须在目录根 |
| `data/rcsb_pdb_3RRQ.fasta` | `pipeline/test/data/`（逐字节副本） | 测试靶 3RRQ（PD-1, 单链） |
| `data/rcsb_pdb_4ZQK.fasta` | `pipeline/test/data/`（逐字节副本） | 测试靶 4ZQK（PD-L1 + PD-1, 双链；Chain B 记录在前，脚本按 `chain_order=["A","B"]` 显式排序） |
| `data/hotspot.txt` | `pipeline/test/data/`（逐字节副本） | 预设热点：3RRQ → `A:S29 A:P99`；4ZQK → `B:S30 A:E28` |
| `run_stage1.py` | **新建**（dplm-hallucination） | Stage 1 运行脚本（本地单卡配方，见下） |
| `README.md` | **新建** | 本文件 |

引擎上游原始出处：Biohub esm cookbook tutorial
（`github.com/Biohub/esm` → `cookbook/tutorials/binder_design.py`）。

## 本地单卡运行配方（run_stage1.py 已内置）

参考项目在单张 4090 上跑通 Stage 1 的三个必要条件（`run_stage1.py` 默认全部
应用，配方出处 run_e2e.py）：

1. **离线权重** `HF_HUB_OFFLINE=1` —— 全部权重已在本地 HF 缓存
   `~/.cache/huggingface/hub`（biohub/ESMFold2-Experimental*、ESMC-6B 等），
   不联网下载。`--online` 可跳过（一般不需要）。
2. **Hero critics 限 1 个**（`ESMFold2-Experimental-Cutoff2025`，类属性覆盖，
   run_e2e.py:50-52 同款）—— 省掉 3 个 fp32 hero 头（~4.2GB×3）。实测峰值
   **20.8 GiB allocated / 22.1 GiB reserved**（diag_pgd_optimizer.log），
   单张 4090 (24GB) 可容；`--hero-critics all` 用引擎默认 4 个（需 >24GB）。
3. **Patch A**（run_e2e.py:54-68 原样移植）—— transformers fork 的
   `Transition._addmm_residual` 位于 autocast 区块之外的采样后处理链，
   bf16 激活 × fp32 权重在此裸撞（eager 与 torch.compile 均崩）。运行时包
   一层 `autocast(bfloat16)` 修复，不修改任何引擎/fork 文件。`--no-patch-a`
   可关闭。

另：`CUDA_VISIBLE_DEVICES=<空闲卡>` 选卡启动（本机 4× RTX 4090）。

## 运行方法

```bash
conda activate esmbind

# 冒烟: 5 步快跑验证链路 (~1 分钟 + 模型加载 ~10s)
CUDA_VISIBLE_DEVICES=0 python run_stage1.py --steps 5 --tag smoke

# 标准设计: 3RRQ 单链靶, 无热点, pgd, 150 步 (步 ~3.6s, 全程 ~15 分钟)
CUDA_VISIBLE_DEVICES=0 python run_stage1.py --target-name 3RRQ_single

# 热点引导: 4ZQK 多链靶 + preset 热点 (auto 语义: 自动启用邻域 inter +
# fold-rescue + epitope loss)
CUDA_VISIBLE_DEVICES=0 python run_stage1.py --target-name 4ZQK_multi \
    --target-hotspot-ids B:S30 A:E28

# 对照: 旧 biohub logit-SGD 臂 (运行彩票 ±0.09, 单 seed 不下结论)
CUDA_VISIBLE_DEVICES=0 python run_stage1.py --target-name 3RRQ_single \
    --optimizer biohub --tag biohub

# 引擎预设靶 (pd-l1/cd45/ctla4/egfr/pdgfr, 无需 FASTA)
CUDA_VISIBLE_DEVICES=0 python run_stage1.py --target-name pd-l1
```

其它参数：`--epitope-weight` / `--steps`（运行时改写模块常量，引擎文件不动）、
`--inter-loss-mode` / `--fold-rescue-schedule`（auto = 热点任务自动启用邻域
分支与三阶段调度）、`--binder-sequence`（`#` = 可变位置）、`--seed`。

## 依赖与环境

- conda env **esmbind**（`pipeline/environment.yml`：torch 2.8.0 + Biohub
  fork transformers（`esmfold2_*` 模块）+ Biohub fork esm 3.3.0 + modal +
  biotite + abnumber + biopython）。
- **必须 CUDA**：引擎全程硬编码 `device="cuda"`。
- `modal` 为 `binder_design.py` 模块级 import，本地运行同样需要（仅导入，
  不连接远端）。
- 首次加载需 HF 缓存中已有 biohub 系列权重；缓存位置
  `~/.cache/huggingface/hub`（`HF_HOME` 未设）。如需补下载，参考
  `pipeline/environment.yml` 尾部（`HF_ENDPOINT=https://hf-mirror.com`）。
- `batch-size` 保持 1（4090 显存约束，e2e 已确认回退为 1）。

## 输出

`<output-dir>/<target>_<binder>_seed<seed>[_hs][_<tag>]/`：

| 文件 | 内容 |
|---|---|
| `run_config.json` | 全部运行参数 + 副本文件 md5 溯源 + 配方出处 |
| `sequences.fasta` | 最优设计序列（full complex 与 binder-only 两种记录，binder 恒为末段） |
| `design_summary.json` | 各 critic 条目标量指标：`iptm` / `ptm` / `pair_chains_iptm` / `ipsae` / `distogram_iptm_proxy` / `cdr_distogram_iptm_proxy` / `final_loss` / `fold_rescue_events` / pair·ipsae 明细 |
| `trajectory.pt` | 逐步损失轨迹（`torch.load`，CPU tensor；`bd.STEPS` 被覆盖时步数随之） |
| `final_state.pt` | 设计终态软序列（pgd: 单纯形概率 / biohub: logits），形状 `[B, L, 20]` |
| `pdbs/*.pdb` | Hero Critic 带 **REMARK 250** 质量标注的 PDB（B-factor = pLDDT×100） |

指标语义要点（详见参考项目 README）：
- 置信度门槽位是 `pair_chains_iptm`（t2b 方向，多链按残基加权合并）+ `ipsae`
  双门；全局 iPTM 对多链靶会因 target-target 置信度虚高（实证 0.888 vs pair
  0.255），两族数值不可混比。
- 单 hero 配置下无跨 critic 择优；引擎默认 4 hero 时每条序列取 iPTM 最高者。
- 参考项目实测锚点（3RRQ/4ZQK, seed 0, pgd/biohub）：`diag_pgd_optimizer.log`。

## 与参考项目的差异（有意为之）

1. 不含 `core.py` 六阶段编排——只复现 Stage 1。参考项目的热点几何核验门在
   Stage 2（`core.py._hotspot_contact_check`），本文件夹不含该门。
2. `run_stage1.py` 的三处本地配方（HF offline / hero 限 1 / Patch A）为
   **运行时配置**，均不改引擎文件——引擎副本保持逐字节状态（md5 见
   `run_config.json`）。
3. `--steps` / `--epitope-weight` 通过模块属性覆盖实现（e2e 同款思路），
   仅影响当次运行。
4. 如需魔改引擎，先整目录另存副本，勿在本文件夹内改 `binder_design.py` /
   `ipsae.py`，以免破坏"逐字节副本"的溯源状态。
