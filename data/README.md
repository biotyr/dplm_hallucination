# data — binder 设计基准任务数据包

**用途**：15 个 binder 设计基准任务（靶点 FASTA + PDB + 热点 + binder 长度）的
本地数据副本与任务定义，供 dplm-hallucination/fusion 管线在这些任务上产出
设计并参与横向对比。任务语义与评估口径的权威说明书 = 本目录
`binder_design_tasks.md`；本 README 说明包内文件、编号口径与管线对接方式。

## 来源与复制记录

| 项 | 值 |
|---|---|
| 复制日期 | 2026-12-22 |
| 任务说明书源 | `/home/taoyr/projects/benchmark/binder_design_tasks.md`（生成 2026-10-30，含 2026-11-07 口径修正） |
| 数据文件源 | `/home/taoyr/projects/benchmark/data/`（主批次 10 靶）与 `.../data/add/`（add 批次 5 靶） |
| 完整性核对 | 31 个文件（30 数据文件 + 说明书）md5 与源逐一比对，全部一致 |
| 唯一改名 | PD-L1 的 PDB：源文件名 `4ZQK (1).pdb` → 本包 `4ZQK.pdb`（内容逐字节一致） |

源目录（`/home/taoyr/projects/benchmark/`）为只读基准仓库；本包是副本，
源更新时须重新复制并重做 md5 核对。

## 文件清单

| 文件 | 内容 |
|---|---|
| `binder_design_tasks.md` | 任务说明书副本（逐任务设定、热点双编号表、评估口径、来源注记） |
| `tasks.json` | 机器可读任务定义（15 任务：文件、链映射、热点、binder 长度、备注） |
| `<PDBID>.fasta` / `<PDBID>.pdb` | 各靶点输入（10 个主批次：5ELI 1VPF 3DI3 4ZQK 1LDJ 2WH6 1WWW 5NTU 9HAG 2GDZ；5 个 add 批次：6M0J 4HSA 5YNY 3UV1 2LAG） |

benchmark 源 `data/` 中另有 1ANF/1IVO/1TNF/2VSK/4ZT0 与 add/1N8Z/4ZXB/6QZK
等文件——**不在 15 任务内，未复制**。

## 关键口径（自造标签图例）

- **任务链**（`tasks.json` 的 `task_chain`）：设计任务的靶点链逻辑编号，
  第 1 条靶链 = A、第 2 条 = B；它同时是引擎热点 ID 的链字母（靶链在前、
  binder 在最后，见下"管线对接"）。注意任务链 ≠ PDB 原链字母——多数任务
  的靶点链在 PDB 中不叫 A（如 IL-7Ra 任务链 A = PDB 链 B），逐任务映射见
  `tasks.json` 的 `target_chains`（含 `pdb_chain` 与 FASTA record 名）。
- **热点 ID**：`<任务链>:<残基字母><FASTA 1-indexed 序号>`，如 `A:L53` =
  该靶链 FASTA 序列第 53 位残基 L。这是引擎
  `binder_design.get_epitope_mask` 的输入格式；引擎会断言残基字母与该位置
  FASTA 残基一致。说明书另给 **PDB auth 编号**列（与 PDB 文件 ATOM 记录、
  PyMOL `resi` 对应），两套编号偏移**逐靶不同、勿用统一换算**。
- **binder 长度**：任务 1–10 指定（70–85 aa）；任务 11–15 不指定
  （`tasks.json` 中 `null`），由设计方法自定。
- **尝试数**：每任务 **100 次设计尝试**（2026-11-07 口径：预算单位是
  尝试次数，各方法自带质量淘汰语义，产出条数不可比）。
- **评估口径参考**（内部基准，非设计约束）：质量门 pair ≥ 0.30 /
  ipSAE ≥ 0.5 / pLDDT ≥ 0.70 / proxy ≥ 0.50 / clash = 0；热点几何门
  （每热点 Cβ ≤ 10 Å 且 12 Å 内 ≥ 3 binder 残基）；序列健康度参考
  （熵 ~3 nats 等）。已并入 `tasks.json` 的 `evaluation_reference`。

## 热点核验记录（2026-12-22）

`tasks.json` 中全部 48 个热点条目（15 任务 × 3，VEGF-A 镜像 ×2 = 6）已
逐一对照本包 FASTA 对应链、对应 1-indexed 位置的残基字母核验，全部一致。
核验方法 = 人工逐条比对（说明书声明其两列编号已逐残基核对，本次为副本
落地后的复核）。

## 与 fusion 管线的对接

引擎/fusion 侧自定义靶点不走 data preset，需显式传序列与热点：

1. **target_sequence**：按 `tasks.json` 的 `target_chains` 顺序取各链 FASTA
   record 全序列，用 `|` 连接（单链任务即单条序列，无 `|`）。VEGF-A =
   同一 record 重复两次（`SEQ|SEQ`，对应 PDB 链 A+B）。
2. **hotspot IDs**：`tasks.json` 各任务 `hotspots[].hotspot_id` 原样作为
   `--target-hotspot-ids` 传入（顺序 = 说明书原顺序）。
3. **binder 长度**：指定长度任务经 `--binder-sequence` 传等长全 `#` 串
   （`#` = 可变位置，长度即 binder 长度），如 70 aa =
   `printf '#%.0s' {1..70}`；不指定长度的任务（11–15）沿用管线缺省
   binder 工厂逻辑。

热点任务在引擎侧自动落默认模式（`optimizer=pgd` +
`inter_loss_mode=hotspot_neighborhood` + `fold_rescue=True`）。

示例（TREM2，70 aa）：

```bash
CUDA_VISIBLE_DEVICES=<空闲卡> python fusion/run_halluc.py \
    --target-name TREM2_5ELI \
    --target-sequence "<5ELI_1 全序列>" \
    --target-hotspot-ids A:L53 A:F58 A:L55 \
    --binder-sequence "$(printf '#%.0s' {1..70})"
```

（`--target-name` 此处仅作 run 目录命名，非引擎 preset。）

## 已知边界注记（逐任务，详见说明书/tasks.json notes）

- **多链拓扑**：VEGF-A 双 protomer 全保留且热点镜像，内部评估要求同时接触
  A/B 热点；GDF-8 为单链压缩设定（内部 36% 跨链不复现）。
- **剔除链**：多数任务含天然伙伴链（IL-7、PD-1、CUL1、Bim、NGF、ACE2、
  IL-17RA、IFN-α2 等），**不在设计任务内**；复合物对象 = 任务链标注的
  靶点链（VEGF-A 为 A+B 两条）。
- **3UV1 MSE**：链 A 含 6 个硒代甲硫氨酸（HETATM）；结构感知方法以
  190 残基聚合物列表为链内位置口径，auth 编号不受影响。
- **2LAG NMR**：仅 MODEL 1；热点面定义基于内部 crop 1–103。
- **难度参照**（内部基准，仅参照）：BHRF1 易靶（双臂 3/3 过门）；RBX1
  高难（双臂均未过门）；BBF-14/15-PGDH 为 n=3/n=1 个案级证据。
