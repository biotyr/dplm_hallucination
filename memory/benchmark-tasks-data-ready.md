---
name: benchmark-tasks-data-ready
description: benchmark binder 设计 15 任务数据已迁入 dplm-hallucination/data/，fusion 管线靶点输入就绪
metadata:
  type: project
---

2026-12-22：把 `/home/taoyr/projects/benchmark/`（只读基准仓库）的 binder 设计
任务迁入 `dplm-hallucination/data/`——15 任务 × (FASTA+PDB) + 说明书副本
`binder_design_tasks.md` + 机器可读 `tasks.json` + `README.md`。31 文件 md5
与源逐一核对一致；48 个热点条目程序化复核通过（字母/序号对照本包 FASTA）。

关键口径：热点 ID = `<任务链>:<残基字母><FASTA 1-indexed 序号>`（引擎
`get_epitope_mask` 格式；任务链 A/B = target_sequence 链序，多数任务靶链
≠ PDB 原链字母，逐任务映射在 tasks.json）；任务 1–10 指定 binder 长度
（`--binder-sequence "#"*L`），11–15 不指定；每任务 100 次尝试。

下一步：fusion 管线在 15 任务上产出设计（对接方式见 data/README.md），
与内部基准横向对比。相关：[[diffusion-restart-hallucination-idea]]
[[fusion-workspace-and-halluc-defaults]] [[no-modify-reference-projects]]
