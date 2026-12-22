# Binder 设计基准任务说明书

> 生成日期: 2026-10-30 · 来源: `results/manifest.json`(内部 benchmark 任务定义)+ `data/` 结构与序列文件
>
> 本文档面向**任意 binder 设计模型/方法**:给出每个设计任务的靶点、热点、(若指定)binder 长度与相关文件地址。请在同一任务设定下产出设计,以便与内部基准及各方法横向对比。

## 任务定义

- **目标**:针对给定靶点蛋白的指定热点区域,设计一条能与之结合的**单链 binder(miniprotein)氨基酸序列**,形成 binder–靶点复合物。
- **输入**:① 靶点 FASTA(设计对象序列);② 靶点 PDB 结构(供结构感知类方法使用);③ 热点残基列表;④ 可选的 binder 长度约束。
- **输出**:binder 氨基酸序列。**每个任务要求做 100 次设计尝试**,收集全部成功产出的设计序列(以统计通过率并横向对比;内部基准当年受算力限制每任务仅跑 3 seed,不作为产出数量参照)。(2026-11-07 修正:口径为**尝试次数**而非产出条数——各方法自带的质量淘汰语义不一,尝试数才是公平预算单位。)
- **热点编号口径**:`链:字母+序号` 中序号 = **该链 FASTA 序列的 1-indexed 位置**(内部设计管线输入口径)。同时给出 **PDB auth 编号**(与本地 PDB 文件 ATOM 记录一致,PyMOL `resi` 可直接选中)。两列编号已逐残基核对字母一致(见文末换算说明)。
- **复合物对象**:只与任务标注的靶点链结合;PDB 中如有天然伙伴链(受体/配体/同源 protomer)仅为背景,**不在设计任务内**(见各任务说明)。

## 评估口径参考(内部基准,非设计约束)

内部基准对每个设计用统一复合物结构预测流程打分(阈值摘自 `results/report.md`):

- 质量门:pair ≥ 0.30(2026-10-19 统一;早期批次 0.50/0.40)、ipSAE ≥ 0.5、pLDDT ≥ 0.70、proxy ≥ 0.50、clash = 0
- 热点几何门:**每个热点**与 binder 最小 Cβ 距离 ≤ 10 Å,且 12 Å 内 ≥ 3 个 binder 残基
- 序列健康度参考:序列熵 ~3 nats、避免长同聚与高 top2 占比

## 任务总览

| # | 任务名 | 靶点 PDB | 任务链 | 热点数 | binder 长度 | FASTA 长 (aa) |
|---|--------|----------|--------|--------|-------------|----------------|
| 1 | TREM2 | 5ELI | A(PDB A) | 3 | **指定 70 aa** | 126 |
| 2 | VEGF-A | 1VPF | A(PDB A),B(PDB B) | 6 | **指定 85 aa** | 102/102 |
| 3 | IL-7Ra | 3DI3 | A(PDB B) | 3 | **指定 85 aa** | 223 |
| 4 | PD-L1 | 4ZQK | A(PDB A) | 3 | **指定 80 aa** | 115 |
| 5 | RBX1 | 1LDJ | A(PDB B) | 3 | **指定 80 aa** | 90 |
| 6 | BHRF1 | 2WH6 | A(PDB A) | 3 | **指定 75 aa** | 173 |
| 7 | TrkA | 1WWW | A(PDB X) | 3 | **指定 85 aa** | 101 |
| 8 | GDF-8 | 5NTU | A(PDB A) | 3 | **指定 80 aa** | 335 |
| 9 | BBF-14 | 9HAG | A(PDB A) | 3 | **指定 70 aa** | 122 |
| 10 | 15-PGDH | 2GDZ | A(PDB A) | 3 | **指定 70 aa** | 267 |
| 11 | SC2RBD | 6M0J | A(PDB E) | 3 | 不指定 | 229 |
| 12 | IL-17A | 4HSA | A(PDB A) | 3 | 不指定 | 122 |
| 13 | Der-f21 | 5YNY | A(PDB A) | 3 | 不指定 | 128 |
| 14 | Der-f7 | 3UV1 | A(PDB A) | 3 | 不指定 | 196 |
| 15 | IFNAR2 | 2LAG | A(PDB B) | 3 | 不指定 | 212 |

## 逐任务设定

### 1. TREM2 — PDB `5ELI`

**靶点**:髓系细胞触发受体 2(TREM2)胞外 Ig 样域。晶体为同源二聚体,本任务取**单链口径**(内部实测成功 binder 跨链率 0%)。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/5ELI.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/5ELI.pdb`

**靶点链**:任务链 A = PDB 链 A(FASTA 长 126 aa,结构观测 auth 20–131 共 112 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 A) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 53 | L53 | 69 | L69 |
| 58 | F58 | 74 | F74 |
| 55 | L55 | 71 | L71 |

**binder 长度**:**指定 70 aa**(单链残基数)。

**内部任务记录**:同源二聚体, 单链口径 (跨链率 0%)

### 2. VEGF-A — PDB `1VPF`

**靶点**:血管内皮生长因子 A(VEGF-A)。PDB 含 A/B 两条同源 protomer,**双链全保留**;热点在 A/B 链镜像给出(共 6 个)。内部实测 91% 成功 binder 实质跨链桥接两条 protomer,属多链拓扑难点靶。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/1VPF.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/1VPF.pdb`

**靶点链**:任务链 A = PDB 链 A(FASTA 长 102 aa,结构观测 auth 14–107 共 94 残基);任务链 B = PDB 链 B(FASTA 长 102 aa,结构观测 auth 14–107 共 94 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 A) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 11 | M11 | 18 | M18 |
| 14 | Y14 | 21 | Y21 |
| 10 | F10 | 17 | F17 |

任务链 B(PDB 链 B) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 11 | M11 | 18 | M18 |
| 14 | Y14 | 21 | Y21 |
| 10 | F10 | 17 | F17 |

**binder 长度**:**指定 85 aa**(单链残基数)。

**备注**:内部评估要求设计同时接触 A、B 两条 protomer 的热点才算过热点门。

**内部任务记录**:二聚体全保留 (91% 成功 binder 实质跨链), 热点镜像 A/B

### 3. IL-7Ra — PDB `3DI3`

**靶点**:白细胞介素-7 受体 α(IL-7Rα)。PDB 3DI3 链 B 为 IL-7Rα(任务对象);链 A 为 IL-7,**剔除**。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/3DI3.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/3DI3.pdb`

**靶点链**:任务链 A = PDB 链 B(FASTA 长 223 aa,结构观测 auth 17–209 共 193 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 B) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 86 | I86 | 82 | I82 |
| 196 | Y196 | 192 | Y192 |
| 84 | L84 | 80 | L80 |

**binder 长度**:**指定 85 aa**(单链残基数)。

**内部任务记录**:单链 B (IL-7Rα); 链 A=IL-7 剔除

### 4. PD-L1 — PDB `4ZQK`

**靶点**:程序性死亡配体 1(PD-L1)。PDB 4ZQK 链 A 为 PD-L1(任务对象);链 B 为 PD-1,**剔除**。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/4ZQK.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/4ZQK (1).pdb`

**靶点链**:任务链 A = PDB 链 A(FASTA 长 115 aa,结构观测 auth 18–132 共 115 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 A) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 104 | A104 | 121 | A121 |
| 106 | Y106 | 123 | Y123 |
| 100 | S100 | 117 | S117 |

**binder 长度**:**指定 80 aa**(单链残基数)。

**内部任务记录**:单链 A (PD-L1); 链 B=PD-1 剔除; md: D122/R125 被成功 binder 回避 (不在核心)

### 5. RBX1 — PDB `1LDJ`

**靶点**:RING-box 蛋白 1(RBX1)。PDB 1LDJ 链 B 为 RBX1(任务对象);链 A 为 CUL1(760 aa),**剔除**。小靶(90 aa)+ RING 微界面,内部基准双臂均未过门,属高难靶。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/1LDJ.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/1LDJ.pdb`

**靶点链**:任务链 A = PDB 链 B(FASTA 长 90 aa,结构观测 auth 19–106 共 88 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 B) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 26 | I26 | 44 | I44 |
| 69 | W69 | 87 | W87 |
| 36 | I36 | 54 | I54 |

**binder 长度**:**指定 80 aa**(单链残基数)。

**内部任务记录**:单链 B (RBX1); 链 A=CUL1(760aa) 剔除

### 6. BHRF1 — PDB `2WH6`

**靶点**:EBV BHRF1(Bcl-2 同源蛋白)。PDB 2WH6 链 A 为 BHRF1(任务对象);链 B 为 Bim BH3 肽段,**剔除**。设计对象为 Bim 结合沟槽;内部基准双臂 3/3 全过,属易靶。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/2WH6.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/2WH6.pdb`

**靶点链**:任务链 A = PDB 链 A(FASTA 长 173 aa,结构观测 auth 2–158 共 157 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 A) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 84 | R84 | 71 | R71 |
| 81 | T81 | 68 | T68 |
| 99 | V99 | 86 | V86 |

**binder 长度**:**指定 75 aa**(单链残基数)。

**内部任务记录**:单链 A (BHRF1); 链 B=Bim 肽段剔除

### 7. TrkA — PDB `1WWW`

**靶点**:原肌球蛋白受体激酶 A(TrkA)D5 域。PDB 1WWW 链 X 为 TrkA-D5(任务对象);链 V/W 为 NGF、链 Y 为同源 protomer,**剔除**。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/1WWW.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/1WWW.pdb`

**靶点链**:任务链 A = PDB 链 X(FASTA 长 101 aa,结构观测 auth 282–382 共 101 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 X) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 15 | M15 | 296 | M296 |
| 10 | H10 | 291 | H291 |
| 13 | V13 | 294 | V294 |

**binder 长度**:**指定 85 aa**(单链残基数)。

**内部任务记录**:单链 X (TrkA-D5); V/W=NGF, Y=同源 protomer 剔除

### 8. GDF-8 — PDB `5NTU`

**靶点**:肌肉生长抑制素(myostatin,GDF-8)单链构建(pro-domain 46–266 + 生长因子域 267–375)。内部实测 36% 成功 binder 跨链,单链口径为压缩设定。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/5NTU.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/5NTU.pdb`

**靶点链**:任务链 A = PDB 链 A(FASTA 长 335 aa,结构观测 auth 46–375 共 308 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 A) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 148 | G148 | 188 | G188 |
| 149 | I149 | 189 | I189 |
| 151 | S151 | 191 | S191 |

**binder 长度**:**指定 80 aa**(单链残基数)。

**内部任务记录**:单链 A (pro-domain 46-266 + GF 267-375 单链构建); 36% 跨链不复现

### 9. BBF-14 — PDB `9HAG`

**靶点**:BBF-14(个案级靶点,内部证据 n=3)。单链任务。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/9HAG.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/9HAG.pdb`

**靶点链**:任务链 A = PDB 链 A(FASTA 长 122 aa,结构观测 auth 1–112 共 112 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 A) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 6 | W6 | 6 | W6 |
| 9 | L9 | 9 | L9 |
| 10 | G10 | 10 | G10 |

**binder 长度**:**指定 70 aa**(单链残基数)。

**内部任务记录**:单链; n=3 个案级 (2/3 接触清单按 md 顺序)

### 10. 15-PGDH — PDB `2GDZ`

**靶点**:15-羟基前列腺素脱氢酶(15-PGDH)。单链任务;内部证据 n=1 单例(唯一成功 binder 主要接触 K215/I219/T247/E195,对应本任务热点区)。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/2GDZ.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/2GDZ.pdb`

**靶点链**:任务链 A = PDB 链 A(FASTA 长 267 aa,结构观测 auth 0–265 共 266 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 A) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 217 | K217 | 215 | K215 |
| 221 | I221 | 219 | I219 |
| 249 | T249 | 247 | T247 |

**binder 长度**:**指定 70 aa**(单链残基数)。

**内部任务记录**:单链; n=1 单例 (唯一 binder 最高原子接触 K215(70)/I219(51)/T247(49)/E195(44))

### 11. SC2RBD — PDB `6M0J`

**靶点**:SARS-CoV-2 刺突蛋白受体结合域(RBD,Wuhan 株)。PDB 6M0J 链 E,crop auth 333–526;热点=ACE2 结合面(RBM),三重证据(ACE2 界面 + UniProt RBM 注释 + 晶体堆积)。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/add/6M0J.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/add/6M0J.pdb`

**靶点链**:任务链 A = PDB 链 E(FASTA 长 229 aa,结构观测 auth 333–526 共 194 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 E) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 187 | Y187 | 505 | Y505 |
| 182 | T182 | 500 | T500 |
| 183 | N183 | 501 | N501 |

**binder 长度**:**不指定**(由设计方法自行决定)。

> 内部基准曾以两种长度设定运行过该任务:随机采样长度(189 aa)与固定 120 aa(`-L120` 变体),见 `results/report_ipsae_length.md`。该长度**不构成本任务约束**。

**备注**:PDB 链组成为 ACE2(链 A)+ RBD(链 E);任务对象为链 E,链 A 仅作背景。

**内部任务记录**:单链 E (SARS-CoV-2 RBD, Wuhan); RBM crop 333-526; T1=ACE2 界面 (三重证据: ACE2 界面+UniProt RBM+晶体堆积重合)

### 12. IL-17A — PDB `4HSA`

**靶点**:白细胞介素-17A(IL-17A)。PDB 4HSA 链 A(构建体 UniProt 34–155 + N68D/C129S,auth = SEQRES 序号 + 10);热点=**受体面**(IL-17RA 界面,Y85/H86 有突变双验证)。二聚体面语义不同,不入热点。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/add/4HSA.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/add/4HSA.pdb`

**靶点链**:任务链 A = PDB 链 A(FASTA 长 122 aa,结构观测 auth 17–131 共 104 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 A) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 85 | E85 | 95 | E95 |
| 84 | Q84 | 94 | Q94 |
| 106 | L106 | 116 | L116 |

**binder 长度**:**不指定**(由设计方法自行决定)。

> 内部基准曾以两种长度设定运行过该任务:随机采样长度(189 aa)与固定 120 aa(`-L120` 变体),见 `results/report_ipsae_length.md`。该长度**不构成本任务约束**。

**备注**:PDB 链组成为 IL-17A(链 A/B/D/E)+ IL-17RA(链 C/F);任务对象为链 A,其余链仅作背景。

**内部任务记录**:单链 A (IL-17A 构建 34-155+N68D/C129S, auth=SEQRES+10); T1=受体面 (IL-17RA 界面, Y85/H86 有 Mutagenesis 双验证); T2 二聚体面语义不同不入热点

### 13. Der-f21 — PDB `5YNY`

**靶点**:尘螨过敏原 Der f 21(Dermatophagoides farinae 组)。PDB 5YNY 链 A;热点=AU(不对称单元)二聚体面;另一暴露堆积面不入热点。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/add/5YNY.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/add/5YNY.pdb`

**靶点链**:任务链 A = PDB 链 A(FASTA 长 128 aa,结构观测 auth 3–117 共 115 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 A) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 24 | F24 | 15 | F15 |
| 22 | N22 | 13 | N13 |
| 14 | R14 | 5 | R5 |

**binder 长度**:**不指定**(由设计方法自行决定)。

> 内部基准曾以两种长度设定运行过该任务:随机采样长度(181 aa)与固定 120 aa(`-L120` 变体),见 `results/report_ipsae_length.md`。该长度**不构成本任务约束**。

**内部任务记录**:单链 A (Der f 21 过敏原); T1=AU 二聚体面; T2=堆积面(另一暴露面)不入热点

### 14. Der-f7 — PDB `3UV1`

**靶点**:尘螨过敏原 Der f 7。PDB 3UV1 链 A;热点=AU 二聚体面;堆积小面(E79/G80)不入热点。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/add/3UV1.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/add/3UV1.pdb`

**靶点链**:任务链 A = PDB 链 A(FASTA 长 196 aa,结构观测 auth 6–195 共 184 残基)。靶点完整序列以 FASTA 为准。(2026-11-07 补注:184 仅计 ATOM 记录;链 A 另含 6 个 MSE/硒代甲硫氨酸残基(HETATM,auth 编号不与 ATOM 冲突),真实聚合体长度 190。结构感知方法解析含 MSE 的完整聚合物时,链内位置/索引口径应以 190 残基列表为准;auth 编号不受影响。)

**热点**:

任务链 A(PDB 链 A) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 147 | N147 | 147 | N147 |
| 119 | Q119 | 119 | Q119 |
| 146 | A146 | 146 | A146 |

**binder 长度**:**不指定**(由设计方法自行决定)。

> 内部基准曾以两种长度设定运行过该任务:随机采样长度(190 aa)与固定 120 aa(`-L120` 变体),见 `results/report_ipsae_length.md`。该长度**不构成本任务约束**。

**内部任务记录**:单链 A (Der f 7 过敏原); T1=AU 二聚体面; T2=堆积小面 E79/G80 不入热点

### 15. IFNAR2 — PDB `2LAG`

**靶点**:I 型干扰素受体 2(IFNAR2)。PDB 2LAG **链 B,NMR 结构(MODEL 1),无晶体堆积**;热点=IFN-α2 结合面(crop 1–103)。注:Q136/S188/H187 亦为真实界面残基,但在内部 crop 之外,未列入热点。

**文件**:
- FASTA:`/home/taoyr/projects/benchmark/data/add/2LAG.fasta`
- PDB:`/home/taoyr/projects/benchmark/data/add/2LAG.pdb`

**靶点链**:任务链 A = PDB 链 B(FASTA 长 212 aa,结构观测 auth 1–212 共 212 残基)。靶点完整序列以 FASTA 为准。

**热点**:

任务链 A(PDB 链 B) — `链:字母+序号` 序号为 FASTA 1-indexed:

| FASTA # | 残基 | PDB auth | auth 残基 |
|---|---|---|---|
| 49 | P49 | 49 | P49 |
| 48 | K48 | 48 | K48 |
| 46 | M46 | 46 | M46 |

**binder 长度**:**不指定**(由设计方法自行决定)。

> 内部基准曾以两种长度设定运行过该任务:随机采样长度(196 aa)与固定 120 aa(`-L120` 变体),见 `results/report_ipsae_length.md`。该长度**不构成本任务约束**。

**备注**:PDB 链组成为 IFNAR2(链 B)+ IFN-α2(链 A);任务对象为链 B,链 A 仅作背景。

**内部任务记录**:单链 B (IFNAR2, NMR 结构 MODEL 1, 无晶体堆积); T1=IFN-α2 界面 (crop 1-103 之外还有 Q136/S188/H187 真实接触被 crop 丢弃)

## 附:编号换算说明与内部基准结果索引

- 热点 FASTA 编号 = SEQRES 全序列 1-indexed;PDB auth 编号 = 晶体/NMR 文件 ATOM 编号。两者偏移**每靶不同**(如 IL-17A auth = FASTA+10,TREM2 FASTA 前端多 16 残基,2VSK SEQRES 多 9 残基),**勿用统一偏移换算**,以各任务表两列为准。
- 内部基准结果(仅供参照,不影响任务定义):`results/report.md`(native vs current 双臂)、`results/report_optimizer.md`(优化器 A/B)、`results/report_ipsae_length.md`(binder 长度效应)、`results/manifest.json`(机器可读任务定义)。
- 热点证据链:`data/成功binder热点逐靶点汇总.md`(主批次)、`data/add/新靶点互作残基.md` 与 `data/add/add_target_hotspots.csv`(add 批次,auth 编号)。
