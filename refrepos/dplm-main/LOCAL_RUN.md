# LOCAL_RUN.md — 本地运行配方（dplm-main 补全记录）

> 本文件由 dplm-hallucination 项目于 2026-12-03 补全环境与权重时写入，
> 记录使本仓库成为可独立运行整体所需的全部要素。此后本仓库恢复只读。

## 本地环境

- conda env **`dplm`**（python 3.9，按 README/scripts/install.sh 规格）：
  - `torch==2.2.0+cu121`（torchvision 0.17.0 / torchaudio 2.2.0）
  - `pip install -r requirements.txt`（lightning 2.2.0、transformers 4.39.2、
    peft 0.11.1、deepspeed 0.14.4、torchtext 0.17.0 等；numpy 被自动解析到 1.26.4）
  - `pip install -e . --no-deps`（byprot 本体）
  - `pip install -e vendor/openfold --no-deps --no-build-isolation`
    （**必须** `--no-build-isolation`，构建期需要看到 torch；CUDA_HOME=/usr/local/cuda）
  - requirements.txt 之外实际还需要的两个包（README 未列，auto-import 链会踩到）：
    `pip install torch_scatter -f https://data.pyg.org/whl/torch-2.2.0+cu121.html`
    与 `pip install fairscale`（folding trunk 的 checkpoint wrapper）

## 权重（全部本地化，已下载完毕）

| 位置 | 内容 |
|---|---|
| `weights/hf_home/`（HF_HOME） | `airkingbd/dplm2_bit_650m` (2.5G)、`airkingbd/struct_tokenizer` (451M)、`airkingbd/dplm2_650m` 的 tokenizer/config 小文件（Bit 模型的 tokenizer 取自该仓库） |
| `weights/torch_home/`（TORCH_HOME） | fair-esm `esm2_t6_8M_UR50D.pt` (30M) + `-contact-regression.pt`（struct_tokenizer 折叠主干经 torch.hub 加载，来自 dl.fbaipublicfiles.com；离线缓存于此） |

不依赖 `~/.cache/huggingface` 与 `~/.cache/torch`（与机器上其它项目的权重完全隔离）。
运行时环境变量：`HF_HOME=$PWD/weights/hf_home  TORCH_HOME=$PWD/weights/torch_home  HF_HUB_OFFLINE=1`
（首次下载时用 `HF_ENDPOINT=https://hf-mirror.com`，去掉 OFFLINE）。

## 验证过的冒烟命令（DPLM-2 Bit 共生成，端到端 ✓）

```bash
conda activate dplm
CUDA_VISIBLE_DEVICES=<空闲卡> HF_HOME=$PWD/weights/hf_home \
TORCH_HOME=$PWD/weights/torch_home HF_HUB_OFFLINE=1 \
python generate_dplm2.py \
    --model_name airkingbd/dplm2_bit_650m --bit_model \
    --task co_generation --num_seqs 2 --seq_lens 100 \
    --max_iter 50 --sampling_strategy "annealing@1.1:0.1" \
    --saveto weights/smoke_output
# 产物: co_generation/length_100/{aatype.fasta, struct_token.fasta, pdb/*.pdb}
```

实测记录（2026-12-03，RTX 4090）：模型加载 ~1 分钟；峰值显存 ~4GB（bf16 autocast）；
产物含 500 ATOM 记录的合法 PDB（100 残基 × 5 主链原子）。

## 备注

- 只补全/运行了 **DPLM-2 Bit** 路径（本项目重点关注对象）；dplm_650m /
  dplm2_650m（index 版）权重未下载，folding / inverse_folding / motif
  scaffolding 任务入口未逐一实测（代码路径与 co_generation 共享同一
  generate() 循环，风险主要在各自的数据准备脚本）。
- 显存注意：本机 4090 常被其它任务占满，运行前 `nvidia-smi` 选空闲卡
  （~5GB 空闲即可）。
