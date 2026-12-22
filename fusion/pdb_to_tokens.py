#!/usr/bin/env python3
"""fusion PDB -> 结构 token 脚本 — 复用 dplm-main 现有流程 (refrepos 只读).

现有流程确认 (2026-12-08 考察): dplm-main 的数据管线本身就吃 PDB 文件 —
  du.process_pdb_file(pdb)      Bio.PDB 解析, 逐链提取 37 原子特征
  PdbDataset.process_chain      modeled 残基裁剪 + openfold transforms
  VQModel.tokenize(atom_positions, res_mask, seq_length)
                                GVP 编码器 (每残基 N/CA/C 前 3 原子,
                                gvp_encoder.py:33) -> LFQ -> token 索引
官方仓库没有现成 CLI (scaffolding 用预提供的 token FASTA), 本脚本把上述
三步接成一条命令, 全部函数逐字节复用 refrepos.

token 文本形式 (canonical, struct_ids_to_seq / struct_seq_to_ids 同款):
  "2232,2234,..."  4 位补零逗号分隔, 每位置一个 0-8191 的 LFQ 码本索引;
  DPLM-2 词表 id = 索引 + 36 (struct_vocab_offset, 词表 "0000".."8191" 在 36..8227).

多链 PDB: struct_tokenizer 在单链上训练, 多链 concat 会把链间断当共价邻接
(训练管线的 concat 行为), 故本脚本默认**要求显式选链** (--chain), 复合物
PDB 通常取 binder 链 (fold_complex 产物: target 链在前 A, binder 在后 B).

运行环境: **dplm env** (byprot + openfold 安装处), 权重走 refrepos 本地缓存:
  HF_HOME=<dplm-main>/weights/hf_home  TORCH_HOME=<dplm-main>/weights/torch_home
  HF_HUB_OFFLINE=1  (脚本已内置 setdefault)

示例:
  /home/taoyr/anaconda3/envs/dplm/bin/python pdb_to_tokens.py \
      --pdb outputs/structures/3RRQ_single__step0149.pdb --list-chains
  /home/taoyr/anaconda3/envs/dplm/bin/python pdb_to_tokens.py \
      --pdb outputs/structures/3RRQ_single__step0149.pdb --chain B --roundtrip \
      --fasta outputs/structures/3RRQ_single__step0149.binder.fasta

产物: --out JSON (默认 <pdb_stem>.<chain>.tokens.json):
  tokens (0-based LFQ 索引) / vocab_ids (+36) / token_seq (4位逗号文本) /
  n_residues / aa_seq / roundtrip_rmsd (可选)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
DPLM_MAIN = (_HERE.parent / "refrepos" / "dplm-main").resolve()

# dplm 权重本地缓存 (必须在 byprot import / snapshot_download 前落定)
os.environ.setdefault("HF_HOME", str(DPLM_MAIN / "weights" / "hf_home"))
os.environ.setdefault("TORCH_HOME", str(DPLM_MAIN / "weights" / "torch_home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
if str(DPLM_MAIN / "src") not in sys.path:
    sys.path.insert(0, str(DPLM_MAIN / "src"))

import torch  # noqa: E402

from byprot.datamodules.pdb_dataset import utils as du  # noqa: E402
from byprot.datamodules.pdb_dataset.pdb_datamodule import (  # noqa: E402
    load_from_pdb,
)
from byprot.models.utils import get_struct_tokenizer  # noqa: E402

DEFAULT_MODEL = "airkingbd/struct_tokenizer"


# ---- PDB 链选择 (Bio.PDB; 仅落临时单链文件, refrepos 零写入) ----


def list_chains(pdb_path: Path) -> list[dict]:
    from Bio.PDB import PDBParser

    struct = PDBParser(QUIET=True).get_structure(
        pdb_path.stem, str(pdb_path)
    )
    out = []
    for chain in struct.get_chains():
        n = sum(1 for res in chain if res.id[0] == " ")  # 仅标准残基
        out.append({"chain": chain.id, "n_residues": n})
    return out


def split_chain_pdb(pdb_path: Path, chain_id: str) -> Path:
    """抽出单链写临时 PDB (tempfile, 不碰原文件)."""
    import tempfile
    from Bio.PDB import PDBIO, PDBParser, Select

    struct = PDBParser(QUIET=True).get_structure(
        pdb_path.stem, str(pdb_path)
    )
    if chain_id not in [c.id for c in struct.get_chains()]:
        raise SystemExit(
            f"链 {chain_id!r} 不在 {pdb_path.name} 中: "
            f"{[c.id for c in struct.get_chains()]}"
        )

    class _Sel(Select):
        def accept_chain(self, chain):
            return chain.id == chain_id

    tmp = Path(tempfile.mkstemp(suffix=".pdb", prefix=f"{pdb_path.stem}_")[1])
    io = PDBIO()
    io.set_structure(struct)
    io.save(str(tmp), _Sel())
    return tmp


# ---- token 化 (复用现有流程) ----


def pdb_to_tokens(pdb_path: Path, model_name: str = DEFAULT_MODEL, device="cuda"):
    """单链 PDB -> LFQ token 索引 [L] (0-based, cpu long tensor)."""
    feats = load_from_pdb(str(pdb_path))
    batch = {
        "all_atom_positions": feats["all_atom_positions"]
        .float()
        .unsqueeze(0)
        .to(device),
        "res_mask": torch.as_tensor(feats["res_mask"])
        .unsqueeze(0)
        .to(device),
        "seq_length": torch.as_tensor(feats["seq_length"])
        .long()
        .reshape(1)
        .to(device),
    }
    stok = get_struct_tokenizer(model_name, eval_mode=True).to(device)
    with torch.no_grad():
        tokens = stok.tokenize(
            atom_positions=batch["all_atom_positions"],
            res_mask=batch["res_mask"],
            seq_length=batch["seq_length"],
        )
    return tokens[0].long().cpu(), stok, feats


def struct_ids_to_seq(ids) -> str:
    """canonical 文本形式 (与 pdb_datamodule.struct_ids_to_seq 同款)."""
    return ",".join(f"{int(i):04d}" for i in ids)


def roundtrip_rmsd(stok, tokens, feats) -> float:
    """tokens -> 解码坐标, 与输入 CA 做 Kabsch 对齐 RMSD (自检重建质量).

    detokenize 输出 atom37_positions [B, L, 37, 3] (structok_lfq.py:248),
    CA 为 atom37 序 1 (residue_constants.atom_order["CA"]).
    """
    import numpy as np
    from openfold.np import residue_constants

    ca_idx = residue_constants.atom_order["CA"]
    ids = tokens[None].to(next(stok.parameters()).device)
    res_mask = torch.as_tensor(feats["res_mask"])[None].to(ids.device)
    with torch.no_grad():
        out = stok.detokenize(struct_tokens=ids, res_mask=res_mask)
    pred_ca = out["atom37_positions"][0][:, ca_idx].float().cpu().numpy()
    ca_mask = out["atom37_mask"][0][:, ca_idx].cpu().numpy() > 0
    true_ca = np.asarray(feats["all_atom_positions"])[:, ca_idx, :]
    mask = (np.asarray(feats["res_mask"]).astype(bool)) & ca_mask
    p, q = pred_ca[mask], true_ca[mask]
    p -= p.mean(0)
    q -= q.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    rmsd = float(np.sqrt(((p @ r - q) ** 2).sum(1).mean()))
    return rmsd


def main() -> None:
    p = argparse.ArgumentParser(
        description="PDB -> 结构 token (复用 dplm-main 现有流程)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--pdb", required=True)
    p.add_argument("--chain", default=None,
                   help="目标链 id; 多链 PDB 必须显式给出 (复合物通常取 binder 链)")
    p.add_argument("--list-chains", action="store_true",
                   help="只列出链与残基数, 不做 token 化")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--roundtrip", action="store_true",
                   help="tokens->解码坐标, 报告对输入的 CA 对齐 RMSD")
    p.add_argument("--fasta", default=None,
                   help="另存 token FASTA (DPLM-2 inverse_folding 同款文本形式)")
    p.add_argument("--out", default=None, help="JSON 输出路径")
    args = p.parse_args()

    pdb_path = Path(args.pdb).resolve()
    if not pdb_path.exists():
        raise SystemExit(f"PDB 不存在: {pdb_path}")

    chains = list_chains(pdb_path)
    print(f"[pdb2tok] {pdb_path.name} 链: {chains}")
    if args.list_chains:
        return
    if args.chain == "last" and len(chains) > 1:
        args.chain = chains[-1]["chain"]  # fold_complex 产物: binder 恒为末链
        print(f"[pdb2tok] --chain last -> 链 {args.chain}")
    if len(chains) > 1 and args.chain is None:
        raise SystemExit("多链 PDB 须用 --chain 显式选链 (struct_tokenizer 单链训练)")

    work_pdb = pdb_path if args.chain is None or len(chains) == 1 else None
    if work_pdb is None:
        work_pdb = split_chain_pdb(pdb_path, args.chain)
        print(f"[pdb2tok] 已抽出链 {args.chain} -> {work_pdb.name} (临时文件)")

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    t0 = __import__("time").time()
    tokens, stok, feats = pdb_to_tokens(work_pdb, args.model, device=device)
    ids = tokens.tolist()
    vocab_ids = [i + 36 for i in ids]  # struct_vocab_offset
    aa_seq = du.aatype_to_seq(feats["aatype"])

    record = {
        "pdb": str(pdb_path),
        "chain": args.chain or (chains[0]["chain"] if len(chains) == 1 else None),
        "model": args.model,
        "n_residues": len(ids),
        "aa_seq": aa_seq,
        "tokens": ids,
        "vocab_ids": vocab_ids,
        "token_seq": struct_ids_to_seq(ids),
    }
    if args.roundtrip:
        rmsd = roundtrip_rmsd(stok, tokens, feats)
        record["roundtrip_ca_rmsd"] = round(rmsd, 3)
        print(f"[pdb2tok] roundtrip CA RMSD = {rmsd:.3f} Å "
              f"(LFQ 重建量级参考: ~1.3-2.0)")

    out_path = Path(args.out) if args.out else (
        pdb_path.parent / f"{pdb_path.stem}.{record['chain'] or 'A'}.tokens.json"
    )
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    if args.fasta:
        header = f">{pdb_path.stem}_{record['chain'] or 'A'}"
        Path(args.fasta).write_text(f"{header}\n{record['token_seq']}\n")
        print(f"[pdb2tok] token FASTA -> {args.fasta}")

    head = ",".join(f"{i:04d}" for i in ids[:8])
    print(f"[pdb2tok] {len(ids)} 残基 -> tokens, 头部: {head}... "
          f"(词表 id {vocab_ids[0]}..)")
    print(f"[pdb2tok] JSON -> {out_path}  ({__import__('time').time() - t0:.1f}s)")
    if work_pdb != pdb_path:
        work_pdb.unlink()  # 清理临时单链文件


if __name__ == "__main__":
    main()
