#!/usr/bin/env python3
"""fusion oracle 服务 — GILC 引导式解码的跨环境信号服务 (esmbind env).

架构 (2026-12-12 方案 A): DPLM-2 Bit (dplm env) 与 ESMFold2 信号模型
(esmbind env) 因 `esm` 同名包冲突无法同环境加载 (byprot 需 fairseq 系旧
esm 的 esmfold.v1/Alphabet, 引擎需新 ESM 系的 esm.models.esmfold2), 故
oracle 作为本 env 的**常驻服务进程**存在: 解码进程每个解码步经 TCP 送入
GS+ST 采样的设计 one-hot, 取回 hallucination 信号 (结构 loss) 对设计矩阵
的梯度 —— 即"hallucination 单步打分器"的跨环境形态 (r = −Σ w·loss, 无 plm;
自然性由 DPLM 先验承担, 任务方向由本 oracle 提供)。

协议 (stdlib TCP 长度前缀帧, 传输 numpy 字节 —— 规避 torch 2.2/2.8 版本
差异; [n,158,20] float32 ≈ 63KB/次, IPC 开销 vs fold 计算 0.3-1s 可忽略):
  SET_TARGET  {target_sequence, target_hotspot_ids?, epitope_contact_distance,
               binder_length}      -> 缓存 target_one_hot + 热点邻域掩码
                                     (bd.precompute_inter_neighborhood_mask)
  GRAD        {n, L, body_bytes} + body [n,L,20] float32 (FT 列序设计 one-hot)
              -> r_i = −Σ_k w_k·loss_k[i]; Σ_i r_i 反传
              -> body [n,L,20] float32 梯度 (+ header.losses 日志值)
  PING        -> 就绪探针 (模型加载完成后 ok=True)
  SHUTDOWN    -> 回执后 exit(0) (正常退场)
生命周期: 由 oracle_manager 统一管理; guided 解码进程是唯一 owner (finally
SHUTDOWN); 本进程另有空闲超时自退 (防 client 异常终止留下孤儿)。

运行: esmbind env; 由 oracle_manager 启动, 不手动运行
  CUDA_VISIBLE_DEVICES=<卡> python oracle_server.py --port-file <path>
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

_HERE = Path(__file__).resolve().parent
ENGINE_DIR = (_HERE.parent / "refrepos" / "esmfold2-hallucination").resolve()
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

DEFAULT_MODEL = "ESMFold2-Experimental-Fast"   # hallucination 信号模型
                                               # (inversion_models 首个)


# ---- 帧协议 (stdlib TCP) ----

def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(conn: socket.socket) -> tuple[dict, bytes | None]:
    (hl,) = struct.unpack("!I", _recv_exact(conn, 4))
    header = json.loads(_recv_exact(conn, hl).decode())
    body = None
    if header.get("body_bytes"):
        body = _recv_exact(conn, header["body_bytes"])
    return header, body


def send_msg(conn: socket.socket, header: dict, body: bytes | None = None) -> None:
    hb = json.dumps(header).encode()
    conn.sendall(struct.pack("!I", len(hb)) + hb)
    if body is not None:
        conn.sendall(body)


# ---- oracle 实现 ----

class Oracle:
    """信号模型 + fold/loss/grad. 参数冻结, 梯度只流向设计矩阵."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        import torch
        import run_stage1 as rs1
        import esmcp.binder_design as bd
        from transformers.models.esmfold2.modeling_esmfold2_experimental import (
            ESMFold2ExperimentalModel,
        )

        self.torch = torch
        self.bd = bd
        t0 = time.time()
        rs1.apply_patch_a()   # Transition bf16 autocast 包装 — 引擎所有入口
                              # 同款; 缺它则 fold 在 _addmm_residual 裸撞 dtype
        # 直载 fold 模型, **不带 ESMC-6B** (_load_hf_model 的 load_esmc 强制
        # 载入 ~12GB ESMC, 但 fold/loss 只用 fold 主干, ESMC 是 plm 的机器
        # —— oracle 无 plm, 不需要它; 省下 12GB 显存)
        model = ESMFold2ExperimentalModel.from_pretrained(
            f"biohub/{model_name}", load_esmc=False
        )
        model.configure_lm_dropout(0.5, force_lm_dropout_during_inference=True)
        kernel_backend = None
        if bd.TRITON_KERNELS_AVAILABLE:
            kernel_backend = bd.BACKEND_FUSED
        elif bd.CUE_AVAILABLE:
            kernel_backend = bd.BACKEND_CUEQ
        model.set_kernel_backend(kernel_backend)
        self.model = model.to(device="cuda").eval().requires_grad_(False)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self._target = None
        print(f"[oracle] 信号模型就绪 ({model_name}) {time.time() - t0:.0f}s",
              flush=True)

    def set_target(self, target_sequence: str, target_hotspot_ids,
                   epitope_contact_distance: float, binder_length: int) -> dict:
        import torch

        self.target_sequence = target_sequence
        self.hotspots = target_hotspot_ids
        self.contact_distance = epitope_contact_distance
        self.binder_length = binder_length
        self.target_one_hot = self.bd.build_target_one_hot(
            target_sequence, device="cuda")
        self.neighborhood_mask = None
        if target_hotspot_ids:
            mask = self.bd.precompute_inter_neighborhood_mask(
                self.model, target_sequence, self.target_one_hot,
                binder_length, list(target_hotspot_ids),
                batch_size=1, device="cuda",
            )
            self.neighborhood_mask = mask  # None = 退路 full coverage
        return {"ok": True,
                "neighborhood_mask": bool(self.neighborhood_mask is not None)}

    def grad(self, designs_np, seed=None, chunk: int = 1) -> tuple[dict, bytes]:
        """designs_np [n, L, 20] float32 (FT 列序) -> (losses 日志, 梯度 bytes).

        逐条折叠 (chunk=1, 2026-12-17 用户定): 带梯度前向的激活内存按
        **单份复合物**封顶 —— 峰值随折叠 token 数线性增长, s61 案例
        (L≈290) 下 chunk=2 可行, 但更大蛋白会 OOM, 故取 1 以适配后续
        大蛋白测试; 与同卡的 DPLM 解码进程共享 24GB 显存. 梯度数值与
        chunk 无关 (distogram = trunk 输出, 与批量划分无关), 代价仅是
        块数增加、每步略慢.
        """
        import numpy as np
        torch = self.torch
        bd = self.bd
        n = designs_np.shape[0]
        L = designs_np.shape[1]
        out = np.empty((n, L, 20), dtype=np.float32)
        loss_log = {}
        for s in range(0, n, chunk):
            design = torch.from_numpy(
                np.ascontiguousarray(designs_np[s:s + chunk], dtype=np.float32)
            ).to("cuda").requires_grad_(True)
            fold = bd.fold_and_get_distogram(
                self.model, self.target_sequence, self.target_one_hot,
                design, num_loops=1, num_sampling_steps=1,
                calculate_confidence=False, seed=seed,
            )
            losses = bd.compute_structure_losses(
                fold["distogram_logits"], self.binder_length,
                target_sequence=self.target_sequence,
                target_hotspot_ids=self.hotspots,
                epitope_contact_distance=self.contact_distance,
                inter_neighborhood_mask=self.neighborhood_mask,
                loss_weights=bd.LOSS_WEIGHTS,
            )
            # r_i = −Σ_k w_k · loss_k[i]  (无 plm; DPLM 先验管自然性)
            total_r = 0.0
            for k, v in losses.items():
                w = float(bd.LOSS_WEIGHTS.get(k.replace("_loss", ""), 0.0))
                if w:
                    total_r = total_r - w * v.float().sum()
                loss_log.setdefault(k, []).append(
                    float(v.float().mean()))
            total_r.backward()
            out[s:s + chunk] = design.grad.detach().cpu().numpy()
            del design, fold, losses
        torch.cuda.empty_cache()
        loss_log = {k: round(sum(v) / len(v), 4) for k, v in loss_log.items()}
        return loss_log, out.tobytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0, help="0 = 自动分配")
    ap.add_argument("--idle-timeout", type=float, default=900.0,
                    help="无连接空闲自退秒数 (孤儿兜底)")
    ap.add_argument("--recv-timeout", type=float, default=300.0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    port = srv.getsockname()[1]
    Path(args.port_file).write_text(str(port))
    print(f"[oracle] bind {args.host}:{port} (port-file 已写), 加载模型...",
          flush=True)

    oracle = Oracle(args.model)
    srv.listen(1)
    print(f"[oracle] READY port={port}", flush=True)

    served = 0
    while True:
        srv.settimeout(args.idle_timeout)
        try:
            conn, addr = srv.accept()
        except socket.timeout:
            print(f"[oracle] 空闲 {args.idle_timeout}s 自退 (served={served})",
                  flush=True)
            return
        conn.settimeout(args.recv_timeout)
        try:
            while True:
                header, body = recv_msg(conn)
                cmd = header.get("cmd")
                if cmd == "PING":
                    send_msg(conn, {"ok": True, "ready": True})
                elif cmd == "SET_TARGET":
                    out = oracle.set_target(
                        header["target_sequence"],
                        header.get("target_hotspot_ids"),
                        float(header.get("epitope_contact_distance", 12.0)),
                        int(header["binder_length"]),
                    )
                    send_msg(conn, out)
                elif cmd == "GRAD":
                    n, L = int(header["n"]), int(header["L"])
                    designs = __import__("numpy").frombuffer(
                        body, dtype="<f4").reshape(n, L, 20)
                    loss_log, gbytes = oracle.grad(
                        designs, seed=header.get("seed"))
                    send_msg(conn, {"ok": True, "losses": loss_log,
                                    "body_bytes": len(gbytes)}, gbytes)
                    served += 1
                elif cmd == "SHUTDOWN":
                    send_msg(conn, {"ok": True, "bye": True})
                    print(f"[oracle] SHUTDOWN (served={served})", flush=True)
                    return
                else:
                    send_msg(conn, {"ok": False, "error": f"unknown cmd {cmd}"})
        except (socket.timeout, ConnectionError) as e:
            print(f"[oracle] 连接中断 ({type(e).__name__}), 继续等待",
                  flush=True)
        finally:
            try:
                conn.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
