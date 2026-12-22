#!/usr/bin/env python3
"""oracle 生命周期管理 + 通信客户端 (纯 stdlib, 两个 env 均可 import).

生命周期约定 (2026-12-12 方案 A, 用户确认): guided 解码进程是 oracle 的
**唯一 owner** —— 自启 (缺省) 或复用 (--oracle-endpoint), finally 统一退场:

  with oracle_service(esmbind_python=..., gpu=...) as client:
      client.set_target(...)
      grads = client.grad(designs)      # 每解码步
  # 退出时: 自启的 -> SHUTDOWN (异常路径也覆盖); 复用的 -> 仅断连不关闭

三重退场保障:
  1. client finally 发 SHUTDOWN (正常/异常路径);
  2. server 空闲超时自退 (oracle_server --idle-timeout, 防 client 被
     SIGKILL 后留孤儿);
  3. manager 关闭超时则 SIGTERM -> SIGKILL 兜底。

传输: stdlib TCP 长度前缀帧 + numpy 字节 (与 oracle_server.py 对称;
规避 torch 2.2/2.8 原生 RPC 协议差异)。
"""
from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

DEFAULT_ESMBIND_PY = "/home/taoyr/anaconda3/envs/esmbind/bin/python"
ORACLE_SERVER = Path(__file__).resolve().parent / "oracle_server.py"


# ---- 帧协议 (与 oracle_server 对称) ----

def _recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("oracle closed")
        buf.extend(chunk)
    return bytes(buf)


def _send_msg(conn, header, body=None):
    hb = json.dumps(header).encode()
    conn.sendall(struct.pack("!I", len(hb)) + hb)
    if body is not None:
        conn.sendall(body)


def _recv_msg(conn):
    (hl,) = struct.unpack("!I", _recv_exact(conn, 4))
    header = json.loads(_recv_exact(conn, hl).decode())
    body = None
    if header.get("body_bytes"):
        body = _recv_exact(conn, header["body_bytes"])
    return header, body


class OracleClient:
    """常驻连接的 oracle 客户端 (解码进程侧)."""

    def __init__(self, host: str, port: int, timeout: float = 300.0):
        self.host, self.port = host, port
        self.conn = socket.create_connection((host, port), timeout=60.0)
        self.conn.settimeout(timeout)
        # 等模型就绪 (服务端加载信号模型期间 PING 会失败)
        deadline = time.time() + 600
        while True:
            try:
                h, _ = self._roundtrip({"cmd": "PING"})
                if h.get("ready"):
                    break
            except (socket.timeout, ConnectionError, OSError):
                pass
            if time.time() > deadline:
                raise TimeoutError("oracle 600s 内未就绪")
            time.sleep(2.0)

    def _roundtrip(self, header, body=None):
        _send_msg(self.conn, header, body)
        return _recv_msg(self.conn)

    def set_target(self, target_sequence: str, target_hotspot_ids,
                   epitope_contact_distance: float, binder_length: int) -> dict:
        h, _ = self._roundtrip({
            "cmd": "SET_TARGET",
            "target_sequence": target_sequence,
            "target_hotspot_ids": list(target_hotspot_ids) if target_hotspot_ids else None,
            "epitope_contact_distance": epitope_contact_distance,
            "binder_length": binder_length,
        })
        if not h.get("ok"):
            raise RuntimeError(f"SET_TARGET 失败: {h}")
        return h

    def grad(self, designs) -> "object":
        """designs [n, L, 20] (numpy/torch, FT 列序) -> [n, L, 20] numpy 梯度."""
        import numpy as np

        arr = (designs.detach().cpu().numpy() if hasattr(designs, "detach")
               else np.asarray(designs))
        arr = np.ascontiguousarray(arr, dtype="<f4")
        n, L = arr.shape[0], arr.shape[1]
        h, body = self._roundtrip(
            {"cmd": "GRAD", "n": n, "L": L, "body_bytes": arr.nbytes},
            arr.tobytes())
        if not h.get("ok"):
            raise RuntimeError(f"GRAD 失败: {h}")
        self.last_losses = h.get("losses")
        return np.frombuffer(body, dtype="<f4").reshape(n, L, 20).copy()

    def close(self):
        try:
            self.conn.close()
        except Exception:
            pass


def _log_tail(log_file, lines: int = 15) -> str:
    try:
        text = Path(log_file).read_text().strip().split("\n")
        return "\n".join(text[-lines:])
    except Exception:
        return "(日志不可读)"


def start_oracle(esmbind_python: str = DEFAULT_ESMBIND_PY,
                 gpu: str | None = None,
                 idle_timeout: float = 900.0,
                 model: str | None = None,
                 ready_timeout: float = 600.0) -> tuple["OracleClient", dict]:
    """自启 oracle 服务进程并等到就绪; 返回 (client, handle).

    handle = {"port", "pid", "port_file"}; 退场请用 stop_oracle(handle).
    """
    port_file = Path(tempfile.mkstemp(suffix=".oracleport",
                                      prefix="fusion_oracle_")[1])
    log_file = Path(tempfile.mkstemp(suffix=".oraclelog",
                                     prefix="fusion_oracle_")[1])
    cmd = [esmbind_python, str(ORACLE_SERVER), "--port-file", str(port_file)]
    if model:
        cmd += ["--model", model]
    if idle_timeout != 900.0:
        cmd += ["--idle-timeout", str(idle_timeout)]
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # oracle (esmbind) 必须用 esmbind 侧的 HF 缓存: 客户端 (dplm env) 的
    # dplm2bit_cond 会把 HF_HOME 指向 dplm-main 权重缓存 (无 ESMFold2),
    # 继承会让 oracle 离线找不到模型 —— 弹出以回到 esmbind 默认缓存
    for k in ("HF_HOME", "HF_TORCH_HOME"):
        env.pop(k, None)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    proc = subprocess.Popen(
        cmd, env=env,
        stdout=open(log_file, "w"), stderr=subprocess.STDOUT,
    )
    deadline = time.time() + ready_timeout
    port = None
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = _log_tail(log_file)
            port_file.unlink(missing_ok=True)
            raise RuntimeError(f"oracle 进程早退 (exit {proc.returncode}); "
                               f"日志尾:\n{tail}")
        if port_file.exists() and port_file.read_text().strip():
            port = int(port_file.read_text().strip())
            try:
                client = OracleClient("127.0.0.1", port)
                handle = {"port": port, "pid": proc.pid,
                          "port_file": str(port_file), "proc": proc,
                          "log_file": str(log_file)}
                return client, handle
            except OSError:
                pass  # 端口已通告但模型仍在加载/未 listen — 重试
        time.sleep(2.0)
    stop_oracle({"port": port, "pid": proc.pid, "port_file": str(port_file),
                 "proc": proc} if port else {"proc": proc,
                                             "port_file": str(port_file)})
    port_file.unlink(missing_ok=True)
    raise TimeoutError(f"oracle {ready_timeout}s 内未就绪")


def stop_oracle(handle: dict, client: "OracleClient | None" = None) -> None:
    """正常退场: SHUTDOWN -> 超时 SIGTERM -> SIGKILL; 清理 port_file."""
    proc = handle.get("proc")
    if client is not None:
        try:
            client._roundtrip({"cmd": "SHUTDOWN"})
            client.close()
        except Exception:
            client.close()
    if proc is not None:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    pf = handle.get("port_file")
    if pf:
        Path(pf).unlink(missing_ok=True)


class oracle_service:
    """context manager: 自启/复用 oracle 并保证退场干净.

    endpoint 给定 -> 仅复用 (退出只断连, 不杀外部 oracle);
    endpoint 缺省 -> 自启 (owner), 退出 SHUTDOWN。
    """

    def __init__(self, endpoint: str | None = None,
                 esmbind_python: str = DEFAULT_ESMBIND_PY,
                 gpu: str | None = None, idle_timeout: float = 900.0):
        self.endpoint = endpoint
        self.esmbind_python = esmbind_python
        self.gpu = gpu
        self.idle_timeout = idle_timeout
        self.client: OracleClient | None = None
        self.handle: dict | None = None

    def __enter__(self) -> OracleClient:
        if self.endpoint:
            host, _, port = self.endpoint.rpartition(":")
            self.client = OracleClient(host or "127.0.0.1", int(port))
            print(f"[oracle] 复用外部 oracle {self.endpoint}", flush=True)
        else:
            self.client, self.handle = start_oracle(
                esmbind_python=self.esmbind_python, gpu=self.gpu,
                idle_timeout=self.idle_timeout)
            print(f"[oracle] 已启动 pid={self.handle['pid']} "
                  f"port={self.handle['port']}", flush=True)
        return self.client

    def __exit__(self, exc_type, exc, tb):
        if self.handle is not None:          # 自启的 -> owner 退场
            stop_oracle(self.handle, client=self.client)
            print("[oracle] 已关闭 (owner 退场)", flush=True)
        elif self.client is not None:        # 复用的 -> 仅断连
            self.client.close()
            print("[oracle] 已断连 (外部 oracle 保持运行)", flush=True)
        return False
