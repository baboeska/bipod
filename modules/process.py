"""Process, queue, and resource management helpers for Bipod Live."""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import signal
import subprocess
import sys
import threading
from typing import Any

import psutil

LOG = logging.getLogger("bipod")


def _format_memory_mib(value: int | None) -> str:
    return "n/a" if value is None else f"{value / (1024**2):.0f}MiB"


def _process_rss_bytes(pid: int | None) -> int | None:
    if pid is None:
        return None
    try:
        return int(psutil.Process(pid).memory_info().rss)
    except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
        return None


def _nvidia_memory_usage() -> tuple[int, int]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        check=True,
        text=True,
        timeout=3.0,
    )
    gpu_rows: list[tuple[int, int]] = []
    for line in result.stdout.splitlines():
        if line.strip():
            fields = line.split(",")
            if len(fields) != 2:
                raise ValueError("nvidia-smi returned malformed GPU memory values")
            gpu_rows.append((int(fields[0].strip()), int(fields[1].strip())))
    if not gpu_rows:
        raise ValueError("nvidia-smi returned no usable GPU memory values")
    return (
        sum(row[0] for row in gpu_rows) * 1024**2,
        sum(row[1] for row in gpu_rows) * 1024**2,
    )


def sd_notify(message: str) -> None:
    """Best-effort systemd notification; no-op outside a Type=notify service."""
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    import socket
    if address.startswith("@"):
        address = "\0" + address[1:]
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sock.connect(address)
        sock.sendall(message.encode("utf-8"))
    except OSError:
        LOG.debug("systemd notify unavailable", exc_info=True)
    finally:
        sock.close()


def put_latest(target: mp.Queue, item: Any) -> Any | None:
    """Bounded latest-value queue: discard oldest item if full and return evicted item."""
    evicted = None
    try:
        target.put_nowait(item)
        return None
    except (queue.Full, ValueError, OSError):
        pass
    try:
        evicted = target.get_nowait()
    except (queue.Empty, ValueError, OSError):
        pass
    try:
        target.put_nowait(item)
    except (queue.Full, ValueError, OSError):
        pass
    return evicted


def close_mp_queue(q: Any, timeout_sec: float = 1.0) -> None:
    """Safely close and detach a multiprocessing queue without hanging shutdown."""
    if q is None:
        return

    def _drain_bounded() -> None:
        for _ in range(128):
            try:
                q.get_nowait()
            except Exception:
                break

    def _detach_and_close() -> None:
        try:
            q.cancel_join_thread()
        except Exception:
            pass
        try:
            q.close()
        except Exception:
            pass

    t_drain = threading.Thread(target=_drain_bounded, daemon=True)
    t_drain.start()
    t_drain.join(timeout=min(0.25, timeout_sec))

    t_close = threading.Thread(target=_detach_and_close, daemon=True)
    t_close.start()
    t_close.join(timeout=max(0.2, timeout_sec))


def force_kill_tree(proc: mp.Process | None) -> None:
    """Kill a process and all its descendants, bypassing graceful shutdown."""
    if proc is None:
        return
    pid = proc.pid
    alive = False
    try:
        alive = bool(proc.is_alive())
    except Exception:
        alive = False
    if not alive and pid is None:
        return

    if sys.platform.startswith("win") and pid is not None:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
        except Exception:
            LOG.debug("taskkill failed for pid %s", pid, exc_info=True)
    elif pid is not None:
        try:
            pgid = os.getpgid(pid)
            if pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGKILL)
            elif hasattr(proc, "kill"):
                proc.kill()
        except (ProcessLookupError, PermissionError, OSError):
            try:
                if hasattr(proc, "kill"):
                    proc.kill()
            except Exception:
                pass
    try:
        proc.join(timeout=1.0)
    except Exception:
        pass


def terminate_process(
    proc: mp.Process | None,
    stop_ev: Any = None,
    grace_sec: float = 2.0,
    force_immediately: bool = False,
) -> None:
    """Stop a child process cleanly with bounded waits and SIGKILL fallback."""
    if proc is None:
        return
    if stop_ev is not None:
        try:
            stop_ev.set()
        except Exception:
            pass

    try:
        if force_immediately:
            force_kill_tree(proc)
            return

        if proc.is_alive():
            proc.join(timeout=max(0.2, float(grace_sec)))
        if proc.is_alive():
            if sys.platform.startswith("win"):
                force_kill_tree(proc)
                return
            try:
                proc.terminate()
            except Exception:
                pass
            proc.join(timeout=1.5)
        if proc.is_alive():
            force_kill_tree(proc)
    except Exception:
        LOG.debug("Error terminating child process", exc_info=True)


def _ignore_worker_sigint() -> None:
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass


def _isolate_process_group() -> None:
    """Detach child from parent PGID on POSIX so os.killpg only targets this worker tree."""
    if not sys.platform.startswith("win"):
        try:
            os.setpgrp()
        except OSError:
            LOG.debug("Could not set process group for child worker", exc_info=True)
