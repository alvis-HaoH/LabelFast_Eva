from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

# 中文：全局日志路径指向 user_projects 目录下的 agent_run.log
_LOG_PATH = Path(__file__).resolve().parent / "user_projects" / "agent_run.log"

# 中文：线程级别锁，避免同进程内并发写造成内容交错
_thread_lock = threading.Lock()

try:  # pragma: no cover - 平台差异导致 ImportError 时走降级路径
    import fcntl  # type: ignore
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore


def _ensure_log_dir() -> None:
    # 中文：写入前确保日志目录存在
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def _acquire_file_lock(handle) -> None:
    # 中文：若可用则使用fcntl进行跨进程互斥
    if fcntl is None:
        return
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    except Exception:
        pass


def _release_file_lock(handle) -> None:
    # 中文：释放fcntl锁，忽略异常避免阻断主流程
    if fcntl is None:
        return
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass


def _resolve_project_name(project_path: Path) -> str:
    # 中文：尽量输出相对路径，便于追踪归属
    base_dir = Path(__file__).resolve().parent / "user_projects"
    try:
        return str(project_path.resolve().relative_to(base_dir.resolve()))
    except Exception:
        return project_path.name


def record_agent_run(
    username: Optional[str],
    project_path: Path,
    model_key: Optional[str],
    data_rows: int,
) -> None:
    # 中文：对外暴露的日志写入入口
    _ensure_log_dir()
    timestamp = datetime.now().isoformat(timespec="seconds")
    entry = {
        "timestamp": timestamp,
        "user": username or "unknown",
        "project": _resolve_project_name(project_path),
        "model_name": model_key or "unknown",
    }
    try:
        entry["data_rows"] = max(int(data_rows), 0)
    except Exception:
        entry["data_rows"] = 0
    line = json.dumps(entry, ensure_ascii=False)

    with _thread_lock:
        with open(_LOG_PATH, "a", encoding="utf-8") as handle:
            _acquire_file_lock(handle)
            try:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                _release_file_lock(handle)
