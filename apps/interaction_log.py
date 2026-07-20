"""
交互日志 — 记录 P2P 多Agent协作的完整流程.

输出到 logs/ 目录, 每次运行一个文件.
日志行缓冲 — 每条日志立即落盘, 不积压.
"""

import logging
import os
import time
from datetime import datetime
from pathlib import Path

_log_dir = Path(__file__).resolve().parent.parent / "logs"
_log_dir.mkdir(exist_ok=True)


def _new_log_path() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(_log_dir / f"xiyou_{ts}.log")


def _line_buffered_handler(path: str, encoding: str = "utf-8") -> logging.FileHandler:
    """创建行缓冲 FileHandler — 每条日志立即落盘."""
    fh = logging.FileHandler(path, encoding=encoding)
    # 以行缓冲模式重新打开, 替代 FileHandler 默认的全缓冲
    fh.stream = open(path, "a", encoding=encoding, buffering=1)
    return fh


def setup_logger(name: str = "xiyou") -> logging.Logger:
    """交互日志 — 同一进程复用同一个文件."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # 已经配置过, 不重复

    logger.setLevel(logging.DEBUG)

    fh = _line_buffered_handler(_new_log_path())
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter(
        "%(asctime)s | %(message)s", datefmt="%H:%M:%S"
    ))
    logger.addHandler(sh)
    return logger


def new_session_marker() -> None:
    """新会话分隔标记."""
    log.info("=" * 50)
    log.info("=== 新会话 ===")
    log.info("=" * 50)


# 全局 logger 实例
log = setup_logger("xiyou")


# ======================================================================
# GUI 显示日志 — 记录用户在聊天框看到的内容
# ======================================================================

def setup_display_logger() -> logging.Logger:
    """GUI 显示日志 — 仅追加用户可见内容, 同一进程复用."""
    dlog = logging.getLogger("xiyou_display")
    if dlog.handlers:
        return dlog

    dlog.setLevel(logging.INFO)
    fh = _line_buffered_handler(_new_log_path().replace("xiyou_", "display_"))
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
    dlog.addHandler(fh)
    return dlog


display_log = setup_display_logger()


def log_display(role: str, content: str) -> None:
    """记录一条 GUI 显示的聊天内容."""
    name = {"wukong": "悟空", "bajie": "八戒", "tangseng": "唐僧",
            "shaheshang": "沙僧", "system": "系统", "user": "用户"}.get(role, role)
    display_log.info(f"[{name}] {content}")
