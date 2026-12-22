"""异常栈结构化提取：只保留文件/行号/函数名，不采集局部变量。

文件路径尽量相对工作区根目录，工作区外的帧只留文件名，避免泄露本机路径。
"""

from __future__ import annotations

import traceback
from pathlib import Path

from .models import StackFrame


def _display_file(filename: str, root: Path | None) -> str:
    if filename.startswith("<"):
        return filename
    path = Path(filename)
    base = (root or Path.cwd()).resolve()
    try:
        return path.resolve().relative_to(base).as_posix()
    except (OSError, ValueError):
        return path.name


def exception_stack_frames(
    exc: BaseException,
    *,
    root: str | Path | None = None,
    max_frames: int = 20,
) -> list[StackFrame]:
    if max_frames <= 0:
        return []
    extracted = traceback.extract_tb(exc.__traceback__)[-max_frames:]
    base = Path(root) if root is not None else None
    return [
        StackFrame(
            file=_display_file(frame.filename, base),
            line=frame.lineno or 0,
            function=frame.name,
        )
        for frame in extracted
    ]
