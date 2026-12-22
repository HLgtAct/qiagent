"""解析沙箱合并输出里的 Python traceback。

沙箱启动器用 ``exec(compile(..., '<sandbox>', 'exec'))`` 执行用户代码，
traceback 里会混入启动器自身的 ``<string>`` 帧；这里只保留用户代码帧，
并把出错行号映射回提交的源码，方便诊断时直接定位到行。
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .models import StackFrame

_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in (.+))?\s*$')
_EXCEPTION_RE = re.compile(r"^([A-Za-z_][\w.]*)(?::\s?(.*))?$")
_KNOWN_EXCEPTION_RE = re.compile(
    r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning|Iteration))"
    r"(?::\s?(.*))?$"
)
_USER_FRAME_FILES = {"<sandbox>"}


class SandboxTraceback(BaseModel):
    exception_type: str | None = None
    message: str = ""
    frames: list[StackFrame] = Field(default_factory=list)
    failing_line_number: int | None = None
    failing_line: str | None = None


def parse_sandbox_traceback(
    output: str,
    code: str | None = None,
    *,
    max_frames: int = 20,
) -> SandboxTraceback | None:
    lines = output.splitlines()
    found: list[tuple[str, int, str, int]] = []
    for index, line in enumerate(lines):
        match = _FRAME_RE.match(line)
        if match is None:
            continue
        found.append((
            match.group(1),
            int(match.group(2)),
            (match.group(3) or "").strip() or "<module>",
            index,
        ))

    user_frames = [item for item in found if item[0] in _USER_FRAME_FILES]
    if user_frames:
        chosen = user_frames[-max_frames:]
        last_index = chosen[-1][3]
        exception_type: str | None = None
        message = ""
        for line in lines[last_index + 1:]:
            stripped = line.strip()
            if not stripped or line[:1].isspace():
                continue
            match = _EXCEPTION_RE.match(stripped)
            if match is not None:
                exception_type = match.group(1)
                message = (match.group(2) or "").strip()
    else:
        chosen = []
        exception_type = None
        message = ""
        for line in lines:
            stripped = line.strip()
            if not stripped or line[:1].isspace():
                continue
            match = _KNOWN_EXCEPTION_RE.match(stripped)
            if match is not None:
                exception_type = match.group(1)
                message = (match.group(2) or "").strip()

    if not chosen and exception_type is None:
        return None

    frames = [
        StackFrame(file=filename, line=lineno, function=function)
        for filename, lineno, function, _ in chosen
    ]
    failing_line_number = frames[-1].line if frames else None
    failing_line = None
    if code is not None and failing_line_number is not None:
        source_lines = code.splitlines()
        if 1 <= failing_line_number <= len(source_lines):
            failing_line = source_lines[failing_line_number - 1]
    return SandboxTraceback(
        exception_type=exception_type,
        message=message,
        frames=frames,
        failing_line_number=failing_line_number,
        failing_line=failing_line,
    )
