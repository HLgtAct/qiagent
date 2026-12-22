"""QiAgent 结构化故障记录（Failures）。

模块地图：

* ``models``         -- FailureRecord / StackFrame
* ``fingerprint``    -- 指纹归一化、入参摘要引用
* ``stack``          -- Python 异常栈结构化提取（不含局部变量）
* ``sandbox``        -- 沙箱 traceback 解析与出错行映射
* ``recorder``       -- 可靠落盘（JSONL / 内存 Sink，失败兜底 stderr）
* ``logging_bridge`` -- 标准 logging 注入 trace_id/span_id 并输出 JSON
"""

from .fingerprint import arguments_reference, compute_fingerprint, normalize_message
from .logging_bridge import (
    JsonLogFormatter,
    TraceContextFilter,
    configure_trace_logging,
)
from .models import FailureRecord, SideEffectState, StackFrame
from .recorder import (
    FailureRecorder,
    FailureSink,
    JsonlFailureSink,
    MemoryFailureSink,
    get_default_failure_recorder,
    sanitize_failure,
    set_default_failure_recorder,
)
from .sandbox import SandboxTraceback, parse_sandbox_traceback
from .stack import exception_stack_frames

__all__ = [
    "FailureRecorder",
    "FailureRecord",
    "FailureSink",
    "JsonLogFormatter",
    "JsonlFailureSink",
    "MemoryFailureSink",
    "SandboxTraceback",
    "SideEffectState",
    "StackFrame",
    "TraceContextFilter",
    "arguments_reference",
    "compute_fingerprint",
    "configure_trace_logging",
    "exception_stack_frames",
    "get_default_failure_recorder",
    "normalize_message",
    "parse_sandbox_traceback",
    "sanitize_failure",
    "set_default_failure_recorder",
]
