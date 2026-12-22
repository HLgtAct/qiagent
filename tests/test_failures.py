"""Tests for structured failure records (record layer)."""

import asyncio
import io
import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from muti_agent.agents import AgentRegistry
from muti_agent.core.config import RuntimeConfig
from muti_agent.core.events import EventBus
from muti_agent.core.llm import LLMResponse, ScriptedLLM
from muti_agent.core.models import Principal, ToolCall, UserRequest
from muti_agent.core.state import SharedState
from muti_agent.core.storage import InMemoryArtifactStore
from muti_agent.core.tools import FunctionTool, ToolRegistry
from muti_agent.harness import (
    AgentHarness,
    FunctionToolExecutor,
    HarnessLimits,
    HarnessToolResult,
)
from muti_agent.runtime import DirectOrchestrator, NoopTracer
from observability.failures import (
    FailureRecorder,
    FailureRecord,
    JsonLogFormatter,
    JsonlFailureSink,
    MemoryFailureSink,
    StackFrame,
    TraceContextFilter,
    compute_fingerprint,
    exception_stack_frames,
    parse_sandbox_traceback,
    set_default_failure_recorder,
)
from observability.tracing import init_trace_context, trace_span


class FailureRecordUnitTest(unittest.TestCase):
    def test_recorder_sanitizes_truncates_and_fingerprints(self):
        sink = MemoryFailureSink()
        recorder = FailureRecorder(sink)
        record = FailureRecord(
            trace_id="trace-1",
            error_code="TOOL_EXCEPTION",
            message="failed key sk-abcdefghijklmnop " + "x" * 1500,
            stack_frames=[StackFrame(file="app.py", line=42, function="run")],
            attributes={"token": "Bearer abcdefghijklmnop"},
        )

        saved = recorder.record(record)

        self.assertNotIn("sk-abcdefghijklmnop", saved.message)
        self.assertIn("sk-***", saved.message)
        self.assertLessEqual(len(saved.message), 1000)
        self.assertEqual(saved.attributes["token"], "Bearer ***")
        self.assertEqual(len(saved.fingerprint), 16)
        self.assertEqual(sink.records, [saved])

    def test_fingerprint_normalizes_volatile_values(self):
        first = compute_fingerprint(
            error_code="TOOL_EXCEPTION",
            message="id 12345 trace abcdef1234567890",
            tool_name="t",
        )
        second = compute_fingerprint(
            error_code="TOOL_EXCEPTION",
            message="id 99999 trace 0123456789abcdef",
            tool_name="t",
        )
        with_frame = compute_fingerprint(
            error_code="TOOL_EXCEPTION",
            message="id 12345 trace abcdef1234567890",
            tool_name="t",
            stack_frames=[StackFrame(file="a.py", line=1, function="f")],
        )

        self.assertEqual(first, second)
        self.assertNotEqual(first, with_frame)

    def test_jsonl_sink_roundtrip_and_stderr_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "failures.jsonl"
            recorder = FailureRecorder(JsonlFailureSink(path))
            recorder.record(FailureRecord(
                error_code="E", message="hello sk-1234567890abcd"
            ))
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        data = json.loads(lines[0])
        self.assertEqual(data["error_code"], "E")
        self.assertEqual(data["message"], "hello sk-***")

        class BrokenSink:
            def write(self, record):
                raise OSError("disk full")

        recorder = FailureRecorder(BrokenSink())
        stderr = io.StringIO()
        with patch("sys.stderr", stderr):
            saved = recorder.record(FailureRecord(error_code="E", message="boom"))
        self.assertEqual(recorder.errors, 1)
        payload = json.loads(stderr.getvalue())
        self.assertTrue(payload["fallback"])
        self.assertEqual(payload["fingerprint"], saved.fingerprint)


class StackAndSandboxParseTest(unittest.TestCase):
    def test_exception_frames_are_relative_and_exclude_locals(self):
        root = Path(__file__).resolve().parents[1]

        def explode():
            secret = "sk-should-not-appear"
            raise ValueError(f"bad {secret}")

        try:
            explode()
        except ValueError as exc:
            frames = exception_stack_frames(exc, root=root)

        self.assertTrue(frames)
        self.assertEqual(frames[-1].function, "explode")
        self.assertEqual(frames[-1].file, "tests/test_failures.py")
        self.assertNotIn("sk-should-not-appear", frames[-1].model_dump_json())

    def test_parse_runtime_traceback_keeps_only_user_frames(self):
        output = (
            "Traceback (most recent call last):\n"
            '  File "<string>", line 1, in <module>\n'
            "    exec(...)\n"
            '  File "<sandbox>", line 3, in <module>\n'
            '  File "<sandbox>", line 2, in f\n'
            "ZeroDivisionError: division by zero\n"
        )
        code = "def f():\n    return 1/0\nf()"

        parsed = parse_sandbox_traceback(output, code)

        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.exception_type, "ZeroDivisionError")
        self.assertEqual(parsed.message, "division by zero")
        self.assertEqual(
            [(frame.file, frame.line, frame.function) for frame in parsed.frames],
            [("<sandbox>", 3, "<module>"), ("<sandbox>", 2, "f")],
        )
        self.assertEqual(parsed.failing_line_number, 2)
        self.assertEqual(parsed.failing_line, "    return 1/0")

    def test_parse_syntax_error_and_plain_output(self):
        output = (
            '  File "<sandbox>", line 2\n'
            "    x ===\n"
            "        ^\n"
            "SyntaxError: invalid syntax\n"
        )
        parsed = parse_sandbox_traceback(output, "x = 1\nx ===")
        self.assertEqual(parsed.exception_type, "SyntaxError")
        self.assertEqual(parsed.failing_line_number, 2)
        self.assertEqual(parsed.failing_line, "x ===")

        self.assertIsNone(parse_sandbox_traceback("container down", None))
        bare = parse_sandbox_traceback("ValueError: boom", None)
        self.assertEqual((bare.exception_type, bare.message), ("ValueError", "boom"))
        self.assertEqual(bare.frames, [])


class LoggingBridgeTest(unittest.IsolatedAsyncioTestCase):
    async def test_filter_and_formatter_bind_trace_and_mask_secrets(self):
        stream = io.StringIO()
        logger = logging.getLogger("test.failures.logging")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        handler = logging.StreamHandler(stream)
        handler.addFilter(TraceContextFilter())
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        init_trace_context("trace-abc")
        try:
            async with trace_span("tool", "demo.tool") as span:
                try:
                    raise RuntimeError("boom sk-abcdefghijklmnop")
                except RuntimeError:
                    logger.exception("tool failed sk-abcdefghijklmnop")
        finally:
            logger.removeHandler(handler)

        payload = json.loads(stream.getvalue().strip())
        self.assertEqual(payload["trace_id"], "trace-abc")
        self.assertEqual(payload["span_id"], span.span_id)
        self.assertEqual(payload["event"], "tool failed sk-***")
        self.assertIn("RuntimeError: boom sk-***", payload["exception"])


class HarnessFailureRecordingTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sink = MemoryFailureSink()
        self.recorder = FailureRecorder(self.sink)
        set_default_failure_recorder(self.recorder)
        self.addCleanup(set_default_failure_recorder, None)

    async def test_tool_exception_records_structured_failure(self):
        executor = FunctionToolExecutor()

        async def boom(arguments, context):
            raise ValueError("bad input sk-abcdefghijklmnop")

        executor.register(
            name="boom",
            description="boom",
            parameters={"type": "object", "properties": {}},
            handler=boom,
        )
        llm = ScriptedLLM(responses=[
            LLMResponse(content="", tool_calls=(
                ToolCall(id="c1", name="boom", arguments={"q": "x"}),
            )),
            LLMResponse(content="recovered"),
        ])

        result = await AgentHarness(llm=llm, tools=executor).run("trigger")

        self.assertEqual(result.status, "completed")
        self.assertEqual(len(self.sink.records), 1)
        record = self.sink.records[0]
        self.assertEqual((record.trace_id, record.run_id), (result.trace_id, result.run_id))
        self.assertEqual(record.stage, "tool")
        self.assertEqual(record.tool_name, "boom")
        self.assertEqual(record.error_code, "TOOL_EXCEPTION")
        self.assertEqual(record.exception_type, "ValueError")
        self.assertIn("sk-***", record.message)
        self.assertNotIn("sk-abcdefghijklmnop", record.message)
        self.assertTrue(record.stack_frames)
        self.assertEqual(record.stack_frames[-1].function, "boom")
        self.assertFalse(record.retryable)
        self.assertTrue(record.input_ref.startswith("sha256:"))
        self.assertEqual(len(record.fingerprint), 16)

    async def test_unknown_tool_and_timeout_are_recorded(self):
        llm = ScriptedLLM(responses=[
            LLMResponse(content="", tool_calls=(
                ToolCall(id="c1", name="missing", arguments={}),
            )),
            LLMResponse(content="done"),
        ])
        await AgentHarness(llm=llm).run("trigger")
        self.assertEqual(self.sink.records[0].error_code, "UNKNOWN_TOOL")
        self.assertIsNone(self.sink.records[0].exception_type)

        executor = FunctionToolExecutor()

        async def hang(arguments, context):
            await asyncio.Event().wait()

        executor.register(
            name="hang",
            description="hang",
            parameters={"type": "object", "properties": {}},
            handler=hang,
        )
        llm = ScriptedLLM(responses=[
            LLMResponse(content="", tool_calls=(
                ToolCall(id="c2", name="hang", arguments={}),
            )),
            LLMResponse(content="done"),
        ])
        await AgentHarness(
            llm=llm, tools=executor, limits=HarnessLimits(tool_timeout_sec=0.01)
        ).run("trigger")
        timeout = self.sink.records[-1]
        self.assertEqual(timeout.error_code, "TOOL_TIMEOUT")
        self.assertEqual(timeout.exception_type, "TimeoutError")
        self.assertTrue(timeout.retryable)

    async def test_sandbox_result_attributes_override_failure_fields(self):
        executor = FunctionToolExecutor()

        async def sandbox(arguments, context):
            return HarnessToolResult(
                content="沙箱以状态码 1 退出。\nZeroDivisionError: division by zero",
                is_error=True,
                exit_code=1,
                attributes={
                    "sandbox.status": "execution_failed",
                    "failure.stage": "sandbox",
                    "failure.error_code": "SANDBOX_EXECUTION_FAILED",
                    "failure.exception_type": "ZeroDivisionError",
                    "failure.message": "ZeroDivisionError: division by zero",
                    "failure.side_effect_state": "none",
                    "failure.stack_frames": [
                        {"file": "<sandbox>", "line": 2, "function": "<module>"},
                    ],
                },
            )

        executor.register(
            name="sandbox_python",
            description="sandbox",
            parameters={"type": "object", "properties": {}},
            handler=sandbox,
        )
        llm = ScriptedLLM(responses=[
            LLMResponse(content="", tool_calls=(
                ToolCall(id="s1", name="sandbox_python", arguments={"code": "1/0"}),
            )),
            LLMResponse(content="done"),
        ])
        await AgentHarness(llm=llm, tools=executor).run("trigger")

        record = self.sink.records[0]
        self.assertEqual(record.stage, "sandbox")
        self.assertEqual(record.error_code, "SANDBOX_EXECUTION_FAILED")
        self.assertEqual(record.exception_type, "ZeroDivisionError")
        self.assertEqual(record.message, "ZeroDivisionError: division by zero")
        self.assertEqual(record.side_effect_state, "none")
        self.assertEqual(
            [(f.file, f.line, f.function) for f in record.stack_frames],
            [("<sandbox>", 2, "<module>")],
        )

    async def test_llm_and_run_failures_are_recorded(self):
        class FailingLLM:
            async def complete(self, messages, **kwargs):
                raise RuntimeError("provider down")

        result = await AgentHarness(llm=FailingLLM()).run("hi")

        self.assertEqual(result.status, "failed")
        record = self.sink.records[0]
        self.assertEqual(record.stage, "llm")
        self.assertEqual(record.error_code, "LLM_CALL_FAILED")
        self.assertEqual(record.exception_type, "RuntimeError")
        self.assertIn("provider down", record.message)
        self.assertEqual(record.attributes["error.kind"], "fatal")
        self.assertTrue(record.stack_frames)

    async def test_mutating_main_tool_exception_marks_side_effect_uncertain(self):
        async def write(arguments, context):
            raise RuntimeError("disk failure")

        write_tool = FunctionTool(
            name="write",
            description="write",
            parameters={"type": "object", "properties": {}},
            handler=write,
            mutation=True,
        )

        class Provider:
            def __init__(self):
                self.calls = 0

            async def complete(self, messages, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return LLMResponse(content="", tool_calls=(
                        ToolCall(id="w1", name="write", arguments={}),
                    ))
                return LLMResponse(content="done")

        registry = AgentRegistry()
        tool_registry = ToolRegistry()
        tool_registry.register(write_tool)
        orchestrator = DirectOrchestrator(
            llm=Provider(),
            registry=registry,
            tool_registry=tool_registry,
            config=RuntimeConfig(),
            tracer=NoopTracer(),
            events=EventBus(),
            store=InMemoryArtifactStore(),
            state=SharedState(),
            main_tools=("write",),
        )

        await orchestrator.handle(UserRequest(
            text="write something",
            session_id="s-failure",
            principal=Principal(user_id="u", roles=frozenset({"developer"})),
        ))

        self.assertEqual(len(self.sink.records), 1)
        record = self.sink.records[0]
        self.assertEqual(record.tool_name, "write")
        self.assertEqual(record.error_code, "SIDE_EFFECT_UNCERTAIN")
        self.assertEqual(record.side_effect_state, "uncertain")
        self.assertEqual(record.stage, "tool")


if __name__ == "__main__":
    unittest.main()
