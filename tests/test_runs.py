"""Tests for the background run registry, persistence, and control inbox."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from muti_agent.agents import AgentRegistry
from muti_agent.core import (
    AgentDefinition,
    DispatchRequest,
    EventBus,
    FunctionTool,
    InMemoryArtifactStore,
    LLMResponse,
    Principal,
    RuntimeConfig,
    ScriptedLLM,
    SharedState,
    ToolCall,
    ToolRegistry,
    Usage,
)
from muti_agent.core.config import Limits
from muti_agent.runtime import (
    ChildAgentRunner,
    NoopTracer,
    RunControl,
    RunRegistry,
)


def _principal() -> Principal:
    return Principal(user_id="u-1", roles=frozenset({"developer"}))


def _agent() -> AgentDefinition:
    return AgentDefinition(
        name="scout",
        description="【何时调用】测试时调用。 【何时不调用】非测试时不要调用。",
        system_prompt="scout-agent 你是侦察子 Agent，只做侦察工作。",
        tools=("echo",),
    )


def _echo_tool() -> FunctionTool:
    async def handler(arguments, context):
        return f"echo:{arguments.get('q', '')}"

    return FunctionTool(
        name="echo",
        description="echo",
        parameters={
            "type": "object",
            "properties": {"q": {"type": "string"}},
        },
        handler=handler,
    )


def _runner(provider, *, config: RuntimeConfig | None = None) -> ChildAgentRunner:
    registry = AgentRegistry()
    registry.register(_agent())
    tools = ToolRegistry()
    tools.register(_echo_tool())
    return ChildAgentRunner(
        llm=provider,
        registry=registry,
        tool_registry=tools,
        config=config or RuntimeConfig(),
        tracer=NoopTracer(),
        events=EventBus(),
        store=InMemoryArtifactStore(),
        state=SharedState(),
    )


def _request() -> DispatchRequest:
    return DispatchRequest(
        agent="scout",
        task_objective="inspect",
        expected_output="text",
        trace_id="trace-runs",
        timeout_sec=2.0,
    )


class _SlowProvider:
    def __init__(self) -> None:
        self.entered = asyncio.Event()

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        self.entered.set()
        await asyncio.sleep(5)
        return LLMResponse(content="late")


class _GateProvider:
    """Block the first call until released, then finish after one tool round."""

    def __init__(self) -> None:
        self.calls: list[list] = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        self.calls.append(list(messages))
        if len(self.calls) == 1:
            self.entered.set()
            await self.release.wait()
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(id="c1", name="echo", arguments={"q": "probe"}),
                ),
            )
        return LLMResponse(content="done")


class RunRegistryTest(unittest.IsolatedAsyncioTestCase):
    async def test_launch_wait_and_status_persistence(self):
        provider = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="done", usage=Usage(input_tokens=1, output_tokens=1)
                )
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            registry = RunRegistry(_runner(provider), tmp)
            handle = await registry.launch(
                _request(), principal=_principal(), session_id="s-1"
            )
            state = await registry.wait(handle.run_id, timeout=1.0)
            self.assertEqual(state.status, "completed")
            self.assertTrue(state.result.is_success)

            run_dir = Path(tmp) / handle.run_id
            status = json.loads(
                (run_dir / "status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(status["run_id"], handle.run_id)
            self.assertEqual(status["status"], "completed")
            self.assertIsNotNone(status["result"])

            events = [
                json.loads(line)
                for line in (run_dir / "events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(events[0]["event"], "started")
            self.assertEqual(events[-1]["event"], "completed")
            await registry.close()

    async def test_stop_marks_run_stopped(self):
        provider = _SlowProvider()
        with tempfile.TemporaryDirectory() as tmp:
            registry = RunRegistry(_runner(provider), tmp)
            handle = await registry.launch(
                _request(), principal=_principal(), session_id="s-1"
            )
            await asyncio.wait_for(provider.entered.wait(), timeout=1.0)
            self.assertTrue(registry.stop(handle.run_id))
            state = await registry.wait(handle.run_id, timeout=1.0)
            self.assertEqual(state.status, "stopped")
            self.assertEqual(state.result.error_code, "RUN_STOPPED")
            self.assertEqual(state.result.child_status, "cancelled")
            self.assertEqual(registry.get(handle.run_id).status, "stopped")
            await registry.close()

    async def test_stop_file_from_other_process_cancels_inflight_llm(self):
        provider = _SlowProvider()
        with tempfile.TemporaryDirectory() as tmp:
            registry = RunRegistry(
                _runner(provider), tmp, stop_poll_interval_sec=0.02
            )
            handle = await registry.launch(
                _request(), principal=_principal(), session_id="s-1"
            )
            await asyncio.wait_for(provider.entered.wait(), timeout=1.0)

            started = asyncio.get_running_loop().time()
            RunControl(Path(tmp) / handle.run_id).request_stop(
                "operator stop from another process"
            )
            state = await registry.wait(handle.run_id, timeout=1.0)
            elapsed = asyncio.get_running_loop().time() - started

            self.assertEqual(state.status, "stopped")
            self.assertEqual(state.result.error_code, "RUN_STOPPED")
            self.assertLess(elapsed, 0.5)
            await registry.close()

    async def test_steer_is_injected_before_next_turn(self):
        provider = _GateProvider()
        with tempfile.TemporaryDirectory() as tmp:
            registry = RunRegistry(_runner(provider), tmp)
            handle = await registry.launch(
                _request(), principal=_principal(), session_id="s-1"
            )
            await asyncio.wait_for(provider.entered.wait(), timeout=1.0)
            self.assertTrue(registry.steer(handle.run_id, "use the new evidence"))
            provider.release.set()
            state = await registry.wait(handle.run_id, timeout=1.0)
            self.assertEqual(state.status, "completed")
            self.assertEqual(state.steer_count, 1)

            second_call = provider.calls[1]
            self.assertTrue(
                any(
                    message.role == "user"
                    and "[supervisor] use the new evidence" in message.content
                    for message in second_call
                )
            )
            await registry.close()

    async def test_resume_relaunches_with_follow_up_context(self):
        provider = ScriptedLLM(
            responses=[
                LLMResponse(content="first"),
                LLMResponse(content="second"),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            registry = RunRegistry(_runner(provider), tmp)
            handle = await registry.launch(
                _request(), principal=_principal(), session_id="s-1"
            )
            first = await registry.wait(handle.run_id, timeout=1.0)
            self.assertEqual(first.status, "completed")

            resumed = await registry.resume(handle.run_id, "复核失败分支")
            second = await registry.wait(resumed.run_id, timeout=1.0)
            self.assertNotEqual(second.run_id, first.run_id)
            self.assertEqual(second.status, "completed")
            self.assertEqual(second.parent_run_id, first.run_id)
            self.assertIn("后续指令：复核失败分支", second.request.context_summary)
            await registry.close()

    async def test_completion_callback_receives_state(self):
        seen: list[str] = []
        provider = ScriptedLLM(responses=[LLMResponse(content="done")])
        with tempfile.TemporaryDirectory() as tmp:
            registry = RunRegistry(
                _runner(provider), tmp, on_complete=lambda state: seen.append(state.status)
            )
            handle = await registry.launch(
                _request(), principal=_principal(), session_id="s-1"
            )
            await registry.wait(handle.run_id, timeout=1.0)
            self.assertEqual(seen, ["completed"])
            await registry.close()

    async def test_control_drains_in_order_and_only_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            control = RunControl(tmp)
            control.request_steer("a")
            control.request_steer("b")
            control.request_stop("bye")

            drained = control.drain()
            self.assertEqual([m.kind for m in drained], ["stop", "steer", "steer"])
            self.assertEqual([m.message for m in drained], ["bye", "a", "b"])
            self.assertEqual(control.drain(), ())
            self.assertEqual(control.pending(), 0)


if __name__ == "__main__":
    unittest.main()
