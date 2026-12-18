"""Tests for the generic AgentHarness loop and lifecycle."""

import asyncio
import unittest
from contextlib import asynccontextmanager

from muti_agent.core.events import EventBus
from muti_agent.core.llm import LLMResponse, ScriptedLLM
from muti_agent.core.models import (
    ChatMessage,
    Principal,
    ToolCall,
    Usage,
)
from muti_agent.core.state import SharedState
from muti_agent.core.storage import InMemoryArtifactStore
from muti_agent.core.tools import FunctionTool, ToolContext, ToolRegistry
from muti_agent.harness import (
    AgentHarness,
    BeforeLLM,
    BeforeLLMResult,
    FunctionToolExecutor,
    HarnessHooks,
    HarnessLimits,
    HarnessStop,
    HarnessToolResult,
    LLMFailure,
    ToolRegistryExecutor,
    TurnPatch,
    TurnSnapshot,
    compose_hooks,
)
from muti_agent.runtime import NoopTracer


def _echo_executor() -> FunctionToolExecutor:
    executor = FunctionToolExecutor()

    async def echo(arguments, context):
        return f"echo:{arguments.get('q', '')}"

    executor.register(
        name="echo",
        description="echo",
        parameters={
            "type": "object",
            "properties": {"q": {"type": "string"}},
        },
        handler=echo,
    )
    return executor


def _tool_call(call_id: str = "c1", name: str = "echo") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments={"q": "x"})


class HarnessLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_direct_answer_and_lifecycle_events(self):
        events = []
        llm = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="hello",
                    usage=Usage(input_tokens=3, output_tokens=2),
                )
            ]
        )
        harness = AgentHarness(
            llm=llm,
            system_prompt="system",
            event_sink=events.append,
        )
        result = await harness.run("hi")

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_message.content, "hello")
        self.assertEqual(result.turns, 1)
        self.assertEqual(
            [message.role for message in result.messages],
            ["system", "user", "assistant"],
        )
        self.assertEqual(result.usage.output_tokens, 2)
        types = [event.type for event in events]
        self.assertEqual(types[0], "agent_start")
        self.assertEqual(types[-1], "agent_end")
        self.assertIn("turn_start", types)
        self.assertIn("turn_end", types)
        self.assertEqual(events[-1].payload["status"], "completed")

    async def test_tool_call_then_final_answer(self):
        llm = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="", tool_calls=(_tool_call(),)
                ),
                LLMResponse(content="done"),
            ]
        )
        harness = AgentHarness(llm=llm, tools=_echo_executor())
        result = await harness.run("use echo")

        self.assertEqual(result.status, "completed")
        self.assertEqual(
            [message.role for message in result.messages],
            ["user", "assistant", "tool", "assistant"],
        )
        self.assertEqual(result.messages[2].content, "echo:x")
        self.assertEqual(result.tool_calls, 1)
        self.assertEqual(result.tool_errors, 0)
        self.assertEqual(result.turns, 2)

    async def test_unknown_tool_is_reported_to_the_model(self):
        llm = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(_tool_call(name="missing"),),
                ),
                LLMResponse(content="done"),
            ]
        )
        harness = AgentHarness(llm=llm)
        result = await harness.run("use missing")

        self.assertEqual(result.status, "completed")
        self.assertIn("未知工具", result.messages[2].content)
        self.assertEqual(result.tool_errors, 1)
        self.assertEqual(result.final_message.content, "done")

    async def test_tool_exception_becomes_an_error_result(self):
        executor = FunctionToolExecutor()

        async def boom(arguments, context):
            raise ValueError("bad input")

        executor.register(
            name="boom",
            description="always fails",
            parameters={"type": "object", "properties": {}},
            handler=boom,
        )
        llm = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(_tool_call(name="boom"),),
                ),
                LLMResponse(content="recovered"),
            ]
        )
        harness = AgentHarness(llm=llm, tools=executor)
        result = await harness.run("trigger boom")

        self.assertEqual(result.status, "completed")
        self.assertIn("执行失败", result.messages[2].content)
        self.assertEqual(result.tool_errors, 1)
        self.assertEqual(result.final_message.content, "recovered")

    async def test_max_turns_stops_repeated_tool_calls(self):
        llm = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="", tool_calls=(_tool_call(),)
                ),
                LLMResponse(
                    content="", tool_calls=(_tool_call("c2"),)
                ),
            ]
        )
        harness = AgentHarness(
            llm=llm,
            tools=_echo_executor(),
            limits=HarnessLimits(max_turns=2, max_tool_calls=10),
        )
        result = await harness.run("loop")

        self.assertEqual(result.status, "max_turns")
        self.assertEqual(result.turns, 2)
        self.assertEqual(result.tool_calls, 2)
        self.assertIn("最大轮次", result.error)

    async def test_tool_budget_exhaustion_marks_all_calls(self):
        llm = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        _tool_call("c1"),
                        _tool_call("c2"),
                    ),
                )
            ]
        )
        harness = AgentHarness(
            llm=llm,
            tools=_echo_executor(),
            limits=HarnessLimits(max_turns=3, max_tool_calls=1),
        )
        result = await harness.run("too many tools")

        self.assertEqual(result.status, "tool_budget_exhausted")
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(result.tool_errors, 2)
        tool_messages = [
            message
            for message in result.messages
            if message.role == "tool"
        ]
        self.assertEqual(len(tool_messages), 2)
        self.assertTrue(
            all("预算" in message.content for message in tool_messages)
        )

    async def test_steering_message_is_injected_before_next_turn(self):
        steering_seen = 0

        def steering():
            nonlocal steering_seen
            steering_seen += 1
            if steering_seen == 1:
                return [ChatMessage(role="user", content="steer")]
            return []

        llm = ScriptedLLM(
            responses=[
                LLMResponse(content="first"),
                LLMResponse(content="second"),
            ]
        )
        harness = AgentHarness(
            llm=llm,
            hooks=HarnessHooks(get_steering_messages=steering),
        )
        result = await harness.run("start")

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.turns, 2)
        self.assertIn(
            "steer",
            [message.content for message in result.messages],
        )
        self.assertEqual(result.final_message.content, "second")

    async def test_follow_up_message_runs_after_would_be_done(self):
        follow_up_seen = 0

        def follow_up():
            nonlocal follow_up_seen
            follow_up_seen += 1
            if follow_up_seen == 1:
                return [ChatMessage(role="user", content="follow-up")]
            return []

        llm = ScriptedLLM(
            responses=[
                LLMResponse(content="first"),
                LLMResponse(content="second"),
            ]
        )
        harness = AgentHarness(
            llm=llm,
            hooks=HarnessHooks(get_follow_up_messages=follow_up),
        )
        result = await harness.run("start")

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.turns, 2)
        self.assertEqual(result.final_message.content, "second")
        self.assertIn(
            "follow-up",
            [message.content for message in result.messages],
        )

    async def test_should_stop_after_turn(self):
        snapshots: list[TurnSnapshot] = []

        def stop(snapshot):
            snapshots.append(snapshot)
            return True

        llm = ScriptedLLM(
            responses=[
                LLMResponse(content="first"),
                LLMResponse(content="second"),
            ]
        )
        harness = AgentHarness(
            llm=llm,
            hooks=HarnessHooks(should_stop_after_turn=stop),
        )
        result = await harness.run("start")

        self.assertEqual(result.status, "stopped")
        self.assertEqual(result.turns, 1)
        self.assertEqual(result.final_message.content, "first")
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0].turn, 1)

    async def test_run_timeout_returns_partial_state(self):
        class SlowLLM:
            async def complete(
                self, messages, *, tools=(), model=None, temperature=0.0
            ):
                await asyncio.sleep(0.2)
                return LLMResponse(content="late")

        harness = AgentHarness(
            llm=SlowLLM(),
            limits=HarnessLimits(run_timeout_sec=0.01),
        )
        result = await harness.run("slow")

        self.assertEqual(result.status, "timeout")
        self.assertIn("时限", result.error)
        self.assertEqual(result.final_message, None)

    async def test_continue_requires_user_or_tool_tail(self):
        llm = ScriptedLLM(responses=[LLMResponse(content="continued")])
        harness = AgentHarness(llm=llm, system_prompt="system")
        result = await harness.continue_(
            [ChatMessage(role="user", content="hello")]
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_message.content, "continued")
        self.assertEqual(
            [message.role for message in result.messages],
            ["system", "user", "assistant"],
        )

        with self.assertRaises(ValueError):
            await AgentHarness(
                llm=ScriptedLLM(responses=[])
            ).continue_(
                [
                    ChatMessage(role="user", content="x"),
                    ChatMessage(role="assistant", content="y"),
                ]
            )

    async def test_prepare_next_turn_replaces_model_context_only(self):
        class RecordingLLM:
            def __init__(self, responses):
                self.responses = list(responses)
                self.calls = []

            async def complete(
                self, messages, *, tools=(), model=None, temperature=0.0
            ):
                self.calls.append(list(messages))
                return self.responses.pop(0)

        llm = RecordingLLM(
            [
                LLMResponse(
                    content="", tool_calls=(_tool_call(),)
                ),
                LLMResponse(content="done"),
            ]
        )
        patches = []

        def prepare(snapshot):
            patches.append(snapshot)
            if len(patches) == 1:
                return TurnPatch(
                    messages=(
                        ChatMessage(role="system", content="summary"),
                        ChatMessage(role="user", content="compacted"),
                    )
                )
            return None

        harness = AgentHarness(
            llm=llm,
            tools=_echo_executor(),
            hooks=HarnessHooks(prepare_next_turn=prepare),
        )
        result = await harness.run("start")

        self.assertEqual(result.status, "completed")
        self.assertEqual(
            [message.content for message in llm.calls[1]],
            ["summary", "compacted"],
        )
        self.assertIn(
            "echo:x",
            [message.content for message in result.messages],
        )
        self.assertIn(
            "echo:x",
            [message.content for message in patches[0].context_messages],
        )

    async def test_tool_registry_adapter_bridges_existing_tools(self):
        registry = ToolRegistry()

        async def echo(arguments, context):
            return f"registry:{arguments.get('q', '')}"

        registry.register(
            FunctionTool(
                name="echo",
                description="echo",
                parameters={
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
                handler=echo,
            )
        )

        def factory(context):
            return ToolContext(
                principal=Principal(
                    user_id="u-1", roles=frozenset({"developer"})
                ),
                session_id="s-1",
                trace_id=context.trace_id,
                span_id=None,
                depth=0,
                state=SharedState(),
                store=InMemoryArtifactStore(),
                events=EventBus(),
                tracer=NoopTracer(),
            )

        llm = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="", tool_calls=(_tool_call(),)
                ),
                LLMResponse(content="done"),
            ]
        )
        harness = AgentHarness(
            llm=llm,
            tools=ToolRegistryExecutor(
                registry, context_factory=factory
            ),
        )
        result = await harness.run("use registry")

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.messages[2].content, "registry:x")
        self.assertEqual(result.tool_errors, 0)

    async def test_tracer_receives_run_llm_and_tool_spans(self):
        class RecordingSpan:
            def __init__(self, name, attributes):
                self.name = name
                self.attributes = dict(attributes)
                self.status = "OK"
                self.error_message = None
                self.usage = Usage()
                self.span_id = name

            def set_attribute(self, key, value):
                self.attributes[key] = value

            def set_status(self, status, error_message=None):
                self.status = status
                self.error_message = error_message

            def add_event(self, name, **attributes):
                pass

            def add_usage(self, usage):
                self.usage = self.usage + usage

        class RecordingTracer:
            def __init__(self):
                self.spans = []

            def new_trace_id(self):
                return "trace-1"

            def span(
                self, name, *, trace_id, parent=None, **attributes
            ):
                span = RecordingSpan(name, attributes)
                self.spans.append(span)

                @asynccontextmanager
                async def cm():
                    yield span

                return cm()

        tracer = RecordingTracer()
        llm = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="", tool_calls=(_tool_call(),)
                ),
                LLMResponse(content="done"),
            ]
        )
        harness = AgentHarness(
            llm=llm,
            tools=_echo_executor(),
            tracer=tracer,
        )
        result = await harness.run("trace me")

        self.assertEqual(result.status, "completed")
        names = [span.name for span in tracer.spans]
        self.assertIn("harness.run", names)
        self.assertEqual(names.count("harness.llm"), 2)
        self.assertEqual(names.count("harness.tool"), 1)

        run_span = next(
            span for span in tracer.spans if span.name == "harness.run"
        )
        tool_span = next(
            span for span in tracer.spans if span.name == "harness.tool"
        )
        self.assertEqual(run_span.attributes["harness.status"], "completed")
        self.assertEqual(tool_span.status, "OK")
        self.assertEqual(tool_span.attributes["tool_name"], "echo")

    async def test_tool_outcome_metadata_is_propagated_to_message(self):
        executor = FunctionToolExecutor()

        async def bash(arguments, context):
            return HarnessToolResult(
                content="1 failed", is_error=True, exit_code=1
            )

        executor.register(
            name="bash",
            description="bash",
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string"}},
            },
            handler=bash,
        )
        llm = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="bash",
                            arguments={"command": "pytest -q"},
                        ),
                    ),
                ),
                LLMResponse(content="done"),
            ]
        )

        result = await AgentHarness(llm=llm, tools=executor).run("run tests")

        tool_message = next(
            message
            for message in result.messages
            if message.role == "tool"
        )
        self.assertTrue(tool_message.is_error)
        self.assertEqual(tool_message.exit_code, 1)

    async def test_parallel_tool_execution_preserves_call_order(self):
        executor = FunctionToolExecutor()

        async def echo(arguments, context):
            await asyncio.sleep(0.01)
            return HarnessToolResult(
                content=f"echo:{arguments.get('q', '')}"
            )

        executor.register(
            name="echo",
            description="echo",
            parameters={
                "type": "object",
                "properties": {"q": {"type": "string"}},
            },
            handler=echo,
        )
        llm = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(id="c1", name="echo", arguments={"q": "a"}),
                        ToolCall(id="c2", name="echo", arguments={"q": "b"}),
                    ),
                ),
                LLMResponse(content="done"),
            ]
        )
        harness = AgentHarness(
            llm=llm,
            tools=executor,
            tool_execution="parallel",
        )
        result = await harness.run("parallel")

        self.assertEqual(result.status, "completed")
        tool_messages = [
            message
            for message in result.messages
            if message.role == "tool"
        ]
        self.assertEqual(
            [message.content for message in tool_messages],
            ["echo:a", "echo:b"],
        )


class _RecordingLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def complete(
        self, messages, *, tools=(), model=None, temperature=0.0
    ):
        self.calls.append(list(messages))
        return self.responses.pop(0)


class LLMRecoveryHookTest(unittest.IsolatedAsyncioTestCase):
    def llm(self, *responses):
        calls = []
        queue = list(responses)

        def respond(messages, tools, model):
            calls.append(tuple(messages))
            result = queue.pop(0)
            if isinstance(result, BaseException):
                raise result
            return result

        return ScriptedLLM(responder=respond), calls

    async def test_recovery_retries_same_turn_and_preserves_transcript(self):
        llm, calls = self.llm(RuntimeError("context_length"), LLMResponse(content="done"))
        failures = []

        def recover(failure):
            failures.append(failure)
            return TurnPatch(messages=(ChatMessage(role="user", content="short"),))

        result = await AgentHarness(
            llm=llm, hooks=HarnessHooks(on_llm_error=recover),
            limits=HarnessLimits(max_turns=1),
        ).run("original")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.turns, 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][0].content, "short")
        self.assertEqual(result.messages[0].content, "original")
        self.assertIsInstance(failures[0], LLMFailure)
        self.assertEqual(failures[0].messages[0].content, "original")

    async def test_second_failure_is_not_retried_again(self):
        llm, calls = self.llm(RuntimeError("context_length"), RuntimeError("still too many tokens"))
        recovered = []

        def recover(failure):
            recovered.append(failure)
            return TurnPatch(messages=(ChatMessage(role="user", content="short"),))

        result = await AgentHarness(llm=llm, hooks=HarnessHooks(on_llm_error=recover)).run("long")
        self.assertEqual(result.status, "failed")
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(recovered), 1)
        self.assertIn("still too many tokens", result.error)

    async def test_no_recovery_or_hook_failure_does_not_retry(self):
        def broken(failure):
            raise ValueError("cannot compact")

        for recover in (None, lambda failure: None, broken):
            with self.subTest(recover=recover):
                llm, calls = self.llm(RuntimeError("context_length"))
                result = await AgentHarness(llm=llm, hooks=HarnessHooks(on_llm_error=recover)).run("long")
                self.assertEqual(result.status, "failed")
                self.assertEqual(len(calls), 1)

    async def test_composed_recovery_uses_first_successful_handler(self):
        llm, calls = self.llm(RuntimeError("context_length"), LLMResponse(content="done"))

        def first(failure):
            return TurnPatch(messages=(
                ChatMessage(role="system", content="additional rules"),
                ChatMessage(role="user", content="short"),
            ))

        async def second(failure):
            self.fail("后续策略不应覆盖首个恢复结果")

        hooks = compose_hooks(HarnessHooks(on_llm_error=first), HarnessHooks(on_llm_error=second))
        result = await AgentHarness(llm=llm, hooks=hooks).run("long")
        self.assertEqual(result.status, "completed")
        self.assertEqual([m.content for m in calls[1]], ["additional rules", "short"])

    async def test_composed_recovery_skips_handlers_without_patch(self):
        llm, calls = self.llm(RuntimeError("context_length"), LLMResponse(content="done"))
        hooks = compose_hooks(
            HarnessHooks(on_llm_error=lambda failure: None),
            HarnessHooks(on_llm_error=lambda failure: TurnPatch(
                messages=(ChatMessage(role="user", content="short"),),
            )),
        )
        result = await AgentHarness(llm=llm, hooks=hooks).run("long")
        self.assertEqual(result.status, "completed")
        self.assertEqual(calls[1][0].content, "short")

    async def test_cancel_during_recovery_is_propagated(self):
        llm, calls = self.llm(RuntimeError("context_length"))

        async def recover(failure):
            raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await AgentHarness(llm=llm, hooks=HarnessHooks(on_llm_error=recover)).run("long")
        self.assertEqual(len(calls), 1)

    async def test_cancel_event_during_recovery_prevents_retry(self):
        llm, calls = self.llm(RuntimeError("context_length"))
        event = asyncio.Event()

        def recover(failure):
            event.set()
            return TurnPatch(messages=(ChatMessage(role="user", content="short"),))

        result = await AgentHarness(
            llm=llm, hooks=HarnessHooks(on_llm_error=recover), cancel_event=event,
        ).run("long")
        self.assertEqual(result.status, "stopped")
        self.assertEqual(len(calls), 1)

    async def test_budget_guard_is_rechecked_before_retry(self):
        llm, calls = self.llm(RuntimeError("context_length"))
        checked = []

        def guard(context):
            checked.append(context)
            if len(checked) == 2:
                return HarnessStop(kind="usage_budget", status="failed", error="budget")

        def recover(failure):
            return TurnPatch(messages=(ChatMessage(role="user", content="short"),))

        result = await AgentHarness(
            llm=llm, hooks=HarnessHooks(on_llm_error=recover, before_llm=guard),
        ).run("long")
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.stop_kind, "usage_budget")
        self.assertEqual(len(calls), 1)


class HookExtensionTest(unittest.IsolatedAsyncioTestCase):
    async def test_compose_hooks_chains_transform_and_prepare(self):
        calls = []
        seen_second_prepare = []

        def transform_first(messages):
            calls.append("transform-first")
            return messages

        async def transform_second(messages):
            calls.append("transform-second")
            return messages

        def prepare_first(snapshot):
            return TurnPatch(
                messages=(
                    ChatMessage(role="system", content="rules"),
                    ChatMessage(role="user", content="p1"),
                )
            )

        async def prepare_second(snapshot):
            seen_second_prepare.append(
                [message.content for message in snapshot.context_messages]
            )
            return TurnPatch(
                messages=(
                    *snapshot.context_messages,
                    ChatMessage(role="user", content="p2"),
                )
            )

        llm = _RecordingLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=(_tool_call(),),
                ),
                LLMResponse(content="done"),
            ]
        )
        harness = AgentHarness(
            llm=llm,
            tools=_echo_executor(),
            hooks=compose_hooks(
                HarnessHooks(
                    transform_messages=transform_first,
                    prepare_next_turn=prepare_first,
                ),
                HarnessHooks(
                    transform_messages=transform_second,
                    prepare_next_turn=prepare_second,
                ),
            ),
        )
        result = await harness.run("start")

        self.assertEqual(result.status, "completed")
        self.assertEqual(
            calls,
            [
                "transform-first",
                "transform-second",
                "transform-first",
                "transform-second",
            ],
        )
        self.assertTrue(seen_second_prepare)
        self.assertEqual(seen_second_prepare[0], ["rules", "p1"])
        self.assertEqual(
            [message.content for message in llm.calls[1]],
            ["rules", "p1", "p2"],
        )

    async def test_before_llm_can_stop_without_calling_the_model(self):
        class NeverCalled:
            calls = 0

            async def complete(
                self, messages, *, tools=(), model=None, temperature=0.0
            ):
                NeverCalled.calls += 1
                raise AssertionError("LLM must not be called")

        def before_llm(context: BeforeLLM):
            return HarnessStop(
                kind="usage_budget",
                status="failed",
                error="budget exhausted",
                attributes={"qiagent.circuit_breaker": "usage_budget"},
            )

        result = await AgentHarness(
            llm=NeverCalled(),
            hooks=HarnessHooks(before_llm=before_llm),
        ).run("start")

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.stop_kind, "usage_budget")
        self.assertEqual(NeverCalled.calls, 0)

    async def test_before_llm_can_inject_messages(self):
        injected = {"done": False}

        def before_llm(context: BeforeLLM):
            if injected["done"]:
                return None
            injected["done"] = True
            return BeforeLLMResult(
                messages=(
                    ChatMessage(role="user", content="injected"),
                )
            )

        llm = _RecordingLLM([LLMResponse(content="done")])
        result = await AgentHarness(
            llm=llm,
            hooks=HarnessHooks(before_llm=before_llm),
        ).run("start")

        self.assertEqual(result.status, "completed")
        self.assertEqual(
            [message.content for message in llm.calls[0]],
            ["start", "injected"],
        )

    async def test_initial_usage_and_unlimited_tool_budget(self):
        llm = _RecordingLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=(_tool_call("c1"),),
                    usage=Usage(input_tokens=1),
                ),
                LLMResponse(
                    content="",
                    tool_calls=(_tool_call("c2"),),
                    usage=Usage(input_tokens=1),
                ),
                LLMResponse(
                    content="done", usage=Usage(input_tokens=1)
                ),
            ]
        )
        result = await AgentHarness(
            llm=llm,
            tools=_echo_executor(),
            limits=HarnessLimits(max_turns=5, max_tool_calls=None),
            initial_usage=Usage(input_tokens=7),
        ).run("start")

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(result.usage.input_tokens, 10)

    async def test_after_tool_result_hooks_compose(self):
        def annotate_a(call, result):
            return HarnessToolResult(
                content=result.content + "A",
                is_error=result.is_error,
                exit_code=result.exit_code,
                attributes=dict(result.attributes),
            )

        async def annotate_b(call, result):
            return HarnessToolResult(
                content=result.content + "B",
                is_error=result.is_error,
                attributes={**result.attributes, "hook": "b"},
            )

        llm = _RecordingLLM(
            [
                LLMResponse(
                    content="", tool_calls=(_tool_call(),)
                ),
                LLMResponse(content="done"),
            ]
        )
        harness = AgentHarness(
            llm=llm,
            tools=_echo_executor(),
            hooks=compose_hooks(
                HarnessHooks(after_tool_result=annotate_a),
                HarnessHooks(after_tool_result=annotate_b),
            ),
        )
        result = await harness.run("use echo")

        tool_message = next(
            message for message in result.messages if message.role == "tool"
        )
        self.assertEqual(tool_message.content, "echo:xAB")
        self.assertEqual(result.status, "completed")

    async def test_after_tool_result_failure_does_not_break_the_loop(self):
        def boom(call, result):
            raise RuntimeError("hook bug")

        llm = _RecordingLLM(
            [
                LLMResponse(
                    content="", tool_calls=(_tool_call(),)
                ),
                LLMResponse(content="done"),
            ]
        )
        harness = AgentHarness(
            llm=llm,
            tools=_echo_executor(),
            hooks=HarnessHooks(after_tool_result=boom),
        )
        with self.assertLogs("muti_agent.harness.loop", level="ERROR"):
            result = await harness.run("use echo")

        self.assertEqual(result.status, "completed")
        tool_message = next(
            message for message in result.messages if message.role == "tool"
        )
        self.assertEqual(tool_message.content, "echo:x")

    async def test_compose_hooks_stops_when_any_hook_stops(self):
        snapshots = []

        def keeps_going(snapshot: TurnSnapshot):
            snapshots.append("first")
            return False

        async def stops(snapshot: TurnSnapshot):
            snapshots.append("second")
            return True

        harness = AgentHarness(
            llm=_RecordingLLM(
                [
                    LLMResponse(content="first"),
                    LLMResponse(content="second"),
                ]
            ),
            hooks=compose_hooks(
                HarnessHooks(should_stop_after_turn=keeps_going),
                HarnessHooks(should_stop_after_turn=stops),
            ),
        )
        result = await harness.run("start")

        self.assertEqual(result.status, "stopped")
        self.assertEqual(result.turns, 1)
        self.assertEqual(snapshots, ["first", "second"])


if __name__ == "__main__":
    unittest.main()
