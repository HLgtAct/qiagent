"""Tests for the durable Session/Thread/Turn runtime."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from agent_memory.compaction import CompactionSettings
from agent_memory.provider import FauxProvider
from agent_memory.session import SessionStore

from muti_agent.core.llm import LLMResponse, ScriptedLLM
from muti_agent.core.models import ChatMessage, ToolCall, Usage
from muti_agent.harness import CompactionPolicy, FunctionToolExecutor
from muti_agent.harness.tools import HarnessToolContext
from muti_agent.session import (
    ClientCursor,
    DurableEventLog,
    DurableTurnRunner,
    InMemoryRepository,
    InMemorySnapshotStore,
    JsonFileRepository,
    JsonFileSnapshotStore,
    JsonlEventArchive,
    JournaledToolExecutor,
    LeaseManager,
    Reconciliation,
    ReplayGateway,
    StaleEpochError,
    ThreadBusyError,
    ThreadSnapshot,
    ThreadSnapshotter,
    TurnCheckpoint,
)
from muti_agent.session.locks import KeyLocks


class SimulatedCrash(BaseException):
    """A process-level crash that bypasses ordinary ``except Exception``."""


def _tool_call(call_id: str = "c1", name: str = "echo") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments={"q": "probe"})


def _echo_executor(calls: list) -> FunctionToolExecutor:
    executor = FunctionToolExecutor()

    async def echo(arguments, context):
        calls.append(dict(arguments))
        return f"echo:{arguments.get('q', '')}"

    executor.register(
        name="echo",
        description="echo",
        parameters={"type": "object", "properties": {"q": {"type": "string"}}},
        handler=echo,
    )
    return executor


def _send_executor(calls: list, *, crash: bool = True) -> FunctionToolExecutor:
    executor = FunctionToolExecutor()

    async def send(arguments, context):
        calls.append(dict(arguments))
        if crash:
            raise SimulatedCrash()
        return "sent"

    executor.register(
        name="send",
        description="non-idempotent email send",
        parameters={"type": "object", "properties": {"to": {"type": "string"}}},
        handler=send,
    )
    return executor


def _failing_executor(calls: list, *, timeout: bool = True) -> FunctionToolExecutor:
    executor = FunctionToolExecutor()

    async def send(arguments, context):
        calls.append(dict(arguments))
        if not timeout:
            raise RuntimeError("temporary tool failure")
        await asyncio.Event().wait()
        return "unreachable"

    executor.register(
        name="send",
        description="send that fails or exceeds the tool deadline",
        parameters={"type": "object", "properties": {}},
        handler=send,
    )
    return executor


class _CrashOnNthCall:
    def __init__(self, first: LLMResponse, *, crash_on: int = 2) -> None:
        self.first = first
        self.crash_on = crash_on
        self.calls = 0

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        self.calls += 1
        if self.calls >= self.crash_on:
            raise SimulatedCrash()
        return self.first


class _RecordingProvider:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[list] = []

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        self.calls.append(list(messages))
        return self.responses.pop(0)


class _AppliedReconciler:
    async def reconcile(self, intent):
        return Reconciliation(
            "applied",
            content="downstream confirmed the send",
            external_ref_id="mail-1",
        )


class _UnknownReconciler:
    async def reconcile(self, intent):
        return Reconciliation("unknown", note="no downstream ledger")


def _runner(
    provider,
    tools=None,
    *,
    repository=None,
    events=None,
    snapshots=None,
    owner: str = "worker-1",
    hot_limit: int = 2000,
    **kwargs,
) -> tuple[DurableTurnRunner, InMemoryRepository, DurableEventLog]:
    repository = repository or InMemoryRepository()
    events = events or DurableEventLog(hot_limit=hot_limit)
    snapshots = snapshots or InMemorySnapshotStore()
    kwargs.setdefault("lease_ttl_sec", 30.0)
    kwargs.setdefault("heartbeat_interval_sec", 0)
    runner = DurableTurnRunner(
        repository=repository,
        events=events,
        llm=provider,
        tools=tools,
        snapshots=snapshots,
        owner=owner,
        **kwargs,
    )
    return runner, repository, events


class HierarchyTest(unittest.IsolatedAsyncioTestCase):
    async def test_session_thread_turn_and_queue_policies(self):
        runner, repository, _ = _runner(
            ScriptedLLM(responses=[LLMResponse(content="unused")])
        )
        session = await runner.create_session(user_id="u-1")
        thread = await runner.create_thread(session.session_id)
        self.assertEqual(thread.session_id, session.session_id)

        first = await runner.submit(thread.thread_id, "first")
        with self.assertRaises(ThreadBusyError):
            await runner.submit(thread.thread_id, "nope", policy="reject")

        second = await runner.submit(thread.thread_id, "cancel it", policy="cancel")
        stored_first = await repository.load_turn(first.turn_id)
        self.assertEqual(stored_first.status, "cancelled")
        self.assertEqual(second.status, "queued")

        third = await runner.submit(thread.thread_id, "queued")
        turns = await repository.list_turns(thread.thread_id)
        self.assertEqual(
            [turn.status for turn in turns],
            ["cancelled", "queued", "queued"],
        )
        self.assertEqual(turns[-1].turn_id, third.turn_id)


class IntentLifecycleTest(unittest.IsolatedAsyncioTestCase):
    async def test_intent_is_committed_and_replayed_without_reexecution(self):
        calls: list = []
        provider = ScriptedLLM(
            responses=[
                LLMResponse(content="", tool_calls=(_tool_call(),)),
                LLMResponse(content="done"),
            ]
        )
        runner, repository, _ = _runner(provider, _echo_executor(calls))
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "use echo")
        outcome = await runner.run_turn(turn.turn_id)

        self.assertEqual(outcome.status, "completed")
        self.assertEqual(len(calls), 1)
        intent = await repository.load_intent(turn.turn_id, "c1")
        self.assertEqual(intent.status, "committed")
        self.assertEqual(intent.attempt_count, 1)
        self.assertTrue(intent.idempotency_key)

        stored = await repository.load_turn(turn.turn_id)
        executor = JournaledToolExecutor(
            _echo_executor(calls),
            runner.journal,
            thread_id=thread.thread_id,
            turn_id=turn.turn_id,
            epoch=stored.epoch,
        )
        context = HarnessToolContext(
            run_id="r1", trace_id="t1", turn=1, tool_call_id="c1"
        )
        replay = await executor.execute(_tool_call(), context)

        self.assertEqual(replay.content, "echo:probe")
        self.assertEqual(len(calls), 1)
        self.assertEqual(executor.flags.replayed_intents, 1)

    async def test_inflight_intent_is_matched_by_args_after_call_id_change(self):
        calls: list = []
        runner, repository, _ = _runner(
            ScriptedLLM(responses=[LLMResponse(content="unused")])
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "queued")

        intent = await runner.journal.plan(
            thread_id=thread.thread_id,
            turn_id=turn.turn_id,
            epoch=turn.epoch,
            tool_call_id="old-call",
            step_seq=1,
            tool_name="echo",
            arguments={"q": "probe"},
            side_effect_level="read_only",
        )
        await runner.journal.mark_dispatched(intent, turn.epoch)

        executor = JournaledToolExecutor(
            _echo_executor(calls),
            runner.journal,
            thread_id=thread.thread_id,
            turn_id=turn.turn_id,
            epoch=turn.epoch,
        )
        context = HarnessToolContext(
            run_id="r1", trace_id="t1", turn=1, tool_call_id="old-call"
        )
        # The restarted model emits a new tool_call_id with identical arguments.
        result = await executor.execute(
            ToolCall(id="new-call", name="echo", arguments={"q": "probe"}),
            context,
        )

        self.assertEqual(result.content, "echo:probe")
        self.assertEqual(len(calls), 1)
        stored = await repository.load_intent(turn.turn_id, "old-call")
        self.assertEqual(stored.status, "committed")
        self.assertEqual(stored.attempt_count, 2)


class IntentIsolationTest(unittest.IsolatedAsyncioTestCase):
    async def _executor(self, tools, **kwargs):
        runner, repository, _ = _runner(ScriptedLLM(responses=[]))
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "test intent isolation")
        executor = JournaledToolExecutor(
            tools, runner.journal, thread_id=thread.thread_id,
            turn_id=turn.turn_id, epoch=turn.epoch, **kwargs,
        )
        context = HarnessToolContext(run_id="r", trace_id="t", turn=1, tool_call_id="c1")
        return executor, repository, turn, context

    async def test_identical_new_calls_are_not_deduplicated(self):
        calls = []
        executor, repository, turn, context = await self._executor(
            _echo_executor(calls), match_terminal_by_args=True,
        )
        await executor.execute(_tool_call("c1"), context)
        await executor.execute(_tool_call("c2"), context)
        self.assertEqual(len(calls), 2)
        intents = await repository.list_intents(turn.turn_id)
        self.assertEqual([intent.tool_call_id for intent in intents], ["c1", "c2"])
        self.assertNotEqual(intents[0].idempotency_key, intents[1].idempotency_key)

    async def test_parallel_identical_calls_have_separate_intents(self):
        entered = asyncio.Event()
        release = asyncio.Event()
        tools = FunctionToolExecutor()
        keys = []

        async def echo(arguments, context):
            keys.append(context.metadata["qiagent.idempotency_key"])
            entered.set()
            await release.wait()
            return "ok"

        tools.register(name="echo", description="echo", parameters={}, handler=echo)
        executor, repository, turn, context = await self._executor(tools)
        first = asyncio.create_task(executor.execute(_tool_call("c1"), context))
        self.addAsyncCleanup(asyncio.gather, first, return_exceptions=True)
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            second = asyncio.create_task(executor.execute(_tool_call("c2"), context))
            release.set()
            await asyncio.gather(first, second)
        finally:
            release.set()
        self.assertEqual(len(set(keys)), 2)
        self.assertEqual(len(await repository.list_intents(turn.turn_id)), 2)

    async def test_recovery_intent_is_claimed_only_once(self):
        calls = []
        executor, repository, turn, context = await self._executor(
            _echo_executor(calls), match_terminal_by_args=True,
        )
        intent = await executor.journal.plan(
            thread_id=executor.thread_id, turn_id=turn.turn_id, epoch=turn.epoch,
            tool_call_id="old", step_seq=1, tool_name="echo",
            arguments={"q": "probe"}, side_effect_level="read_only",
        )
        await executor.journal.commit(intent, turn.epoch, "cached")
        replay = await executor.execute(_tool_call("new1"), context)
        again = await executor.execute(_tool_call("new1"), context)
        fresh = await executor.execute(_tool_call("new2"), context)
        self.assertEqual(replay.content, "cached")
        self.assertEqual(again.content, "cached")
        self.assertEqual(fresh.content, "echo:probe")
        self.assertEqual(len(calls), 1)

    async def test_reused_call_id_cannot_replay_another_request(self):
        calls = []
        executor, _, _, context = await self._executor(_echo_executor(calls))
        await executor.execute(_tool_call("c1"), context)
        with self.assertRaises(ValueError):
            await executor.execute(ToolCall("c1", "echo", {"q": "different"}), context)
        self.assertEqual(len(calls), 1)

    async def test_failed_write_retry_reconciles_and_persists_the_result(self):
        calls = []
        executor, repository, turn, context = await self._executor(
            _failing_executor(calls, timeout=False), match_terminal_by_args=True,
            side_effects={"send": "side_effect_write"}, reconciler=_AppliedReconciler(),
        )
        with self.assertRaises(RuntimeError):
            await executor.execute(ToolCall("c1", "send", {}), context)
        result = await executor.execute(ToolCall("c2", "send", {}), context)
        self.assertEqual(result.content, "downstream confirmed the send")
        self.assertEqual(len(calls), 1)
        intent = await repository.load_intent(turn.turn_id, "c1")
        self.assertEqual(intent.status, "reconciled")
        self.assertEqual(intent.external_ref_id, "mail-1")

    async def test_uncertain_write_blocks_different_write_arguments(self):
        calls = []
        executor, _, _, context = await self._executor(
            _failing_executor(calls, timeout=False), match_terminal_by_args=True,
            side_effects={"send": "side_effect_write"},
        )
        with self.assertRaises(RuntimeError):
            await executor.execute(ToolCall("c1", "send", {}), context)
        result = await executor.execute(ToolCall("c2", "send", {"to": "another"}), context)
        self.assertTrue(result.is_error)
        self.assertTrue(result.terminate)
        self.assertEqual(len(calls), 1)
        self.assertEqual(executor.flags.awaiting_human, ["c1"])

    async def test_cancellation_from_intent_observer_prevents_dispatch(self):
        calls = []
        cancel_event = asyncio.Event()

        async def emit(kind, payload):
            if kind == "tool.intent":
                cancel_event.set()

        executor, _, _, context = await self._executor(_echo_executor(calls), emit=emit)
        context = HarnessToolContext(
            run_id=context.run_id, trace_id=context.trace_id, turn=1,
            tool_call_id="c1", cancel_event=cancel_event,
        )
        result = await executor.execute(_tool_call(), context)
        self.assertTrue(result.is_error)
        self.assertEqual(calls, [])

    async def test_cancellation_during_reconciliation_prevents_retry(self):
        calls = []
        cancelled = False

        class CancelThenNotApplied:
            async def reconcile(self, intent):
                nonlocal cancelled
                cancelled = True
                return Reconciliation("not_applied")

        async def is_cancelled():
            return cancelled

        executor, _, turn, context = await self._executor(
            _echo_executor(calls), reconciler=CancelThenNotApplied(),
            is_cancelled=is_cancelled,
        )
        intent = await executor.journal.plan(
            thread_id=executor.thread_id, turn_id=turn.turn_id, epoch=turn.epoch,
            tool_call_id="old", step_seq=1, tool_name="echo",
            arguments={"q": "probe"}, side_effect_level="side_effect_write",
        )
        await executor.journal.mark_dispatched(intent, turn.epoch)
        result = await executor.execute(_tool_call("new"), context)
        self.assertTrue(result.is_error)
        self.assertTrue(result.terminate)
        self.assertEqual(calls, [])


class RecoveryTest(unittest.IsolatedAsyncioTestCase):
    async def test_dispatched_side_effect_is_reconciled_not_retried(self):
        sent: list = []
        crash_provider = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(id="c1", name="send", arguments={"to": "a@b"}),
                    ),
                ),
                LLMResponse(content="done"),
            ]
        )
        runner, repository, events = _runner(
            crash_provider,
            _send_executor(sent),
            side_effects={"send": "side_effect_write"},
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "send it")

        with self.assertRaises(SimulatedCrash):
            await runner.run_turn(turn.turn_id)

        stored = await repository.load_turn(turn.turn_id)
        self.assertEqual(stored.status, "running")
        intent = await repository.load_intent(turn.turn_id, "c1")
        self.assertEqual(intent.status, "dispatched")
        self.assertEqual(len(sent), 1)

        resumed_provider = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(id="c2", name="send", arguments={"to": "a@b"}),
                    ),
                ),
                LLMResponse(content="done"),
            ]
        )
        resumed, _, _ = _runner(
            resumed_provider,
            _send_executor(sent),
            repository=repository,
            events=events,
            owner="worker-2",
            side_effects={"send": "side_effect_write"},
            reconciler=_AppliedReconciler(),
        )
        outcome = await resumed.recover_turn(turn.turn_id)

        self.assertEqual(outcome.status, "completed")
        self.assertEqual(len(sent), 1)
        reconciled = await repository.load_intent(turn.turn_id, "c1")
        self.assertEqual(reconciled.status, "reconciled")
        self.assertEqual(reconciled.external_ref_id, "mail-1")

    async def test_unreconcilable_side_effect_waits_for_human(self):
        sent: list = []
        provider = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(id="c1", name="send", arguments={"to": "a@b"}),
                    ),
                )
            ]
        )
        runner, repository, events = _runner(
            provider,
            _send_executor(sent),
            side_effects={"send": "side_effect_write"},
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "send it")
        with self.assertRaises(SimulatedCrash):
            await runner.run_turn(turn.turn_id)

        resumed, _, _ = _runner(
            ScriptedLLM(
                responses=[
                    LLMResponse(
                        content="",
                        tool_calls=(
                            ToolCall(
                                id="c2",
                                name="send",
                                arguments={"to": "a@b"},
                            ),
                        ),
                    ),
                    LLMResponse(content="done"),
                ]
            ),
            _send_executor(sent),
            repository=repository,
            events=events,
            owner="worker-2",
            side_effects={"send": "side_effect_write"},
            reconciler=_UnknownReconciler(),
        )
        outcome = await resumed.recover_turn(turn.turn_id)

        self.assertEqual(outcome.status, "waiting_human")
        self.assertIsNotNone(outcome.turn.resume_token)
        self.assertEqual(len(sent), 1)
        intent = await repository.load_intent(turn.turn_id, "c1")
        self.assertEqual(intent.status, "uncertain")

        await resumed.resolve_intent(
            turn.turn_id, "c1", content="human confirmed the mail was sent"
        )
        final = await resumed.resume_turn(
            turn.turn_id, outcome.turn.resume_token
        )
        self.assertEqual(final.status, "completed")
        self.assertEqual(len(sent), 1)

    async def test_checkpoint_resume_does_not_repeat_completed_tool(self):
        calls: list = []
        crash_provider = _CrashOnNthCall(
            LLMResponse(content="", tool_calls=(_tool_call(),)), crash_on=2
        )
        runner, repository, events = _runner(
            crash_provider, _echo_executor(calls)
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "use echo")

        with self.assertRaises(SimulatedCrash):
            await runner.run_turn(turn.turn_id)

        checkpoint = await repository.load_checkpoint(turn.turn_id)
        self.assertIsNotNone(checkpoint)
        self.assertEqual(checkpoint.turn_index, 1)
        self.assertEqual(checkpoint.tool_calls, 1)
        self.assertEqual(len(calls), 1)

        resumed, _, _ = _runner(
            ScriptedLLM(responses=[LLMResponse(content="recovered")]),
            _echo_executor(calls),
            repository=repository,
            events=events,
            owner="worker-2",
        )
        outcome = await resumed.recover_turn(turn.turn_id)

        self.assertEqual(outcome.status, "completed")
        self.assertTrue(outcome.checkpoint_used)
        self.assertEqual(len(calls), 1)


class CompletionSafetyTest(unittest.IsolatedAsyncioTestCase):
    async def _checkpointed_write(self, *, status="uncertain", reconciler=None):
        sent: list = []
        provider = _RecordingProvider([LLMResponse(content="unexpected answer")])
        runner, repository, _ = _runner(
            provider,
            _send_executor(sent, crash=False),
            side_effects={"send": "side_effect_write"},
            reconciler=reconciler,
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "send it")
        call = ToolCall(id="c1", name="send", arguments={"to": "a@b"})
        intent = await runner.journal.plan(
            thread_id=thread.thread_id,
            turn_id=turn.turn_id,
            epoch=turn.epoch,
            tool_call_id=call.id,
            step_seq=1,
            tool_name=call.name,
            arguments=call.arguments,
            side_effect_level="side_effect_write",
        )
        if status != "planned":
            await runner.journal.mark_dispatched(intent, turn.epoch)
            if status == "uncertain":
                await runner.journal.mark_uncertain(intent, turn.epoch, "timeout")
            elif status == "failed":
                await runner.journal.mark_failed(intent, turn.epoch, "tool error")
            elif status == "committed":
                await runner.journal.commit(intent, turn.epoch, "sent")
            elif status == "reconciled":
                await runner.journal.reconcile(intent, turn.epoch, content="sent")
        await repository.save_checkpoint(
            TurnCheckpoint(
                checkpoint_id="cp-final",
                thread_id=thread.thread_id,
                turn_id=turn.turn_id,
                epoch=turn.epoch,
                turn_index=2,
                tool_calls=1,
                messages=[
                    ChatMessage(role="user", content="send it").to_dict(),
                    ChatMessage(role="assistant", content="", tool_calls=(call,)).to_dict(),
                    ChatMessage(
                        role="tool", content="timeout", tool_call_id=call.id,
                        name=call.name, is_error=True,
                    ).to_dict(),
                    ChatMessage(role="assistant", content="already sent").to_dict(),
                ],
            )
        )
        return runner, repository, provider, sent, turn

    async def test_tool_timeout_or_failure_then_final_answer_waits_for_evidence(self):
        for reconciler, timeout in (
            (None, True), (_UnknownReconciler(), True),
            (None, False), (_UnknownReconciler(), False),
        ):
            with self.subTest(reconciler=type(reconciler).__name__, timeout=timeout):
                sent: list = []
                provider = _RecordingProvider([
                    LLMResponse(tool_calls=(ToolCall(id="c1", name="send", arguments={}),)),
                    LLMResponse(content="already sent"),
                ])
                runner, repository, _ = _runner(
                    provider, _failing_executor(sent, timeout=timeout),
                    tool_timeout_sec=0.01,
                    side_effects={"send": "side_effect_write"}, reconciler=reconciler,
                )
                session = await runner.create_session()
                thread = await runner.create_thread(session.session_id)
                turn = await runner.submit(thread.thread_id, "send it")
                outcome = await runner.run_turn(turn.turn_id)

                self.assertEqual(outcome.result.status, "completed")
                self.assertEqual(len(provider.calls), 2)
                self.assertTrue(provider.calls[1][-1].is_error)
                self.assertEqual(outcome.status, "waiting_human")
                self.assertEqual(outcome.turn.awaiting_human, ["c1"])
                self.assertIsNotNone(outcome.turn.resume_token)
                self.assertIsNone(outcome.turn.ended_at)
                self.assertEqual(len(sent), 1)
                intent = await repository.load_intent(turn.turn_id, "c1")
                self.assertEqual(intent.status, "uncertain")
                checkpoint = await repository.load_checkpoint(turn.turn_id)
                self.assertEqual(checkpoint.messages[-1]["content"], "already sent")
                await runner.resolve_intent(turn.turn_id, "c1", content="confirmed sent")
                final = await runner.resume_turn(turn.turn_id, outcome.turn.resume_token)
                self.assertEqual(final.status, "completed")
                self.assertTrue(final.checkpoint_used)
                self.assertEqual(len(provider.calls), 2)
                self.assertEqual(len(sent), 1)
                checkpoint = await repository.load_checkpoint(turn.turn_id)
                self.assertEqual(checkpoint.messages[-2]["content"], "confirmed sent")

    async def test_final_checkpoint_with_unresolved_write_cannot_complete(self):
        for status in ("dispatched", "uncertain", "failed"):
            for reconciler in (None, _UnknownReconciler()):
                with self.subTest(status=status, reconciler=type(reconciler).__name__):
                    runner, repository, provider, sent, turn = await self._checkpointed_write(
                        status=status, reconciler=reconciler,
                    )
                    outcome = await runner.recover_turn(turn.turn_id)
                    self.assertEqual(outcome.status, "waiting_human")
                    self.assertTrue(outcome.checkpoint_used)
                    self.assertEqual(outcome.turn.awaiting_human, ["c1"])
                    self.assertIsNotNone(outcome.turn.resume_token)
                    self.assertEqual(provider.calls, [])
                    self.assertEqual(sent, [])
                    checkpoint = await repository.load_checkpoint(turn.turn_id)
                    self.assertEqual(checkpoint.messages[-1]["content"], "already sent")

    async def test_applied_timeout_can_complete_without_retry(self):
        sent: list = []
        provider = _RecordingProvider([
            LLMResponse(tool_calls=(ToolCall(id="c1", name="send", arguments={}),)),
            LLMResponse(content="already sent"),
        ])
        runner, repository, _ = _runner(
            provider, _failing_executor(sent), tool_timeout_sec=0.01,
            side_effects={"send": "side_effect_write"}, reconciler=_AppliedReconciler(),
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "send it")
        outcome = await runner.run_turn(turn.turn_id)
        self.assertEqual(outcome.status, "completed")
        self.assertEqual(len(sent), 1)
        intent = await repository.load_intent(turn.turn_id, "c1")
        self.assertEqual(intent.status, "reconciled")
        self.assertEqual(intent.external_ref_id, "mail-1")
        checkpoint = await repository.load_checkpoint(turn.turn_id)
        self.assertFalse(checkpoint.messages[-2]["is_error"])
        self.assertEqual(checkpoint.messages[-2]["content"], intent.result_content)

    async def test_applied_final_checkpoint_is_patched_with_current_epoch(self):
        runner, repository, provider, sent, turn = await self._checkpointed_write(
            reconciler=_AppliedReconciler(),
        )
        outcome = await runner.recover_turn(turn.turn_id)
        self.assertEqual(outcome.status, "completed")
        self.assertTrue(outcome.checkpoint_used)
        self.assertEqual(provider.calls, [])
        self.assertEqual(sent, [])
        checkpoint = await repository.load_checkpoint(turn.turn_id)
        self.assertEqual(checkpoint.epoch, outcome.turn.epoch)
        self.assertFalse(checkpoint.messages[-2]["is_error"])
        self.assertEqual(checkpoint.messages[-2]["content"], "downstream confirmed the send")

    async def test_terminal_writes_do_not_require_another_reconciliation(self):
        for status in ("committed", "reconciled"):
            with self.subTest(status=status):
                runner, _, provider, sent, turn = await self._checkpointed_write(status=status)
                outcome = await runner.recover_turn(turn.turn_id)
                self.assertEqual(outcome.status, "completed")
                self.assertEqual(provider.calls, [])
                self.assertEqual(sent, [])

    async def test_not_applied_final_checkpoint_enters_safe_retry(self):
        class NotApplied:
            async def reconcile(self, intent):
                return Reconciliation("not_applied")

        for status in ("uncertain", "planned"):
            with self.subTest(status=status):
                runner, repository, provider, sent, turn = await self._checkpointed_write(
                    status=status, reconciler=NotApplied(),
                )
                provider.responses = [
                    LLMResponse(tool_calls=(ToolCall(id="c2", name="send", arguments={"to": "a@b"}),)),
                    LLMResponse(content="sent after retry"),
                ]
                outcome = await runner.recover_turn(turn.turn_id)
                self.assertEqual(outcome.status, "completed")
                self.assertEqual(outcome.final_message.content, "sent after retry")
                self.assertEqual(len(sent), 1)
                self.assertFalse(any(message.content == "already sent" for message in provider.calls[0]))
                intent = await repository.load_intent(turn.turn_id, "c1")
                self.assertEqual(intent.status, "committed")
                self.assertEqual(intent.epoch, outcome.turn.epoch)
                self.assertEqual(intent.attempt_count, 1 if status == "planned" else 2)

    async def test_not_applied_timeout_cannot_succeed_on_final_text(self):
        class NotApplied:
            async def reconcile(self, intent):
                return Reconciliation("not_applied")

        sent: list = []
        provider = _RecordingProvider([
            LLMResponse(tool_calls=(ToolCall(id="c1", name="send", arguments={}),)),
            LLMResponse(content="already sent"),
        ])
        runner, repository, _ = _runner(
            provider, _failing_executor(sent), tool_timeout_sec=0.01,
            side_effects={"send": "side_effect_write"}, reconciler=NotApplied(),
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "send it")
        outcome = await runner.run_turn(turn.turn_id)
        self.assertEqual(outcome.status, "waiting_human")
        self.assertEqual(outcome.turn.awaiting_human, ["c1"])
        intent = await repository.load_intent(turn.turn_id, "c1")
        self.assertEqual(intent.status, "planned")
        runner.tools = _send_executor(sent, crash=False)
        provider.responses = [
            LLMResponse(tool_calls=(ToolCall(id="c2", name="send", arguments={}),)),
            LLMResponse(content="really sent"),
        ]
        final = await runner.resume_turn(turn.turn_id, outcome.turn.resume_token)
        self.assertEqual(final.status, "completed")
        self.assertEqual(final.final_message.content, "really sent")
        self.assertEqual(len(sent), 2)

    async def test_recoverable_safe_tool_errors_do_not_fail_the_turn(self):
        for level, timeout in (
            ("read_only", True), ("read_only", False),
            ("idempotent_write", True), ("idempotent_write", False),
        ):
            with self.subTest(level=level, timeout=timeout):
                calls: list = []
                provider = _RecordingProvider([
                    LLMResponse(tool_calls=(ToolCall(id="c1", name="send", arguments={}),)),
                    LLMResponse(content="recovered with other evidence"),
                ])
                runner, _, _ = _runner(
                    provider, _failing_executor(calls, timeout=timeout),
                    tool_timeout_sec=0.01, side_effects={"send": level},
                )
                session = await runner.create_session()
                thread = await runner.create_thread(session.session_id)
                turn = await runner.submit(thread.thread_id, "read it")
                outcome = await runner.run_turn(turn.turn_id)
                self.assertEqual(outcome.status, "completed")
                self.assertEqual(outcome.result.tool_errors, 1)
                self.assertIsNone(outcome.turn.resume_token)
                self.assertEqual(outcome.turn.awaiting_human, [])

    async def test_cancel_during_reconciliation_wins_over_waiting_human(self):
        runner, repository, provider, sent, turn = await self._checkpointed_write()

        class CancelThenUnknown:
            async def reconcile(self, intent):
                await runner.cancel(turn.turn_id, hard=False)
                return Reconciliation("unknown")

        runner.reconciler = CancelThenUnknown()
        outcome = await runner.recover_turn(turn.turn_id)
        self.assertEqual(outcome.status, "cancelled")
        self.assertIsNone(outcome.turn.resume_token)
        self.assertEqual(outcome.turn.awaiting_human, [])
        self.assertEqual(provider.calls, [])
        self.assertEqual(sent, [])
        stored = await repository.load_turn(turn.turn_id)
        self.assertEqual(stored.status, "cancelled")
        again = await runner.recover_turn(turn.turn_id)
        self.assertEqual(again.status, "cancelled")
        self.assertEqual(sent, [])

    async def test_cancel_wins_during_tool_retry_and_shielded_completion(self):
        for phase in ("tool_retry", "completion"):
            with self.subTest(phase=phase):
                sent: list = []
                responses = [LLMResponse(tool_calls=(
                    ToolCall(id="c1", name="send", arguments={}),
                ))]
                if phase == "tool_retry":
                    responses.append(LLMResponse(tool_calls=(
                        ToolCall(id="c2", name="send", arguments={}),
                    )))
                responses.append(LLMResponse(content="already sent"))
                provider = _RecordingProvider(responses)
                runner, repository, _ = _runner(
                    provider, _failing_executor(sent), tool_timeout_sec=0.01,
                    side_effects={"send": "side_effect_write"},
                )
                session = await runner.create_session()
                thread = await runner.create_thread(session.session_id)
                turn = await runner.submit(thread.thread_id, "send it")

                class CancelThenUnknown:
                    async def reconcile(self, intent):
                        await runner.cancel(turn.turn_id, hard=False)
                        return Reconciliation("unknown")

                runner.reconciler = CancelThenUnknown()
                outcome = await runner.run_turn(turn.turn_id)
                self.assertEqual(outcome.status, "cancelled")
                self.assertIsNone(outcome.turn.resume_token)
                self.assertEqual(outcome.turn.awaiting_human, [])
                self.assertEqual(len(provider.calls), 2)
                self.assertEqual(len(sent), 1)
                stored = await repository.load_turn(turn.turn_id)
                self.assertEqual(stored.status, "cancelled")
                intent = await repository.load_intent(turn.turn_id, "c1")
                self.assertEqual(intent.status, "uncertain")
                again = await runner.recover_turn(turn.turn_id)
                self.assertEqual(again.status, "cancelled")
                self.assertEqual(len(sent), 1)

    async def test_completion_reconciliation_respects_fencing(self):
        sent: list = []
        provider = _RecordingProvider([
            LLMResponse(tool_calls=(ToolCall(id="c1", name="send", arguments={}),)),
            LLMResponse(content="already sent"),
        ])
        runner, repository, _ = _runner(
            provider, _failing_executor(sent), tool_timeout_sec=0.01,
            side_effects={"send": "side_effect_write"},
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "send it")

        class StealThenApplied:
            async def reconcile(self, intent):
                def steal(current):
                    current.epoch += 1
                    current.lease_owner = "worker-2"
                    current.lease_expire_at = current.updated_at + 3600
                    return current

                await repository.update_turn(turn.turn_id, steal)
                return Reconciliation("applied", content="confirmed")

        runner.reconciler = StealThenApplied()
        outcome = await runner.run_turn(turn.turn_id)
        self.assertTrue(outcome.lease_lost)
        self.assertEqual(outcome.turn.lease_owner, "worker-2")
        self.assertEqual(outcome.turn.status, "running")
        intent = await repository.load_intent(turn.turn_id, "c1")
        self.assertEqual(intent.status, "uncertain")
        checkpoint = await repository.load_checkpoint(turn.turn_id)
        self.assertLess(checkpoint.epoch, outcome.turn.epoch)
        self.assertTrue(checkpoint.messages[-2]["is_error"])


class ControlTest(unittest.IsolatedAsyncioTestCase):
    async def test_pause_and_resume_from_checkpoint(self):
        refs: dict = {}
        executor = FunctionToolExecutor()

        async def approval(arguments, context):
            await refs["runner"].request_pause(refs["turn_id"], "needs approval")
            return "queued for approval"

        executor.register(
            name="approval",
            description="needs approval",
            parameters={"type": "object", "properties": {}},
            handler=approval,
        )
        provider = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(id="c1", name="approval", arguments={}),
                    ),
                ),
                LLMResponse(content="approved and done"),
            ]
        )
        runner, repository, _ = _runner(provider, executor)
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "ask")
        refs.update(runner=runner, turn_id=turn.turn_id)

        first = await runner.run_turn(turn.turn_id)
        self.assertEqual(first.status, "waiting_input")
        self.assertIsNotNone(first.turn.resume_token)
        checkpoint = await repository.load_checkpoint(turn.turn_id)
        self.assertEqual(checkpoint.turn_index, 1)

        final = await runner.resume_turn(
            turn.turn_id, first.turn.resume_token, input_text="approved"
        )
        self.assertEqual(final.status, "completed")
        self.assertEqual(final.final_message.content, "approved and done")

    async def test_pause_after_final_answer_honours_resume_input(self):
        refs: dict = {}

        class _PauseThenAnswer:
            def __init__(self) -> None:
                self.calls = 0

            async def complete(
                self, messages, *, tools=(), model=None, temperature=0.0
            ):
                self.calls += 1
                if self.calls == 1:
                    await refs["runner"].request_pause(
                        refs["turn_id"], "review draft"
                    )
                    return LLMResponse(content="draft answer")
                return LLMResponse(content="final after review")

        runner, repository, _ = _runner(_PauseThenAnswer())
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "draft it")
        refs.update(runner=runner, turn_id=turn.turn_id)

        first = await runner.run_turn(turn.turn_id)
        self.assertEqual(first.status, "waiting_input")
        checkpoint = await repository.load_checkpoint(turn.turn_id)
        self.assertEqual(checkpoint.messages[-1]["role"], "assistant")

        final = await runner.resume_turn(
            turn.turn_id, first.turn.resume_token, input_text="looks good"
        )
        self.assertEqual(final.status, "completed")
        self.assertEqual(final.final_message.content, "final after review")

    async def test_steer_is_injected_before_next_turn(self):
        refs: dict = {}
        executor = FunctionToolExecutor()

        async def echo(arguments, context):
            await refs["runner"].steer(refs["turn_id"], "focus on the new evidence")
            return "echo:ok"

        executor.register(
            name="echo",
            description="echo",
            parameters={"type": "object", "properties": {}},
            handler=echo,
        )
        provider = _RecordingProvider(
            [
                LLMResponse(
                    content="",
                    tool_calls=(ToolCall(id="c1", name="echo", arguments={}),),
                ),
                LLMResponse(content="done"),
            ]
        )
        runner, _, _ = _runner(provider, executor)
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "start")
        refs.update(runner=runner, turn_id=turn.turn_id)

        outcome = await runner.run_turn(turn.turn_id)

        self.assertEqual(outcome.status, "completed")
        self.assertTrue(
            any(
                message.role == "user"
                and message.content == "[steer] focus on the new evidence"
                for message in provider.calls[1]
            )
        )

    async def test_cancel_stops_at_turn_boundary(self):
        refs: dict = {}
        executor = FunctionToolExecutor()

        async def echo(arguments, context):
            await refs["runner"].cancel(refs["turn_id"])
            return "echo:ok"

        executor.register(
            name="echo",
            description="echo",
            parameters={"type": "object", "properties": {}},
            handler=echo,
        )
        provider = _RecordingProvider(
            [
                LLMResponse(
                    content="",
                    tool_calls=(ToolCall(id="c1", name="echo", arguments={}),),
                ),
                LLMResponse(content="should not be reached"),
            ]
        )
        runner, repository, _ = _runner(provider, executor)
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "start")
        refs.update(runner=runner, turn_id=turn.turn_id)

        outcome = await runner.run_turn(turn.turn_id)

        self.assertEqual(outcome.status, "cancelled")
        self.assertEqual(len(provider.calls), 1)
        stored = await repository.load_turn(turn.turn_id)
        self.assertEqual(stored.status, "cancelled")


class CancelReclamationTest(unittest.IsolatedAsyncioTestCase):
    async def test_watcher_hard_cancels_turn_on_cross_process_cancel(self):
        provider = _BlockingProvider()
        runner, repository, _ = _runner(
            provider, cancel_poll_interval_sec=0.02
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "long task")
        task = asyncio.create_task(runner.run_turn(turn.turn_id))
        await asyncio.wait_for(provider.entered.wait(), timeout=1.0)

        started = asyncio.get_running_loop().time()
        await repository.update_turn(
            turn.turn_id,
            lambda current: _set_cancel_requested(current),
        )
        outcome = await asyncio.wait_for(task, timeout=1.0)
        elapsed = asyncio.get_running_loop().time() - started

        self.assertEqual(outcome.status, "cancelled")
        self.assertLess(elapsed, 0.5)
        stored = await repository.load_turn(turn.turn_id)
        self.assertEqual(stored.status, "cancelled")

    async def test_cancel_before_tool_dispatch_skips_side_effect(self):
        calls: list = []
        executor = _echo_executor(calls)
        provider = _CancelBeforeToolProvider()
        runner, repository, _ = _runner(
            provider, executor, cancel_poll_interval_sec=0.02
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "use echo")

        async def request_cancel() -> None:
            await repository.update_turn(
                turn.turn_id,
                lambda current: _set_cancel_requested(current),
            )

        provider.on_call = request_cancel
        outcome = await runner.run_turn(turn.turn_id)

        self.assertEqual(outcome.status, "cancelled")
        self.assertEqual(calls, [])
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(await repository.list_intents(turn.turn_id), [])

    async def test_cancelled_inflight_tool_marks_intent_uncertain(self):
        observed: dict = {}
        entered = asyncio.Event()
        executor = FunctionToolExecutor()

        async def slow(arguments, context):
            observed["has_event"] = context.cancel_event is not None
            entered.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                observed["event_set"] = bool(
                    context.cancel_event is not None
                    and context.cancel_event.is_set()
                )
                raise
            return "late"

        executor.register(
            name="slow",
            description="slow",
            parameters={"type": "object", "properties": {}},
            handler=slow,
        )
        provider = ScriptedLLM(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(id="c1", name="slow", arguments={}),
                    ),
                ),
            ]
        )
        runner, repository, _ = _runner(
            provider, executor, cancel_poll_interval_sec=0.02,
            side_effects={"slow": "side_effect_write"},
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "run slow tool")
        task = asyncio.create_task(runner.run_turn(turn.turn_id))
        await asyncio.wait_for(entered.wait(), timeout=1.0)

        started = asyncio.get_running_loop().time()
        self.assertTrue(await runner.cancel(turn.turn_id, hard=False))
        outcome = await asyncio.wait_for(task, timeout=1.0)
        elapsed = asyncio.get_running_loop().time() - started

        self.assertEqual(outcome.status, "cancelled")
        self.assertLess(elapsed, 0.5)
        self.assertTrue(observed.get("has_event"))
        self.assertTrue(observed.get("event_set"))
        intent = await repository.load_intent(turn.turn_id, "c1")
        self.assertEqual(intent.status, "uncertain")

    async def test_lease_loss_cancels_local_turn_task(self):
        provider = _BlockingProvider()
        runner, repository, _ = _runner(
            provider,
            lease_ttl_sec=0.05,
            heartbeat_interval_sec=0.02,
            cancel_poll_interval_sec=10.0,
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "long task")
        task = asyncio.create_task(runner.run_turn(turn.turn_id))
        await asyncio.wait_for(provider.entered.wait(), timeout=1.0)

        started = asyncio.get_running_loop().time()

        def steal(current):
            current.epoch += 1
            current.lease_owner = "worker-2"
            current.lease_expire_at = current.updated_at + 3600
            return current

        await repository.update_turn(turn.turn_id, steal)
        outcome = await asyncio.wait_for(task, timeout=1.0)
        elapsed = asyncio.get_running_loop().time() - started

        self.assertTrue(outcome.lease_lost)
        self.assertLess(elapsed, 0.5)
        stored = await repository.load_turn(turn.turn_id)
        self.assertEqual(stored.lease_owner, "worker-2")


def _set_cancel_requested(turn):
    turn.cancel_requested = True
    return turn


class _BlockingProvider:
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.calls = 0

    async def complete(
        self, messages, *, tools=(), model=None, temperature=0.0
    ):
        self.calls += 1
        self.entered.set()
        await asyncio.sleep(10)
        return LLMResponse(content="late")


class _CancelBeforeToolProvider:
    def __init__(self) -> None:
        self.calls: list[list] = []
        self.on_call = None

    async def complete(
        self, messages, *, tools=(), model=None, temperature=0.0
    ):
        self.calls.append(list(messages))
        if self.on_call is not None:
            await self.on_call()
        return LLMResponse(
            content="",
            tool_calls=(ToolCall(id="c1", name="echo", arguments={"q": "x"}),),
        )


class LeaseTest(unittest.IsolatedAsyncioTestCase):
    async def test_fencing_token_rejects_the_old_owner(self):
        runner, repository, _ = _runner(
            ScriptedLLM(responses=[LLMResponse(content="unused")])
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "queued")

        leases = LeaseManager(repository)
        first = await leases.acquire(turn.turn_id, "worker-a", ttl_sec=0)
        self.assertEqual(first.epoch, 1)
        second = await leases.acquire(turn.turn_id, "worker-b", ttl_sec=30)
        self.assertEqual(second.epoch, 2)

        with self.assertRaises(StaleEpochError):
            await leases.renew(first, ttl_sec=30)
        with self.assertRaises(StaleEpochError):
            await repository.update_turn(
                turn.turn_id, lambda current: current, expected_epoch=1
            )

        await leases.release(first)
        stored = await repository.load_turn(turn.turn_id)
        self.assertEqual(stored.lease_owner, "worker-b")
        self.assertEqual(stored.epoch, 2)


class ReplayTest(unittest.IsolatedAsyncioTestCase):
    async def test_cursor_increments_and_snapshot_fallback(self):
        calls: list = []
        provider = ScriptedLLM(
            responses=[
                LLMResponse(content="", tool_calls=(_tool_call(),)),
                LLMResponse(content="answer"),
            ]
        )
        runner, _, events = _runner(
            provider, _echo_executor(calls), hot_limit=5
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "use echo")
        outcome = await runner.run_turn(turn.turn_id)
        self.assertEqual(outcome.status, "completed")

        latest = await events.latest_seq(thread.thread_id)
        self.assertGreaterEqual(latest, 6)

        from_zero = await runner.replay(thread.thread_id, 0)
        self.assertEqual(from_zero.mode, "snapshot")
        self.assertEqual(from_zero.snapshot_seq, latest)
        self.assertEqual(from_zero.frames[0].type, "snapshot.sync")
        self.assertEqual(
            from_zero.frames[0].payload["state"]["thread"]["thread_id"],
            thread.thread_id,
        )

        incremental = await runner.replay(thread.thread_id, latest - 1)
        self.assertEqual(incremental.mode, "incremental")
        self.assertEqual(len(incremental.frames), 1)
        self.assertEqual(incremental.frames[0].seq, latest)

        gap = await runner.replay(thread.thread_id, 1)
        self.assertEqual(gap.mode, "snapshot")
        self.assertTrue(gap.truncated)

        cursor = ClientCursor()
        accepted = cursor.accept(from_zero.frames)
        self.assertTrue(accepted)
        self.assertEqual(cursor.applied_seq, latest)
        self.assertEqual(cursor.accept(from_zero.frames), [])

    async def test_snapshot_fallback_fills_hot_gap_from_cold_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = DurableEventLog(
                hot_limit=3, archive=JsonlEventArchive(tmp)
            )
            snapshots = InMemorySnapshotStore()
            for index in range(10):
                await events.append(
                    "th-archive", "tick", {"index": index}
                )
            await snapshots.save(
                ThreadSnapshot(
                    snapshot_id="snap",
                    thread_id="th-archive",
                    seq=3,
                    state={"restored": True},
                )
            )
            gateway = ReplayGateway(events, snapshots)

            result = await gateway.replay("th-archive", 0)

            self.assertEqual(result.mode, "snapshot")
            self.assertEqual(result.frames[0].type, "snapshot.sync")
            self.assertEqual(
                [frame.seq for frame in result.frames],
                list(range(3, 11)),
            )

    async def test_truncated_replay_without_snapshot_uses_cold_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = DurableEventLog(
                hot_limit=3, archive=JsonlEventArchive(tmp)
            )
            for index in range(10):
                await events.append(
                    "th-archive-2", "tick", {"index": index}
                )
            gateway = ReplayGateway(events, InMemorySnapshotStore())

            result = await gateway.replay("th-archive-2", 1)

            self.assertEqual(result.mode, "truncated")
            self.assertTrue(result.truncated)
            self.assertEqual(
                [frame.seq for frame in result.frames],
                list(range(2, 11)),
            )

    async def test_truncated_replay_without_archive_keeps_hot_window(self):
        events = DurableEventLog(hot_limit=3)
        for index in range(10):
            await events.append("th-no-archive", "tick", {"index": index})
        gateway = ReplayGateway(events, InMemorySnapshotStore())

        result = await gateway.replay("th-no-archive", 1)

        self.assertEqual(result.mode, "truncated")
        self.assertTrue(result.truncated)
        self.assertEqual(
            [frame.seq for frame in result.frames], [8, 9, 10]
        )

    async def test_follow_replays_then_tails_new_events(self):
        events = DurableEventLog(hot_limit=10)
        gateway = ReplayGateway(events, InMemorySnapshotStore())
        await events.append("th-follow", "first", {"index": 1})

        stream = gateway.follow("th-follow", 0, poll_interval=0.001)
        try:
            first = await anext(stream)
            self.assertEqual(first.seq, 1)
            self.assertEqual(first.type, "first")

            await events.append("th-follow", "second", {"index": 2})
            second = await anext(stream)
            self.assertEqual(second.seq, 2)
            self.assertEqual(second.type, "second")
        finally:
            await stream.aclose()

    async def test_follow_streams_sse_with_event_ids(self):
        events = DurableEventLog(hot_limit=10)
        gateway = ReplayGateway(events, InMemorySnapshotStore())
        await events.append("th-sse", "tick", {"index": 1})

        stream = gateway.stream_sse("th-sse", 0, poll_interval=0.001)
        try:
            chunk = await anext(stream)
            self.assertIn("id: 1\n", chunk)
            self.assertIn("event: tick\n", chunk)
        finally:
            await stream.aclose()

    async def test_follow_resyncs_from_archive_after_hot_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = DurableEventLog(
                hot_limit=3, archive=JsonlEventArchive(tmp)
            )
            gateway = ReplayGateway(events, InMemorySnapshotStore())
            await events.append("th-follow-gap", "tick", {"index": 0})

            stream = gateway.follow(
                "th-follow-gap", 0, poll_interval=0.001
            )
            try:
                first = await anext(stream)
                self.assertEqual(first.seq, 1)

                for index in range(1, 10):
                    await events.append(
                        "th-follow-gap", "tick", {"index": index}
                    )
                seqs = [first.seq]
                for _ in range(9):
                    seqs.append((await anext(stream)).seq)
                self.assertEqual(seqs, list(range(1, 11)))
            finally:
                await stream.aclose()

    async def test_resume_accepts_last_event_id_and_cursor(self):
        events = DurableEventLog(hot_limit=10)
        gateway = ReplayGateway(events, InMemorySnapshotStore())
        for index in range(3):
            await events.append("th-resume", "tick", {"index": index})

        from_header = await gateway.resume("th-resume", "2")
        self.assertEqual(from_header.mode, "incremental")
        self.assertEqual(
            [frame.seq for frame in from_header.frames], [3]
        )

        from_query = await gateway.resume("th-resume", "", 1)
        self.assertEqual(
            [frame.seq for frame in from_query.frames], [2, 3]
        )


class SnapshotMaintenanceTest(unittest.IsolatedAsyncioTestCase):
    async def test_missing_snapshot_is_captured_without_force(self):
        events = DurableEventLog(hot_limit=10)
        snapshots = InMemorySnapshotStore(keep_latest=None)
        snapshotter = ThreadSnapshotter(
            InMemoryRepository(), events, snapshots, every_n_events=50
        )
        await events.append("th-missing", "tick", {"index": 1})

        snapshot = await snapshotter.maybe_capture("th-missing")

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.seq, 1)

    async def test_pressure_captures_snapshot_older_than_hot_window(self):
        events = DurableEventLog(hot_limit=3)
        snapshots = InMemorySnapshotStore(keep_latest=None)
        snapshotter = ThreadSnapshotter(
            InMemoryRepository(), events, snapshots, every_n_events=100
        )
        for _ in range(2):
            await events.append("th-pressure", "tick", {})
        await snapshots.save(
            ThreadSnapshot(
                snapshot_id="snap-old",
                thread_id="th-pressure",
                seq=1,
                state={},
            )
        )
        for _ in range(3):
            await events.append("th-pressure", "tick", {})

        self.assertTrue(await events.has_gap("th-pressure", 1))
        snapshot = await snapshotter.maybe_capture("th-pressure")

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.seq, 5)

    async def test_snapshot_stores_keep_only_the_latest_entries(self):
        memory = InMemorySnapshotStore(keep_latest=2)
        for seq in range(1, 6):
            await memory.save(
                ThreadSnapshot(
                    snapshot_id=f"mem-{seq}",
                    thread_id="th-mem",
                    seq=seq,
                    state={},
                )
            )
        self.assertIsNone(await memory.get("th-mem", 1))
        self.assertIsNone(await memory.get("th-mem", 3))
        self.assertIsNotNone(await memory.get("th-mem", 4))
        self.assertEqual((await memory.latest("th-mem")).seq, 5)

        with tempfile.TemporaryDirectory() as tmp:
            files = JsonFileSnapshotStore(tmp, keep_latest=2)
            for seq in range(1, 6):
                await files.save(
                    ThreadSnapshot(
                        snapshot_id=f"file-{seq}",
                        thread_id="th-file",
                        seq=seq,
                        state={},
                    )
                )
            directory = (
                Path(tmp) / "threads" / "th-file" / "snapshots"
            )
            self.assertEqual(
                sorted(path.name for path in directory.glob("*.json")),
                ["000000000004.json", "000000000005.json"],
            )


class FilePersistenceTest(unittest.IsolatedAsyncioTestCase):
    async def test_json_store_roundtrip_and_replay(self):
        calls: list = []
        provider = ScriptedLLM(
            responses=[
                LLMResponse(content="", tool_calls=(_tool_call(),)),
                LLMResponse(content="persisted"),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            locks = KeyLocks()
            repository = JsonFileRepository(root, locks=locks)
            events = DurableEventLog(
                hot_limit=100,
                archive=JsonlEventArchive(root),
                locks=locks,
            )
            snapshots = JsonFileSnapshotStore(root, locks=locks)
            runner, _, _ = _runner(
                provider,
                _echo_executor(calls),
                repository=repository,
                events=events,
                snapshots=snapshots,
            )
            session = await runner.create_session(user_id="u-file")
            thread = await runner.create_thread(session.session_id)
            turn = await runner.submit(thread.thread_id, "use echo")
            outcome = await runner.run_turn(turn.turn_id)
            self.assertEqual(outcome.status, "completed")

            reopened_repo = JsonFileRepository(root, locks=KeyLocks())
            reopened_events = DurableEventLog(
                hot_limit=100,
                archive=JsonlEventArchive(root),
                locks=KeyLocks(),
            )
            reopened_snapshots = JsonFileSnapshotStore(
                root, locks=KeyLocks()
            )
            reopened = DurableTurnRunner(
                repository=reopened_repo,
                events=reopened_events,
                llm=ScriptedLLM(responses=[LLMResponse(content="unused")]),
                tools=_echo_executor(calls),
                snapshots=reopened_snapshots,
                owner="worker-reopen",
                lease_ttl_sec=30.0,
                heartbeat_interval_sec=0,
            )

            self.assertIsNotNone(
                await reopened_repo.load_session(session.session_id)
            )
            self.assertIsNotNone(
                await reopened_repo.load_thread(thread.thread_id)
            )
            restored_turn = await reopened_repo.load_turn(turn.turn_id)
            self.assertEqual(restored_turn.status, "completed")
            self.assertTrue(
                await reopened_repo.list_items(thread.thread_id)
            )
            intents = await reopened_repo.list_intents(turn.turn_id)
            self.assertEqual(intents[0].status, "committed")
            checkpoint = await reopened_repo.load_checkpoint(turn.turn_id)
            self.assertIsNotNone(checkpoint)

            replay = await reopened.replay(thread.thread_id, 0)
            self.assertEqual(replay.mode, "snapshot")
            self.assertGreater(replay.last_seq, 0)

    async def test_large_item_does_not_reset_the_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            repository = JsonFileRepository(tmp)
            first = await repository.append_item(
                "th-big", "tn-big", "message", {"blob": "x" * 20000}
            )
            reopened = JsonFileRepository(tmp)
            second = await reopened.append_item(
                "th-big", "tn-big", "message", {"blob": "y" * 20000}
            )
            self.assertEqual(first.seq, 1)
            self.assertEqual(second.seq, 2)


class ThreadContextTest(unittest.IsolatedAsyncioTestCase):
    async def test_next_turn_reuses_thread_history(self):
        provider = _RecordingProvider(
            [LLMResponse(content="hi"), LLMResponse(content="again")]
        )
        runner, _, _ = _runner(provider)
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        first = await runner.submit(thread.thread_id, "hello")
        second = await runner.submit(thread.thread_id, "again")

        self.assertEqual((await runner.run_turn(first.turn_id)).status, "completed")
        self.assertEqual((await runner.run_turn(second.turn_id)).status, "completed")

        second_call = provider.calls[1]
        contents = [message.content for message in second_call]
        self.assertIn("hello", contents)
        self.assertIn("hi", contents)
        self.assertIn("again", contents)


class CheckpointStateTest(unittest.IsolatedAsyncioTestCase):
    async def test_checkpoint_records_cumulative_usage(self):
        runner, repository, _ = _runner(
            ScriptedLLM(
                responses=[
                    LLMResponse(
                        content="done",
                        usage=Usage(input_tokens=4, output_tokens=2),
                    )
                ]
            )
        )
        session = await runner.create_session()
        thread = await runner.create_thread(session.session_id)
        turn = await runner.submit(thread.thread_id, "hello")
        outcome = await runner.run_turn(turn.turn_id)

        self.assertEqual(outcome.status, "completed")
        checkpoint = await repository.load_checkpoint(turn.turn_id)
        self.assertEqual(checkpoint.usage["input_tokens"], 4)
        self.assertEqual(checkpoint.usage["output_tokens"], 2)

    async def test_compaction_is_composed_and_checkpointed(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "memory.jsonl"))
            policy = CompactionPolicy(
                store=store,
                provider=FauxProvider(lambda messages: "compacted narrative"),
                settings=CompactionSettings(
                    context_window=80,
                    reserve_tokens=4,
                    keep_recent_tokens=5,
                    full_ratio=0.2,
                    micro_ratio=0.9,
                    micro_keep_groups=1,
                    enable_llm_claims=False,
                    tool_result_truncate_chars=50,
                ),
            )
            executor = FunctionToolExecutor()

            async def echo(arguments, context):
                return "z" * 400

            executor.register(
                name="echo",
                description="echo",
                parameters={
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
                handler=echo,
            )
            provider = ScriptedLLM(
                responses=[
                    LLMResponse(
                        content="",
                        tool_calls=(_tool_call(),),
                        usage=Usage(input_tokens=2, output_tokens=1),
                    ),
                    LLMResponse(
                        content="done",
                        usage=Usage(input_tokens=3, output_tokens=2),
                    ),
                ]
            )
            runner, repository, _ = _runner(
                provider, executor, compaction=policy
            )
            session = await runner.create_session()
            thread = await runner.create_thread(session.session_id)
            turn = await runner.submit(thread.thread_id, "long " + "q" * 200)
            outcome = await runner.run_turn(turn.turn_id)

            self.assertEqual(outcome.status, "completed")
            self.assertTrue(policy.events)
            checkpoint = await repository.load_checkpoint(turn.turn_id)
            self.assertGreater(checkpoint.compaction["synced"], 0)
            self.assertEqual(checkpoint.usage["input_tokens"], 5)
            self.assertEqual(checkpoint.usage["output_tokens"], 3)

    async def test_resume_restores_usage_and_compaction_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "memory.jsonl")

            def build_policy() -> CompactionPolicy:
                return CompactionPolicy(
                    store=SessionStore(path),
                    provider=FauxProvider(
                        lambda messages: "compacted narrative"
                    ),
                    settings=CompactionSettings(
                        context_window=80,
                        reserve_tokens=4,
                        keep_recent_tokens=5,
                        full_ratio=0.2,
                        micro_ratio=0.9,
                        micro_keep_groups=1,
                        enable_llm_claims=False,
                        tool_result_truncate_chars=50,
                    ),
                )

            executor = FunctionToolExecutor()

            async def echo(arguments, context):
                return "z" * 400

            executor.register(
                name="echo",
                description="echo",
                parameters={
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
                handler=echo,
            )
            crash_provider = _CrashOnNthCall(
                LLMResponse(
                    content="",
                    tool_calls=(_tool_call(),),
                    usage=Usage(input_tokens=2, output_tokens=1),
                ),
                crash_on=2,
            )
            runner, repository, events = _runner(
                crash_provider, executor, compaction=build_policy()
            )
            session = await runner.create_session()
            thread = await runner.create_thread(session.session_id)
            turn = await runner.submit(thread.thread_id, "long " + "q" * 200)

            with self.assertRaises(SimulatedCrash):
                await runner.run_turn(turn.turn_id)

            checkpoint = await repository.load_checkpoint(turn.turn_id)
            self.assertEqual(checkpoint.usage["input_tokens"], 2)
            self.assertGreater(checkpoint.compaction["synced"], 0)

            resumed, _, _ = _runner(
                ScriptedLLM(
                    responses=[
                        LLMResponse(
                            content="recovered",
                            usage=Usage(input_tokens=3, output_tokens=2),
                        )
                    ]
                ),
                executor,
                repository=repository,
                events=events,
                owner="worker-2",
                compaction=build_policy(),
            )
            outcome = await resumed.recover_turn(turn.turn_id)

            self.assertEqual(outcome.status, "completed")
            final = await repository.load_checkpoint(turn.turn_id)
            self.assertEqual(final.usage["input_tokens"], 5)
            self.assertEqual(final.usage["output_tokens"], 3)


if __name__ == "__main__":
    unittest.main()
