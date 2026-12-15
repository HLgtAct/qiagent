"""Background run registry with persisted status and control.

The registry owns the asyncio task for each run and writes ``status.json`` plus
``events.jsonl`` under ``<root>/<run_id>/``. Control goes through the file inbox
in ``control.py`` so a stop or steer request can also arrive from another
process.

Honest boundary: ``resume`` relaunches the stored request with the follow-up
message added to its context. It does not replay the child's prior transcript;
full transcript resume needs the session store from a later step.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Protocol

from ..core.models import (
    DispatchRequest,
    Principal,
    SubAgentResult,
    new_id,
)
from .control import RunControl, atomic_write_json

logger = logging.getLogger(__name__)

RunStatus = Literal[
    "pending",
    "running",
    "paused",
    "completed",
    "failed",
    "stopped",
    "timed_out",
]
TERMINAL_STATUSES = ("completed", "failed", "stopped", "timed_out")


class RunnableChild(Protocol):
    async def run(
        self,
        request: DispatchRequest,
        *,
        principal: Principal,
        session_id: str,
        run_id: str | None = None,
        control: RunControl | None = None,
    ) -> SubAgentResult: ...


@dataclass
class RunState:
    run_id: str
    agent: str
    task_objective: str
    status: RunStatus
    trace_id: str
    session_id: str
    depth: int
    created_at: float
    updated_at: float
    started_at: float | None = None
    ended_at: float | None = None
    request: DispatchRequest | None = None
    principal: Principal | None = None
    result: SubAgentResult | None = None
    error: str | None = None
    steer_count: int = 0
    async_dir: str | None = None
    parent_run_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "agent": self.agent,
            "task_objective": self.task_objective,
            "status": self.status,
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "depth": self.depth,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "request": self.request.to_dict() if self.request else None,
            "principal": self.principal.to_dict() if self.principal else None,
            "result": self.result.to_dict() if self.result else None,
            "error": self.error,
            "steer_count": self.steer_count,
            "async_dir": self.async_dir,
            "parent_run_id": self.parent_run_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> RunState:
        request = (
            DispatchRequest.from_dict(data["request"])
            if isinstance(data.get("request"), dict)
            else None
        )
        principal = (
            Principal.from_dict(data["principal"])
            if isinstance(data.get("principal"), dict)
            else None
        )
        result = (
            SubAgentResult.from_dict(data["result"])
            if isinstance(data.get("result"), dict)
            else None
        )
        return cls(
            run_id=str(data["run_id"]),
            agent=str(data["agent"]),
            task_objective=str(data.get("task_objective", "")),
            status=data.get("status", "pending"),
            trace_id=str(data.get("trace_id", "")),
            session_id=str(data.get("session_id", "")),
            depth=int(data.get("depth", 0)),
            created_at=float(data.get("created_at", 0.0)),
            updated_at=float(data.get("updated_at", 0.0)),
            started_at=data.get("started_at"),
            ended_at=data.get("ended_at"),
            request=request,
            principal=principal,
            result=result,
            error=data.get("error"),
            steer_count=int(data.get("steer_count", 0)),
            async_dir=data.get("async_dir"),
            parent_run_id=data.get("parent_run_id"),
        )


@dataclass
class RunHandle:
    state: RunState
    control: RunControl
    done: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    stop_cancelled: bool = False

    @property
    def run_id(self) -> str:
        return self.state.run_id

    async def wait(self) -> RunState:
        await self.done.wait()
        return self.state

    def stop(self) -> None:
        self.control.request_stop("operator stop")
        self.stop_cancelled = True
        if self.task is not None and not self.task.done():
            self.task.cancel()


CompletionCallback = Callable[[RunState], Awaitable[None] | None]


class RunRegistry:
    def __init__(
        self,
        runner: RunnableChild,
        root: str | Path,
        *,
        on_complete: CompletionCallback | None = None,
        max_steer_requests: int = 20,
        stop_poll_interval_sec: float = 0.25,
    ) -> None:
        self.runner = runner
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._runs: dict[str, RunHandle] = {}
        self._subscribers: list[CompletionCallback] = []
        self._on_complete = on_complete
        self._max_steer_requests = max_steer_requests
        self._stop_poll_interval_sec = max(0.01, stop_poll_interval_sec)

    def subscribe(self, callback: CompletionCallback) -> Callable[[], None]:
        self._subscribers.append(callback)

        def unsubscribe() -> None:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

        return unsubscribe

    async def launch(
        self,
        request: DispatchRequest,
        *,
        principal: Principal,
        session_id: str,
        run_id: str | None = None,
        parent_run_id: str | None = None,
    ) -> RunHandle:
        run_id = run_id or new_id("run")
        trace_id = request.trace_id or new_id("trace")
        request = replace(request, trace_id=trace_id)
        async_dir = self.root / run_id
        async_dir.mkdir(parents=True, exist_ok=True)
        control = RunControl(
            async_dir, max_steer_requests=self._max_steer_requests
        )
        now = time.time()
        state = RunState(
            run_id=run_id,
            agent=request.agent,
            task_objective=request.task_objective,
            status="pending",
            trace_id=trace_id,
            session_id=session_id,
            depth=request.depth,
            created_at=now,
            updated_at=now,
            request=request,
            principal=principal,
            async_dir=str(async_dir),
            parent_run_id=parent_run_id,
        )
        handle = RunHandle(state=state, control=control)
        self._runs[run_id] = handle
        self._write_status(state)
        handle.task = asyncio.create_task(
            self._execute(handle), name=f"run:{run_id}"
        )
        return handle

    def get(self, run_id: str) -> RunState | None:
        handle = self._runs.get(run_id)
        return handle.state if handle is not None else None

    def handle(self, run_id: str) -> RunHandle | None:
        return self._runs.get(run_id)

    def list(self, status: RunStatus | None = None) -> list[RunState]:
        states = [handle.state for handle in self._runs.values()]
        if status is not None:
            states = [state for state in states if state.status == status]
        return sorted(states, key=lambda state: state.created_at)

    async def wait(
        self, run_id: str, *, timeout: float | None = None
    ) -> RunState:
        handle = self._runs.get(run_id)
        if handle is None:
            raise KeyError(f"unknown run: {run_id}")
        if timeout is None:
            await handle.done.wait()
        else:
            await asyncio.wait_for(handle.done.wait(), timeout=timeout)
        return handle.state

    async def wait_many(
        self, run_ids: Sequence[str], *, timeout: float | None = None
    ) -> list[RunState]:
        handles = [
            self._runs[run_id] for run_id in run_ids if run_id in self._runs
        ]
        if not handles:
            return []

        async def _wait_all() -> None:
            await asyncio.gather(*(handle.done.wait() for handle in handles))

        if timeout is not None:
            try:
                await asyncio.wait_for(_wait_all(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
        else:
            await _wait_all()
        return [handle.state for handle in handles]

    def stop(self, run_id: str) -> bool:
        handle = self._runs.get(run_id)
        if handle is None or handle.done.is_set():
            return False
        handle.stop()
        return True

    def steer(self, run_id: str, message: str) -> bool:
        handle = self._runs.get(run_id)
        if handle is None or handle.done.is_set():
            return False
        if not message.strip():
            return False
        handle.control.request_steer(message)
        state = handle.state
        state.steer_count += 1
        state.updated_at = time.time()
        self._write_status(state)
        self._append_event(state, "steer", message=message[:200])
        return True

    async def resume(
        self, run_id: str, message: str | None = None
    ) -> RunHandle:
        handle = self._runs[run_id]
        state = handle.state
        if state.status not in TERMINAL_STATUSES:
            raise RuntimeError(
                f"run {run_id} is still {state.status}; stop it before resume"
            )
        if state.request is None or state.principal is None:
            raise RuntimeError(f"run {run_id} has no stored request")
        request = state.request
        if message and message.strip():
            context_summary = request.context_summary
            follow_up = f"后续指令：{message.strip()}"
            request = replace(
                request,
                context_summary=(
                    f"{context_summary}\n\n{follow_up}"
                    if context_summary
                    else follow_up
                ),
            )
        return await self.launch(
            request,
            principal=state.principal,
            session_id=state.session_id,
            parent_run_id=run_id,
        )

    async def close(self) -> None:
        for handle in list(self._runs.values()):
            if not handle.done.is_set():
                handle.stop()
        await asyncio.gather(
            *(handle.wait() for handle in self._runs.values()),
            return_exceptions=True,
        )

    async def _execute(self, handle: RunHandle) -> None:
        state = handle.state
        state.status = "running"
        state.started_at = time.time()
        state.updated_at = state.started_at
        self._write_status(state)
        self._append_event(state, "started")
        current = asyncio.current_task()
        watcher = (
            asyncio.create_task(
                self._watch_stop(handle, current),
                name=f"stop-watch:{state.run_id}",
            )
            if current is not None
            else None
        )
        try:
            result = await self.runner.run(
                state.request,
                principal=state.principal,
                session_id=state.session_id,
                run_id=state.run_id,
                control=handle.control,
            )
            state.result = result
            state.status = _status_from_result(result)
        except asyncio.CancelledError:
            state.status = "stopped"
            state.result = SubAgentResult.failure(
                "运行已被停止。",
                "RUN_STOPPED",
                child_status="cancelled",
                trace_id=state.trace_id,
                run_id=state.run_id,
                agent=state.agent,
            )
        except Exception as exc:
            state.status = "failed"
            state.error = f"{type(exc).__name__}: {str(exc)[:300]}"
            state.result = SubAgentResult.failure(
                f"后台运行失败：{state.error}",
                "RUN_FAILED",
                trace_id=state.trace_id,
                run_id=state.run_id,
                agent=state.agent,
            )
        finally:
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            state.ended_at = time.time()
            state.updated_at = state.ended_at
            self._write_status(state)
            self._append_event(state, state.status)
            handle.done.set()
            await self._notify(state)

    async def _watch_stop(
        self, handle: RunHandle, task: asyncio.Task
    ) -> None:
        control = handle.control
        while not task.done() and not handle.done.is_set():
            await asyncio.sleep(self._stop_poll_interval_sec)
            if handle.stop_cancelled or handle.state.status != "running":
                return
            if control.stop_file.exists() or control.interrupt_file.exists():
                handle.stop_cancelled = True
                if not task.done():
                    task.cancel()
                return

    async def _notify(self, state: RunState) -> None:
        callbacks = list(self._subscribers)
        if self._on_complete is not None:
            callbacks.append(self._on_complete)
        for callback in callbacks:
            try:
                outcome = callback(state)
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception:
                logger.exception("run completion callback failed")

    def _write_status(self, state: RunState) -> None:
        if not state.async_dir:
            return
        try:
            atomic_write_json(
                Path(state.async_dir) / "status.json", state.to_dict()
            )
        except OSError:
            logger.exception("failed to persist status for %s", state.run_id)

    def _append_event(
        self, state: RunState, event: str, *, message: str | None = None
    ) -> None:
        if not state.async_dir:
            return
        record = {
            "at": time.time(),
            "run_id": state.run_id,
            "event": event,
            "status": state.status,
        }
        if message:
            record["message"] = message
        try:
            path = Path(state.async_dir) / "events.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.exception("failed to append event for %s", state.run_id)


def _status_from_result(result: SubAgentResult) -> RunStatus:
    if result.error_code == "RUN_STOPPED" or result.child_status == "cancelled":
        return "stopped"
    if (
        result.error_code == "SUB_AGENT_TIMEOUT"
        or result.child_status == "timed_out"
    ):
        return "timed_out"
    return "completed" if result.is_success else "failed"
