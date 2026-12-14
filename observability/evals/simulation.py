"""多轮仿真评测：用户模拟 + 终态校验 + 故障注入。

判定依据是可观测终态和工具副作用，而不是 Agent 的最终回复措辞。
每次 trial 都经 environment_factory 新建并 reset 环境，保证用例间状态隔离。
"""

from __future__ import annotations

import copy
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence

FaultKind = Literal["timeout", "response_lost", "rate_limit"]


@dataclass(frozen=True)
class ToolCallRecord:
    tool: str
    arguments: dict[str, Any]
    ok: bool
    error: str | None = None


class ToolEnvironment(Protocol):
    @property
    def call_log(self) -> list[ToolCallRecord]: ...

    def reset(self) -> None: ...

    def snapshot(self) -> dict[str, Any]: ...

    async def call_tool(self, name: str, **arguments: Any) -> Any: ...


ToolHandler = Callable[..., Any]


class CallableEnvironment:
    """把工具实现作为 (state, **arguments) 处理器传入的内存环境。"""

    def __init__(
        self,
        initial_state: dict[str, Any],
        handlers: Mapping[str, ToolHandler],
    ) -> None:
        self._initial_state = copy.deepcopy(initial_state)
        self._state = copy.deepcopy(initial_state)
        self._handlers = dict(handlers)
        self._call_log: list[ToolCallRecord] = []

    @property
    def call_log(self) -> list[ToolCallRecord]:
        return list(self._call_log)

    def reset(self) -> None:
        self._state = copy.deepcopy(self._initial_state)
        self._call_log.clear()

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    async def call_tool(self, name: str, **arguments: Any) -> Any:
        handler = self._handlers.get(name)
        if handler is None:
            message = f"未知工具: {name}"
            self._call_log.append(
                ToolCallRecord(name, copy.deepcopy(arguments), False, message)
            )
            raise KeyError(message)
        try:
            result = handler(self._state, **arguments)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            self._call_log.append(
                ToolCallRecord(
                    name,
                    copy.deepcopy(arguments),
                    False,
                    f"{type(exc).__name__}: {exc}",
                )
            )
            raise
        self._call_log.append(ToolCallRecord(name, copy.deepcopy(arguments), True, None))
        return result


@dataclass(frozen=True)
class FaultRule:
    kind: FaultKind
    tool: str
    on_call: int = 1
    message: str = ""

    def __post_init__(self) -> None:
        if self.on_call < 1:
            raise ValueError("on_call 从 1 开始计数")


class FaultInjectingEnvironment:
    """按工具名和第几次调用注入故障；response_lost 在副作用生效后才抛错。"""

    def __init__(
        self, inner: ToolEnvironment, rules: Sequence[FaultRule] = ()
    ) -> None:
        self._inner = inner
        self._rules = tuple(rules)
        self._calls_per_tool: dict[str, int] = {}
        self._call_log: list[ToolCallRecord] = []
        self._injected: list[dict[str, Any]] = []

    @property
    def call_log(self) -> list[ToolCallRecord]:
        return list(self._call_log)

    @property
    def injected_faults(self) -> list[dict[str, Any]]:
        return list(self._injected)

    def reset(self) -> None:
        self._inner.reset()
        self._calls_per_tool.clear()
        self._call_log.clear()
        self._injected.clear()

    def snapshot(self) -> dict[str, Any]:
        return self._inner.snapshot()

    def _matching_rule(self, name: str) -> FaultRule | None:
        call_index = self._calls_per_tool.get(name, 0) + 1
        self._calls_per_tool[name] = call_index
        for rule in self._rules:
            if rule.tool == name and rule.on_call == call_index:
                return rule
        return None

    async def call_tool(self, name: str, **arguments: Any) -> Any:
        rule = self._matching_rule(name)
        if rule is None:
            try:
                result = await self._inner.call_tool(name, **arguments)
            except Exception as exc:
                self._call_log.append(
                    ToolCallRecord(
                        name,
                        copy.deepcopy(arguments),
                        False,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                raise
            self._call_log.append(
                ToolCallRecord(name, copy.deepcopy(arguments), True, None)
            )
            return result

        self._injected.append(
            {"kind": rule.kind, "tool": name, "on_call": rule.on_call}
        )
        if rule.kind == "response_lost":
            try:
                await self._inner.call_tool(name, **arguments)
            except Exception as exc:
                self._call_log.append(
                    ToolCallRecord(
                        name,
                        copy.deepcopy(arguments),
                        False,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                raise
            message = rule.message or f"响应丢失: {name}"
            self._call_log.append(
                ToolCallRecord(name, copy.deepcopy(arguments), False, message)
            )
            raise TimeoutError(message)

        message = rule.message or (
            f"注入限流: {name}" if rule.kind == "rate_limit" else f"注入超时: {name}"
        )
        self._call_log.append(
            ToolCallRecord(name, copy.deepcopy(arguments), False, message)
        )
        if rule.kind == "rate_limit":
            raise RuntimeError(message)
        raise TimeoutError(message)


@dataclass(frozen=True)
class Turn:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    expected_state: dict[str, Any]
    max_turns: int = 6
    fault_rules: tuple[FaultRule, ...] = ()
    forbidden_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class EpisodeResult:
    scenario_id: str
    passed: bool
    terminal_state_ok: bool
    policy_ok: bool
    turns: int
    error: str | None
    transcript: tuple[Turn, ...]
    tool_log: tuple[ToolCallRecord, ...]
    injected_faults: tuple[dict[str, Any], ...]
    final_state: dict[str, Any]


class UserSimulator(Protocol):
    async def respond(
        self,
        scenario: Scenario,
        turn_index: int,
        history: Sequence[Turn],
    ) -> str | None: ...


class SimulatedAgent(Protocol):
    async def respond(
        self,
        scenario: Scenario,
        message: str,
        environment: ToolEnvironment,
        history: Sequence[Turn],
    ) -> str: ...


class ScriptedUserSimulator:
    """按预设脚本逐轮输出用户消息，脚本用尽后返回 None 结束对话。"""

    def __init__(self, messages: Sequence[str]) -> None:
        self._messages = tuple(messages)
        if not self._messages:
            raise ValueError("至少需要一条用户消息")

    async def respond(
        self,
        scenario: Scenario,
        turn_index: int,
        history: Sequence[Turn],
    ) -> str | None:
        if turn_index < len(self._messages):
            return self._messages[turn_index]
        return None


def state_matches(actual: Any, expected: Any) -> bool:
    """递归子集匹配：expected 里出现的键与值必须全部在 actual 中一致。"""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and state_matches(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(state_matches(a, e) for a, e in zip(actual, expected))
        )
    return actual == expected


class SimulationRunner:
    def __init__(
        self,
        *,
        agent: SimulatedAgent,
        user_simulator: UserSimulator,
        environment_factory: Callable[[], ToolEnvironment],
    ) -> None:
        self._agent = agent
        self._user = user_simulator
        self._environment_factory = environment_factory

    async def run_trial(self, scenario: Scenario) -> EpisodeResult:
        inner = self._environment_factory()
        inner.reset()
        environment = FaultInjectingEnvironment(inner, scenario.fault_rules)
        history: list[Turn] = []
        error: str | None = None
        turns = 0
        try:
            pending = await self._user.respond(scenario, 0, tuple(history))
            while pending is not None and turns < scenario.max_turns:
                history.append(Turn("user", pending))
                reply = await self._agent.respond(
                    scenario, pending, environment, tuple(history)
                )
                history.append(Turn("assistant", reply))
                turns += 1
                pending = await self._user.respond(scenario, turns, tuple(history))
            if pending is not None:
                error = f"超过最大轮次 {scenario.max_turns}"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        final_state = environment.snapshot()
        terminal_state_ok = error is None and state_matches(
            final_state, scenario.expected_state
        )
        forbidden = set(scenario.forbidden_tools)
        policy_ok = not any(
            record.tool in forbidden for record in environment.call_log
        )
        return EpisodeResult(
            scenario_id=scenario.scenario_id,
            passed=terminal_state_ok and policy_ok,
            terminal_state_ok=terminal_state_ok,
            policy_ok=policy_ok,
            turns=turns,
            error=error,
            transcript=tuple(history),
            tool_log=tuple(environment.call_log),
            injected_faults=tuple(environment.injected_faults),
            final_state=final_state,
        )
