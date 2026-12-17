"""LLM 客户端协议：faux（测试一等公民）+ OpenAI 兼容实现（urllib）。"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class Response:
    text: str
    usage: dict
    stop_reason: str | None = None
    error: str | None = None
    tool_calls: tuple[dict, ...] = ()


class Provider(Protocol):
    def complete(
        self, messages: list[dict], *, max_tokens: int, tools: tuple[dict, ...] | None = None
    ) -> Response: ...


_CJK_CHAR = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def estimate_tokens(text: str) -> int:
    # 中文约 1 字 1 token，按 len//4 会低估 3~4 倍，导致压缩水位线触发过晚。
    raw = str(text)
    cjk = len(_CJK_CHAR.findall(raw))
    return max(1, cjk + (len(raw) - cjk) // 4)


def _zero_usage() -> dict:
    return {"input": 0, "output": 0, "total": 0}


class FauxProvider:
    def __init__(self, responses: Any, usage: dict | None = None) -> None:
        self._repeat: Callable[[list[dict]], Any] | None = (
            responses if callable(responses) else None
        )
        if self._repeat is not None:
            self._queue: list[Any] = []
        elif isinstance(responses, (list, tuple)):
            self._queue = list(responses)
        else:
            self._queue = [responses]
        self._usage = usage
        self.calls: list[dict] = []

    def complete(
        self, messages: list[dict], *, max_tokens: int, tools: tuple[dict, ...] | None = None
    ) -> Response:
        self.calls.append({"messages": messages, "max_tokens": max_tokens, "tools": tools})
        if self._repeat is not None:
            item = self._repeat(messages)
        elif self._queue:
            item = self._queue.pop(0)
        else:
            return Response("", _zero_usage(), error="faux 响应队列已空")
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(messages)
        if isinstance(item, Response):
            return item
        text = str(item)
        usage = dict(
            self._usage
            or {
                "input": sum(estimate_tokens(json.dumps(m, ensure_ascii=False)) for m in messages),
                "output": estimate_tokens(text),
            }
        )
        usage["total"] = usage.get("input", 0) + usage.get("output", 0)
        return Response(text, usage, stop_reason="stop")


class OpenAICompatProvider:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout

    def complete(
        self, messages: list[dict], *, max_tokens: int, tools: tuple[dict, ...] | None = None
    ) -> Response:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            return Response("", _zero_usage(), error=f"环境变量 {self.api_key_env} 未设置")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = list(tools)
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            return Response("", _zero_usage(), error=f"HTTP {exc.code}: {detail}")
        except Exception as exc:
            return Response("", _zero_usage(), error=f"{type(exc).__name__}: {exc}")
        choices = body.get("choices") or []
        if not choices:
            return Response("", _zero_usage(), error="响应缺 choices")
        message = choices[0].get("message") or {}
        raw_usage = body.get("usage") or {}
        usage = {
            "input": raw_usage.get("prompt_tokens", 0),
            "output": raw_usage.get("completion_tokens", 0),
            "total": raw_usage.get("total_tokens", 0),
        }
        return Response(
            message.get("content") or "",
            usage,
            stop_reason=choices[0].get("finish_reason"),
            tool_calls=tuple(message.get("tool_calls") or ()),
        )
