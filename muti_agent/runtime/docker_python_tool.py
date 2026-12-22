from __future__ import annotations

import asyncio
import base64
import logging
import os
import shutil
from collections.abc import Mapping
from uuid import uuid4

from observability.failures import parse_sandbox_traceback

from ..core.tools import FunctionTool, ToolResult

SANDBOX_PYTHON_TOOL = "sandbox_python"
_MAX_CODE_BYTES = 64 * 1024
_MAX_OUTPUT_BYTES = 8 * 1024
_EXECUTION_TIMEOUT = 10.0
_CLEANUP_TIMEOUT = 5.0
_SANDBOX_ERROR_CODES = {
    "invalid_code": "SANDBOX_INVALID_CODE",
    "docker_unavailable": "SANDBOX_DOCKER_UNAVAILABLE",
    "create_failed": "SANDBOX_CREATE_FAILED",
    "execution_failed": "SANDBOX_EXECUTION_FAILED",
    "timeout": "SANDBOX_TIMEOUT",
    "output_limit": "SANDBOX_OUTPUT_LIMIT",
    "cleanup_failed": "SANDBOX_CLEANUP_FAILED",
}
_LAUNCHER = (
    "import base64, sys; "
    "source = base64.b64decode(sys.stdin.buffer.readline()); "
    "exec(compile(source.decode('utf-8'), '<sandbox>', 'exec'), {'__name__': '__main__'})"
)
_logger = logging.getLogger(__name__)


def build_docker_python_tool(image: str) -> FunctionTool:
    lock = asyncio.Lock()
    unconfirmed_container: str | None = None

    async def run(arguments, context) -> ToolResult:
        nonlocal unconfirmed_container
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            return _result("invalid_code", "请提供非空的 Python 代码。")
        try:
            source = code.encode("utf-8")
        except UnicodeEncodeError:
            return _result("invalid_code", "代码无法编码为 UTF-8。")
        if len(source) > _MAX_CODE_BYTES:
            return _result("invalid_code", f"代码不得超过 {_MAX_CODE_BYTES} 字节。")

        async with lock:
            if unconfirmed_container is not None:
                return _cleanup_error(unconfirmed_container)
            docker = shutil.which("docker.exe" if os.name == "nt" else "docker")
            if docker is None:
                return _result("docker_unavailable", "找不到 Docker，未执行代码。")
            name = f"qiagent-python-{uuid4().hex}"

            async def cleanup() -> None:
                nonlocal unconfirmed_container
                try:
                    exit_code, output, truncated = await asyncio.wait_for(
                        _docker(docker, "rm", "--force", "--volumes", name),
                        _CLEANUP_TIMEOUT,
                    )
                    if not truncated and (exit_code == 0 or b"No such container:" in output):
                        return
                except (OSError, TimeoutError):
                    pass
                unconfirmed_container = name
                _logger.warning("Could not confirm removal of sandbox container %s", name)

            try:
                async with asyncio.timeout(_EXECUTION_TIMEOUT):
                    exit_code, _, truncated = await _docker(
                        docker, "create", "--name", name, "--label", "io.qiagent.sandbox=python",
                        "--interactive", "--pull=never", "--network=none", "--read-only",
                        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
                        "--user", "65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges=true",
                        "--memory=128m", "--memory-swap=128m", "--cpus=0.5", "--pids-limit=32",
                        "--log-driver=none", "--no-healthcheck", "--entrypoint=python",
                        "--", image, "-I", "-B", "-u", "-X", "utf8", "-c", _LAUNCHER,
                    )
                    if exit_code != 0 or truncated:
                        result = _result("create_failed", "无法创建沙箱，请检查 Docker 服务和本地 Linux Python 镜像。")
                    else:
                        exit_code, output, truncated = await _docker(
                            docker, "start", "--attach", "--interactive", name,
                            stdin=base64.b64encode(source) + b"\n",
                        )
                        text = output.decode("utf-8", errors="replace")
                        if truncated:
                            result = _result("output_limit", f"沙箱输出超过 {_MAX_OUTPUT_BYTES} 字节，已停止执行。\n{text}")
                        elif exit_code != 0:
                            attributes: dict[str, object] = {}
                            parsed = parse_sandbox_traceback(text, code)
                            if parsed is not None:
                                if parsed.exception_type:
                                    attributes["failure.exception_type"] = parsed.exception_type
                                    message = parsed.message or ""
                                    attributes["failure.message"] = (
                                        f"{parsed.exception_type}: {message}"
                                        if message else parsed.exception_type
                                    )
                                if parsed.frames:
                                    attributes["failure.stack_frames"] = [
                                        frame.model_dump() for frame in parsed.frames
                                    ]
                                if parsed.failing_line_number is not None:
                                    attributes["sandbox.failing_line_number"] = (
                                        parsed.failing_line_number
                                    )
                                if parsed.failing_line is not None:
                                    attributes["sandbox.failing_line"] = parsed.failing_line
                            result = _result(
                                "execution_failed",
                                f"沙箱以状态码 {exit_code} 退出。\n{text}",
                                exit_code,
                                attributes,
                            )
                        else:
                            result = _result("ok", text, exit_code)
            except TimeoutError:
                result = _result("timeout", f"沙箱执行超过 {_EXECUTION_TIMEOUT:g} 秒，已停止。")
            except OSError:
                result = _result("docker_unavailable", "无法调用 Docker，未完成沙箱执行。")
            finally:
                await _finish(asyncio.create_task(cleanup()))
            return _cleanup_error(name) if unconfirmed_container is not None else result

    return FunctionTool(
        name=SANDBOX_PYTHON_TOOL,
        description="在无网络、不挂载工作区的临时容器内执行 Python，返回合并的标准输出和标准错误。",
        parameters={
            "type": "object",
            "properties": {"code": {"type": "string", "minLength": 1, "maxLength": _MAX_CODE_BYTES}},
            "required": ["code"],
            "additionalProperties": False,
        },
        handler=run,
    )


def _result(
    status: str,
    content: str,
    exit_code: int | None = None,
    attributes: Mapping[str, object] | None = None,
) -> ToolResult:
    merged: dict[str, object] = {"sandbox.status": status}
    if status != "ok":
        merged.update(_failure_attributes(status))
    if attributes:
        merged.update(attributes)
    return ToolResult(content, status != "ok", exit_code, merged)


def _failure_attributes(status: str) -> dict[str, object]:
    return {
        "failure.stage": "sandbox",
        "failure.error_code": _SANDBOX_ERROR_CODES.get(status, "SANDBOX_FAILURE"),
        "failure.side_effect_state": (
            "uncertain" if status == "cleanup_failed" else "none"
        ),
        "failure.retryable": status == "docker_unavailable",
    }


def _cleanup_error(name: str) -> ToolResult:
    return ToolResult(
        f"无法确认沙箱 {name} 已移除；执行入口已停用，请检查 Docker。",
        is_error=True,
        attributes={
            "sandbox.status": "cleanup_failed",
            "tool.side_effect_uncertain": True,
            **_failure_attributes("cleanup_failed"),
        },
    )


async def _docker(docker: str, *args: str, stdin: bytes | None = None) -> tuple[int | None, bytes, bool]:
    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
        docker, *args,
        stdin=asyncio.subprocess.DEVNULL if stdin is None else asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    ))
    try:
        process = await asyncio.shield(spawn)
        if stdin is not None:
            process.stdin.write(stdin)
            process.stdin.close()
        output = bytearray()
        while chunk := await process.stdout.read(4096):
            remaining = _MAX_OUTPUT_BYTES - len(output)
            output.extend(chunk[:remaining])
            if len(chunk) > remaining:
                return None, bytes(output), True
        return await process.wait(), bytes(output), False
    finally:
        if not spawn.done() or (not spawn.cancelled() and spawn.exception() is None):
            await _finish(asyncio.create_task(_reap(spawn)))


async def _reap(spawn: asyncio.Task) -> None:
    try:
        process = await spawn
    except OSError:
        return
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    while await process.stdout.read(4096):
        pass
    await process.wait()


async def _finish(task: asyncio.Task) -> None:
    cancelled = False
    while True:
        try:
            await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            if task.cancelled():
                raise
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError
