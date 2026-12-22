import asyncio
import base64
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from muti_agent.core.models import Principal, UserRequest
from muti_agent.runtime import docker_python_tool as sandbox
from muti_agent.runtime.demo import build_demo


class DockerProcess:
    def __init__(self, output=b"", exit_code=0):
        self.returncode = exit_code
        self.stdin = Mock()
        self.stdout = SimpleNamespace(read=self.read)
        self.reading = asyncio.Event()
        self.stream = asyncio.StreamReader()
        self.stream.feed_data(output)
        if exit_code is not None:
            self.stream.feed_eof()
        self.kill = Mock(side_effect=self._kill)

    async def read(self, size):
        self.reading.set()
        return await self.stream.read(size)

    async def wait(self):
        return self.returncode

    def _kill(self):
        self.returncode = -9
        self.stream.feed_eof()


class DockerPythonToolTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tool = sandbox.build_docker_python_tool("python:3.12-slim")
        self.which = self.enterContext(patch.object(sandbox.shutil, "which", return_value="docker"))
        self.spawn = self.enterContext(patch.object(sandbox.asyncio, "create_subprocess_exec", new_callable=AsyncMock))

    async def test_runs_with_fixed_isolation_and_sends_source_only_over_stdin(self):
        start = DockerProcess("你好\n".encode())
        self.spawn.side_effect = [DockerProcess(), start, DockerProcess()]
        code = "print('你好')"
        result = await self.tool.run({"code": code}, None)

        self.assertFalse(result.is_error)
        self.assertEqual((result.exit_code, result.content), (0, "你好\n"))
        create, run, remove = [call.args for call in self.spawn.await_args_list]
        name = create[create.index("--name") + 1]
        self.assertEqual(create[1], "create")
        for flag in ("--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges=true",
                     "--memory=128m", "--memory-swap=128m", "--pids-limit=32", "--cpus=0.5",
                     "--pull=never", "--log-driver=none", "65534:65534"):
            self.assertIn(flag, create)
        self.assertNotIn("--mount", create)
        self.assertNotIn("--volume", create)
        self.assertNotIn(code, create)
        self.assertEqual(run, ("docker", "start", "--attach", "--interactive", name))
        self.assertEqual(remove, ("docker", "rm", "--force", "--volumes", name))
        self.assertEqual(base64.b64decode(start.stdin.write.call_args.args[0]), code.encode())
        start.stdin.close.assert_called_once_with()

    async def test_invalid_input_and_missing_docker_never_launch_a_process(self):
        for arguments in ({}, {"code": " "}, {"code": "你" * sandbox._MAX_CODE_BYTES}, {"code": "\ud800"}):
            with self.subTest(keys=tuple(arguments)):
                result = await self.tool.run(arguments, None)
                self.assertEqual(result.attributes["sandbox.status"], "invalid_code")
        self.which.return_value = None
        result = await self.tool.run({"code": "print(1)"}, None)
        self.assertEqual(result.attributes["sandbox.status"], "docker_unavailable")
        self.spawn.assert_not_awaited()

    async def test_create_failure_does_not_start_code(self):
        self.spawn.side_effect = [DockerProcess(b"image unavailable", 1), DockerProcess(b"No such container:", 1)]
        result = await self.tool.run({"code": "print(1)"}, None)
        self.assertEqual(result.attributes["sandbox.status"], "create_failed")
        self.assertEqual([call.args[1] for call in self.spawn.await_args_list], ["create", "rm"])

    async def test_nonzero_exit_preserves_code_and_diagnostic(self):
        self.spawn.side_effect = [DockerProcess(), DockerProcess(b"ValueError", 7), DockerProcess()]
        result = await self.tool.run({"code": "raise ValueError()"}, None)
        self.assertTrue(result.is_error)
        self.assertEqual(result.exit_code, 7)
        self.assertIn("ValueError", result.content)
        self.assertEqual(result.attributes["failure.error_code"], "SANDBOX_EXECUTION_FAILED")
        self.assertEqual(result.attributes["failure.message"], "ValueError")

    async def test_traceback_failure_is_parsed_into_structured_attributes(self):
        output = (
            b"Traceback (most recent call last):\n"
            b'  File "<string>", line 1, in <module>\n'
            b"    exec(...)\n"
            b'  File "<sandbox>", line 2, in <module>\n'
            b"ZeroDivisionError: division by zero\n"
        )
        self.spawn.side_effect = [DockerProcess(), DockerProcess(output, 1), DockerProcess()]
        result = await self.tool.run({"code": "x = 1\nprint(1/0)"}, None)
        self.assertTrue(result.is_error)
        self.assertEqual(result.attributes["failure.stage"], "sandbox")
        self.assertEqual(result.attributes["failure.error_code"], "SANDBOX_EXECUTION_FAILED")
        self.assertEqual(result.attributes["failure.exception_type"], "ZeroDivisionError")
        self.assertEqual(result.attributes["failure.message"], "ZeroDivisionError: division by zero")
        self.assertEqual(
            result.attributes["failure.stack_frames"],
            [{"file": "<sandbox>", "line": 2, "function": "<module>"}],
        )
        self.assertEqual(result.attributes["sandbox.failing_line_number"], 2)
        self.assertEqual(result.attributes["sandbox.failing_line"], "print(1/0)")
        self.assertEqual(result.attributes["failure.side_effect_state"], "none")

    async def test_output_overflow_kills_client_and_removes_container(self):
        start = DockerProcess(b"x" * (sandbox._MAX_OUTPUT_BYTES + 1), None)
        self.spawn.side_effect = [DockerProcess(), start, DockerProcess()]
        result = await self.tool.run({"code": "print('x' * 10000)"}, None)
        self.assertEqual(result.attributes["sandbox.status"], "output_limit")
        self.assertEqual(len(result.content.splitlines()[-1]), sandbox._MAX_OUTPUT_BYTES)
        start.kill.assert_called_once_with()
        self.assertEqual(self.spawn.await_args.args[1], "rm")

    async def test_timeout_kills_client_and_removes_container(self):
        start = DockerProcess(exit_code=None)
        self.spawn.side_effect = [DockerProcess(), start, DockerProcess()]
        with patch.object(sandbox, "_EXECUTION_TIMEOUT", 0.05):
            result = await self.tool.run({"code": "import time; time.sleep(1)"}, None)
        self.assertEqual(result.attributes["sandbox.status"], "timeout")
        start.kill.assert_called_once_with()
        self.assertEqual(self.spawn.await_args.args[1], "rm")

    async def test_cancellation_during_start_spawn_reaps_client_and_removes_container(self):
        spawning = asyncio.Event()
        release = asyncio.Event()
        start = DockerProcess(exit_code=None)

        async def spawn(_docker, command, *args, **kwargs):
            if command == "start":
                spawning.set()
                await release.wait()
                return start
            return DockerProcess()

        self.spawn.side_effect = spawn
        task = asyncio.create_task(self.tool.run({"code": "print(1)"}, None))
        await asyncio.wait_for(spawning.wait(), 1)
        task.cancel()
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        start.kill.assert_called_once_with()
        self.assertEqual(self.spawn.await_args.args[1], "rm")

    async def test_failed_cleanup_blocks_further_execution(self):
        self.spawn.side_effect = [DockerProcess(), DockerProcess(b"42\n"), DockerProcess(b"daemon unreachable", 1)]
        with self.assertLogs(sandbox.__name__, level="WARNING"):
            result = await self.tool.run({"code": "print(42)"}, None)
        self.assertEqual(result.attributes["sandbox.status"], "cleanup_failed")
        self.assertTrue(result.attributes["tool.side_effect_uncertain"])
        self.assertEqual(await self.tool.run({"code": "print(0)"}, None), result)
        self.assertEqual(self.spawn.await_count, 3)

    async def test_demo_exposes_tool_only_when_enabled_and_returns_execution_output(self):
        default, exporter, _ = build_demo()
        try:
            self.assertNotIn(sandbox.SANDBOX_PYTHON_TOOL, default.main_tools)
        finally:
            await exporter.aclose()
        demo, exporter, _ = build_demo(sandbox_image="python:3.12-slim")
        self.spawn.side_effect = [DockerProcess(), DockerProcess(b"55\n"), DockerProcess()]
        try:
            response = await demo.handle(UserRequest(
                text="计算 1 到 10 的和", session_id="sandbox-demo",
                principal=Principal(user_id="demo", roles=frozenset({"analyst"})),
            ))
        finally:
            await exporter.aclose()
        self.assertEqual(response.text.strip(), "55")
        self.assertEqual(self.spawn.await_count, 3)


class DockerClientPipeTest(unittest.IsolatedAsyncioTestCase):
    async def test_pipes_feed_utf8_source_to_the_launcher(self):
        async with asyncio.timeout(5):
            exit_code, output, truncated = await sandbox._docker(
                sys.executable, "-I", "-B", "-u", "-X", "utf8", "-c", sandbox._LAUNCHER,
                stdin=base64.b64encode("print('好')".encode()) + b"\n",
            )
        self.assertEqual((exit_code, output.splitlines(), truncated), (0, ["好".encode()], False))
