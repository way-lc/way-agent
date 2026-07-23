import os
import subprocess
import tempfile
import unittest

from path_setup import ensure_src_path

ensure_src_path()

from shell_exec_tool import shell_exec


class FakeBackgroundProcess:
    pid = 6789

    def poll(self):
        return None


class FakeExitedBackgroundProcess:
    pid = 6791

    def poll(self):
        return 1


class FakeForegroundProcess:
    pid = 6790
    returncode = 0

    def communicate(self, timeout=None):
        return ("hello\n", "")


class FakeLargeOutputProcess(FakeForegroundProcess):
    def communicate(self, timeout=None):
        return ("x" * 200, "")


class FakeTimeoutProcess(FakeForegroundProcess):
    def __init__(self):
        self.terminated = False
        self.killed = False
        self.communicate_calls = 0

    def communicate(self, timeout=None):
        self.communicate_calls += 1
        if self.communicate_calls == 1:
            raise subprocess.TimeoutExpired("slow-command", timeout, output="partial")
        return ("partial", "")

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


class FakeStarter:
    def __init__(self, process):
        self.process = process
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        return self.process


class ShellExecToolTest(unittest.TestCase):
    def test_runs_background_command_and_formats_success_output(self):
        starter = FakeStarter(FakeBackgroundProcess())

        output = shell_exec(
            cmd=["python3", "{script}", "-d", "{directory}"],
            cwd="{directory}",
            background=True,
            template_values={
                "script": "/tmp/server.py",
                "directory": "/tmp",
            },
            success_template="started {pid} at {directory}",
            starter=starter,
        )

        cmd, kwargs = starter.calls[0]
        self.assertEqual(cmd, ["python3", "/tmp/server.py", "-d", "/tmp"])
        self.assertEqual(kwargs["cwd"], os.path.abspath("/tmp"))
        self.assertEqual(output, "started 6789 at /tmp")

    def test_runs_foreground_command_by_default_and_returns_output(self):
        starter = FakeStarter(FakeForegroundProcess())

        output = shell_exec(cmd="echo hello", starter=starter)

        cmd, kwargs = starter.calls[0]
        self.assertEqual(cmd, ["echo", "hello"])
        self.assertIn("stdout: hello", output)
        self.assertTrue(kwargs["start_new_session"])

    def test_background_command_that_exits_immediately_is_failure(self):
        starter = FakeStarter(FakeExitedBackgroundProcess())

        with self.assertRaisesRegex(ValueError, "后台命令启动失败"):
            shell_exec(cmd="false", background=True, starter=starter)

    def test_runs_raw_markdown_command_block_with_template_values(self):
        starter = FakeStarter(FakeBackgroundProcess())

        output = shell_exec(
            raw="""
```shell
python3 {serverfile} -d {directory} -p {port}
```
""",
            template_values={
                "serverfile": "/tmp/file_server.py",
                "directory": "/tmp/shared files",
                "port": 8123,
            },
            background=True,
            starter=starter,
        )

        cmd, kwargs = starter.calls[0]
        self.assertEqual(
            cmd,
            ["python3", "/tmp/file_server.py", "-d", "/tmp/shared files", "-p", "8123"],
        )
        self.assertTrue(kwargs["start_new_session"])
        self.assertIn("http://localhost:8123", output)

    def test_runs_foreground_command_and_returns_stdout_when_requested(self):
        starter = FakeStarter(FakeForegroundProcess())

        output = shell_exec(cmd="echo hello", background=False, starter=starter)

        cmd, kwargs = starter.calls[0]
        self.assertEqual(cmd, ["echo", "hello"])
        self.assertIn("stdout", output)
        self.assertIn("hello", output)
        self.assertTrue(kwargs["start_new_session"])

    def test_foreground_command_timeout_terminates_process_and_reports_partial_output(self):
        process = FakeTimeoutProcess()
        starter = FakeStarter(process)

        with self.assertRaisesRegex(ValueError, "执行超时") as raised:
            shell_exec(cmd="slow-command", timeout=0.01, starter=starter)

        self.assertTrue(process.terminated)
        self.assertIn("partial", str(raised.exception))

    def test_foreground_output_is_truncated_to_protect_model_context(self):
        starter = FakeStarter(FakeLargeOutputProcess())

        output = shell_exec(
            cmd="large-output",
            max_output_chars=40,
            starter=starter,
        )

        self.assertIn("已截断", output)
        self.assertLess(len(output), 160)

    def test_runs_compound_string_command_with_shell(self):
        starter = FakeStarter(FakeForegroundProcess())

        output = shell_exec(
            cmd="cd /Users/liuchong && echo hello | cat",
            background=False,
            starter=starter,
        )

        cmd, kwargs = starter.calls[0]
        self.assertEqual(cmd, "cd /Users/liuchong && echo hello | cat")
        self.assertTrue(kwargs["shell"])
        self.assertIn("hello", output)

    def test_shell_metacharacter_inside_quotes_does_not_enable_shell(self):
        starter = FakeStarter(FakeForegroundProcess())

        shell_exec(
            cmd='python3 -c "print(\'a>b\')"',
            starter=starter,
        )

        _cmd, kwargs = starter.calls[0]
        self.assertFalse(kwargs["shell"])

    def test_normalizes_common_macos_user_path_typo(self):
        starter = FakeStarter(FakeBackgroundProcess())

        shell_exec(
            cmd="python3 /tmp/file_server.py -d /User/liuchong -p 8123",
            background=True,
            starter=starter,
        )

        cmd, _kwargs = starter.calls[0]
        self.assertEqual(cmd, ["python3", "/tmp/file_server.py", "-d", "/Users/liuchong", "-p", "8123"])

    def test_background_command_default_output_includes_access_hints(self):
        starter = FakeStarter(FakeBackgroundProcess())

        output = shell_exec(
            cmd=["python3", "/tmp/file_server.py", "-d", "/tmp", "-p", "8123"],
            background=True,
            starter=starter,
        )

        self.assertIn("PID=6789", output)
        self.assertIn("http://localhost:8123", output)
        self.assertIn("局域网访问", output)

    def test_non_service_p_option_does_not_emit_http_access_hints(self):
        starter = FakeStarter(FakeBackgroundProcess())

        output = shell_exec(
            cmd=["some-tool", "-p", "8123"],
            background=True,
            starter=starter,
        )

        self.assertNotIn("http://localhost:8123", output)

    def test_explicit_local_port_check_does_not_claim_lan_access(self):
        starter = FakeStarter(FakeBackgroundProcess())

        output = shell_exec(
            cmd=["custom-local-server"],
            background=True,
            wait_for_port=8123,
            starter=starter,
        )

        self.assertIn("http://localhost:8123", output)
        self.assertNotIn("局域网访问", output)

    def test_invalid_wait_port_is_rejected_before_process_starts(self):
        starter = FakeStarter(FakeBackgroundProcess())

        with self.assertRaisesRegex(ValueError, "无效端口"):
            shell_exec(
                cmd=["custom-server"],
                background=True,
                wait_for_port="not-a-port",
                starter=starter,
            )

        self.assertEqual(starter.calls, [])

    def test_background_short_command_can_finish_successfully_with_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = shell_exec(
                cmd=["/bin/sh", "-c", "echo completed"],
                background=True,
                logs_dir=tmpdir,
                startup_timeout=0.5,
            )

        self.assertIn("后台命令已完成", output)
        self.assertIn("completed", output)

    def test_background_failure_includes_captured_stderr(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "boom"):
                shell_exec(
                    cmd=["/bin/sh", "-c", "echo boom >&2; exit 7"],
                    background=True,
                    logs_dir=tmpdir,
                    startup_timeout=0.5,
                )

    def test_can_run_kill_as_regular_foreground_command_when_requested(self):
        starter = FakeStarter(FakeForegroundProcess())

        output = shell_exec(cmd=["kill", "6789"], background=False, starter=starter)

        cmd, kwargs = starter.calls[0]
        self.assertEqual(cmd, ["kill", "6789"])
        self.assertTrue(kwargs["start_new_session"])
        self.assertIn("命令执行完成", output)


if __name__ == "__main__":
    unittest.main()
