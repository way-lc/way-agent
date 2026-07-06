import os
import unittest

from path_setup import ensure_src_path

ensure_src_path()

from shell_exec_tool import shell_exec


class FakeBackgroundProcess:
    pid = 6789


class FakeForegroundProcess:
    pid = 6790
    returncode = 0

    def communicate(self):
        return ("hello\n", "")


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

    def test_runs_background_command_by_default(self):
        starter = FakeStarter(FakeBackgroundProcess())

        output = shell_exec(cmd="echo hello", starter=starter)

        cmd, kwargs = starter.calls[0]
        self.assertEqual(cmd, ["echo", "hello"])
        self.assertIn("命令已后台启动", output)
        self.assertIn("PID=6789", output)
        self.assertTrue(kwargs["start_new_session"])

    def test_runs_foreground_command_and_returns_stdout_when_requested(self):
        starter = FakeStarter(FakeForegroundProcess())

        output = shell_exec(cmd="echo hello", background=False, starter=starter)

        cmd, kwargs = starter.calls[0]
        self.assertEqual(cmd, ["echo", "hello"])
        self.assertIn("stdout", output)
        self.assertIn("hello", output)
        self.assertFalse(kwargs["start_new_session"])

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

    def test_can_run_kill_as_regular_foreground_command_when_requested(self):
        starter = FakeStarter(FakeForegroundProcess())

        output = shell_exec(cmd=["kill", "6789"], background=False, starter=starter)

        cmd, kwargs = starter.calls[0]
        self.assertEqual(cmd, ["kill", "6789"])
        self.assertFalse(kwargs["start_new_session"])
        self.assertIn("命令执行完成", output)


if __name__ == "__main__":
    unittest.main()
