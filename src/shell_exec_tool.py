"""
Generic local command runner for Way Agent Tools and skills.

The tool intentionally uses argv lists instead of shell=True. String commands are
split with shlex before execution.
"""

import os
import shlex
import signal
import socket
import subprocess
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional
from uuid import uuid4


DEFAULT_TIMEOUT = 30.0
DEFAULT_STARTUP_TIMEOUT = 2.0
DEFAULT_MAX_OUTPUT_CHARS = 20_000
_BACKGROUND_PROCESSES: Dict[int, subprocess.Popen] = {}


def _get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def shell_exec(
    cmd=None,
    command=None,
    raw=None,
    cwd: Optional[str] = None,
    background: bool = False,
    timeout: float = DEFAULT_TIMEOUT,
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
    wait_for_port: Optional[int] = None,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    logs_dir: Optional[str] = None,
    success_template: Optional[str] = None,
    template_values: Optional[Dict[str, object]] = None,
    starter: Optional[Callable[..., subprocess.Popen]] = None,
) -> str:
    """Run a local command and return a concise text result."""
    _cleanup_background_processes()
    values: Dict[str, object] = dict(template_values or {})
    cmd_template = cmd if cmd is not None else command
    if cmd_template is None:
        cmd_template = raw
    if not cmd_template:
        raise ValueError("缺少 cmd 参数。")

    cwd_value = _format_text(cwd or os.getcwd(), values)
    cwd_value = os.path.abspath(os.path.expanduser(cwd_value))
    if not os.path.isdir(cwd_value):
        raise ValueError(f"工作目录不存在或不是目录: {cwd_value}")
    timeout = _positive_float(timeout, "timeout")
    startup_timeout = _positive_float(startup_timeout, "startup_timeout")
    max_output_chars = _positive_int(max_output_chars, "max_output_chars")
    cmd_parts, use_shell = _format_cmd(cmd_template, values)
    popen = starter or subprocess.Popen

    if background:
        service_port = _resolve_service_port(cmd_parts, wait_for_port)
        log_path, log_handle = _open_background_log(logs_dir, cwd_value, starter)
        try:
            process = popen(
                cmd_parts,
                cwd=cwd_value,
                shell=use_shell,
                stdin=subprocess.DEVNULL,
                stdout=log_handle if log_handle is not None else subprocess.DEVNULL,
                stderr=subprocess.STDOUT if log_handle is not None else subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception:
            if log_handle is not None:
                log_handle.close()
            raise

        try:
            state, return_code = _observe_background_start(
                process,
                service_port=service_port if starter is None else None,
                timeout=startup_timeout,
            )
        finally:
            if log_handle is not None:
                log_handle.close()
        captured_output = _read_log(log_path, max_output_chars)
        if state == "failed":
            detail = captured_output or "（无输出）"
            raise ValueError(
                "后台命令启动失败。\n"
                f"- 退出码: {return_code}\n"
                f"- 输出: {detail}"
            )
        if state == "service_exited":
            detail = captured_output or "（无输出）"
            raise ValueError(
                "后台服务启动失败：进程在端口监听前退出。\n"
                f"- 退出码: {return_code}\n"
                f"- 输出: {detail}"
            )
        if state == "port_timeout":
            _terminate_and_reap(process)
            raise ValueError(
                f"后台服务启动失败：端口 {service_port} 在 "
                f"{startup_timeout:g} 秒内未监听。"
            )
        cmd_text = cmd_parts if isinstance(cmd_parts, str) else " ".join(shlex.quote(part) for part in cmd_parts)
        values.update({
            "pid": process.pid,
            "cwd": cwd_value,
            "local_ip": _get_local_ip(),
            "cmd": cmd_text,
            "log_path": log_path or "（未记录）",
            "output": captured_output or "（空）",
        })
        if state == "completed":
            if success_template:
                return _format_text(success_template, values)
            return (
                "后台命令已完成。\n"
                f"- 退出码: {return_code}\n"
                f"- 输出: {captured_output or '（空）'}\n"
                f"- 日志: {log_path or '（未记录）'}"
            )
        template = success_template or _default_background_template(
            service_port=service_port,
            advertise_lan=_is_file_server_command(cmd_parts),
            log_path=log_path,
            startup_output=captured_output,
        )
        _track_background_process(process)
        return _format_text(template, values)

    try:
        process = popen(
            cmd_parts,
            cwd=cwd_value,
            shell=use_shell,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except FileNotFoundError as e:
        raise ValueError(f"命令不存在: {e.filename or cmd_parts}") from e
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as e:
        partial_stdout = _coerce_text(e.output)
        partial_stderr = _coerce_text(e.stderr)
        _terminate_process(process)
        try:
            tail_stdout, tail_stderr = process.communicate(timeout=1.0)
            partial_stdout = tail_stdout or partial_stdout
            partial_stderr = tail_stderr or partial_stderr
        except subprocess.TimeoutExpired:
            _kill_process(process)
            tail_stdout, tail_stderr = process.communicate()
            partial_stdout = tail_stdout or partial_stdout
            partial_stderr = tail_stderr or partial_stderr
        detail = _format_output_detail(
            partial_stdout,
            partial_stderr,
            max_output_chars,
        )
        raise ValueError(
            f"命令执行超时（{timeout:g} 秒），进程已终止。\n{detail}"
        ) from e

    return_code = getattr(process, "returncode", 0)
    stdout = _truncate_output(_coerce_text(stdout).strip(), max_output_chars)
    stderr = _truncate_output(_coerce_text(stderr).strip(), max_output_chars)
    values.update({
        "cwd": cwd_value,
        "stdout": stdout,
        "stderr": stderr,
        "returncode": return_code,
        "local_ip": _get_local_ip(),
    })
    if return_code != 0:
        raise ValueError(
            "命令执行失败。\n"
            f"- 退出码: {return_code}\n"
            f"- stdout: {stdout or '（空）'}\n"
            f"- stderr: {stderr or '（空）'}"
        )
    if success_template:
        return _format_text(success_template, values)
    return (
        "命令执行完成。\n"
        f"- stdout: {stdout or '（空）'}\n"
        f"- stderr: {stderr or '（空）'}"
    )


def _default_background_template(
    service_port: Optional[int] = None,
    advertise_lan: bool = False,
    log_path: Optional[str] = None,
    startup_output: str = "",
) -> str:
    lines = [
        "命令已后台启动。",
        "- PID={pid}",
        "- 工作目录: {cwd}",
        "- 本机 IP: {local_ip}",
        "- 命令: {cmd}",
    ]
    if log_path:
        lines.append("- 日志: {log_path}")
    if startup_output:
        lines.append("- 启动输出: {output}")
    if service_port:
        lines.append(f"- 本机访问: http://localhost:{service_port}")
        if advertise_lan:
            lines.append(f"- 局域网访问: http://{{local_ip}}:{service_port}")
    return "\n".join(lines)


def _observe_background_start(
    process,
    service_port: Optional[int],
    timeout: float = 2.0,
) -> tuple[str, Optional[int]]:
    """Observe startup and classify it without treating exit code 0 as failure."""
    poll = getattr(process, "poll", None)
    if not callable(poll):
        return "running", None

    deadline = time.monotonic() + (timeout if service_port else min(timeout, 0.2))
    while True:
        return_code = poll()
        if return_code is not None:
            if service_port:
                return "service_exited", return_code
            return ("completed" if return_code == 0 else "failed"), return_code

        if service_port:
            try:
                with socket.create_connection(
                    ("127.0.0.1", int(service_port)),
                    timeout=0.1,
                ):
                    return "running", None
            except (OSError, ValueError):
                pass

        if time.monotonic() >= deadline:
            if service_port:
                return "port_timeout", None
            return "running", None
        time.sleep(0.05)


def _open_background_log(logs_dir, cwd: str, starter):
    if starter is not None:
        return None, None
    target_dir = os.path.abspath(logs_dir or os.path.join(cwd, "logs"))
    os.makedirs(target_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join(target_dir, f"shell_exec-{stamp}-{uuid4().hex[:8]}.log")
    return path, open(path, "a", encoding="utf-8", buffering=1)


def _read_log(path: Optional[str], max_output_chars: int) -> str:
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return _truncate_output(f.read().strip(), max_output_chars)
    except OSError:
        return ""


def _resolve_service_port(cmd_parts, wait_for_port) -> Optional[int]:
    if wait_for_port not in (None, ""):
        return _port_number(wait_for_port)
    parts = _command_parts(cmd_parts)
    is_file_server = _is_file_server_command(parts)
    is_http_server = any(
        parts[index:index + 2] == ["-m", "http.server"]
        for index in range(max(0, len(parts) - 1))
    )
    if not (is_file_server or is_http_server):
        return None
    value = _extract_option(parts, "-p") or _extract_option(parts, "--port")
    if value is None and is_http_server:
        try:
            module_index = parts.index("http.server")
            value = parts[module_index + 1]
        except (ValueError, IndexError):
            value = "8000"
    return _port_number(value) if value is not None else None


def _is_file_server_command(cmd_parts) -> bool:
    return any(
        os.path.basename(part) == "file_server.py"
        for part in _command_parts(cmd_parts)
    )


def _port_number(value) -> int:
    try:
        port = int(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"无效端口: {value}") from e
    if not 1 <= port <= 65535:
        raise ValueError(f"无效端口: {port}")
    return port


def _command_parts(cmd_parts) -> List[str]:
    if isinstance(cmd_parts, str):
        try:
            return shlex.split(cmd_parts)
        except ValueError:
            return []
    return [str(part) for part in cmd_parts]


def _extract_option(cmd_parts: List[str], option: str) -> Optional[str]:
    if isinstance(cmd_parts, str):
        try:
            cmd_parts = shlex.split(cmd_parts)
        except ValueError:
            return None
    try:
        idx = cmd_parts.index(option)
    except ValueError:
        return None
    next_idx = idx + 1
    if next_idx >= len(cmd_parts):
        return None
    return cmd_parts[next_idx]


def _format_cmd(cmd_template: object, values: Dict[str, object]):
    if isinstance(cmd_template, str):
        command = _format_text(_strip_markdown_command(cmd_template), values)
        if _needs_shell(command):
            return command, True
        parts = [_normalize_path_arg(part) for part in shlex.split(_strip_markdown_command(cmd_template))]
    elif isinstance(cmd_template, list):
        parts = cmd_template
    else:
        raise ValueError("cmd 必须是字符串或列表。")
    return [_normalize_path_arg(_format_text(str(part), values)) for part in parts], False


def _needs_shell(command: str) -> bool:
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars="|&;<>")
        lexer.whitespace_split = True
        lexer.commenters = ""
        tokens = list(lexer)
    except ValueError:
        return True
    return any(token and all(char in "|&;<>" for char in token) for token in tokens)


def _normalize_path_arg(value: str) -> str:
    if value.startswith("/User/"):
        candidate = "/Users/" + value[len("/User/"):]
        if os.path.exists(candidate):
            return candidate
    return value


def _strip_markdown_command(command: str) -> str:
    text = command.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return text


def _format_text(template: str, values: Dict[str, object]) -> str:
    try:
        return template.format(**values)
    except KeyError as e:
        raise ValueError(f"命令模板缺少参数: {e.args[0]}")


def _positive_float(value, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} 必须是正数。") from e
    if parsed <= 0:
        raise ValueError(f"{name} 必须是正数。")
    return parsed


def _positive_int(value, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} 必须是正整数。") from e
    if parsed <= 0:
        raise ValueError(f"{name} 必须是正整数。")
    return parsed


def _truncate_output(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    marker = f"\n...（输出已截断，共 {len(text)} 字符）...\n"
    remaining = max(2, max_chars - len(marker))
    head = max(1, remaining * 2 // 3)
    tail = max(1, remaining - head)
    return text[:head] + marker + text[-tail:]


def _coerce_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _format_output_detail(stdout, stderr, max_chars: int) -> str:
    stdout_text = _truncate_output(_coerce_text(stdout).strip(), max_chars)
    stderr_text = _truncate_output(_coerce_text(stderr).strip(), max_chars)
    return (
        f"- stdout: {stdout_text or '（空）'}\n"
        f"- stderr: {stderr_text or '（空）'}"
    )


def _terminate_process(process) -> None:
    if isinstance(process, subprocess.Popen):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            return
        except (OSError, ProcessLookupError):
            pass
    terminate = getattr(process, "terminate", None)
    if callable(terminate):
        terminate()


def _kill_process(process) -> None:
    if isinstance(process, subprocess.Popen):
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return
        except (OSError, ProcessLookupError):
            pass
    kill = getattr(process, "kill", None)
    if callable(kill):
        kill()


def _terminate_and_reap(process) -> None:
    _terminate_process(process)
    wait = getattr(process, "wait", None)
    if not callable(wait):
        return
    try:
        wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        _kill_process(process)
        wait(timeout=1.0)


def _track_background_process(process) -> None:
    if isinstance(process, subprocess.Popen) and process.poll() is None:
        _BACKGROUND_PROCESSES[process.pid] = process


def _cleanup_background_processes() -> None:
    for pid, process in list(_BACKGROUND_PROCESSES.items()):
        if process.poll() is not None:
            _BACKGROUND_PROCESSES.pop(pid, None)
