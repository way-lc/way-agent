"""
Generic local command runner for Way Agent actions and skills.

The tool intentionally uses argv lists instead of shell=True. String commands are
split with shlex before execution.
"""

import os
import shlex
import socket
import subprocess
from typing import Callable, Dict, List, Optional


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
    background: bool = True,
    success_template: Optional[str] = None,
    template_values: Optional[Dict[str, object]] = None,
    starter: Optional[Callable[..., subprocess.Popen]] = None,
) -> str:
    """Run a local command and return a concise text result."""
    values: Dict[str, object] = dict(template_values or {})
    cmd_template = cmd if cmd is not None else command
    if cmd_template is None:
        cmd_template = raw
    if not cmd_template:
        raise ValueError("缺少 cmd 参数。")

    cwd_value = _format_text(cwd or os.getcwd(), values)
    cwd_value = os.path.abspath(os.path.expanduser(cwd_value))
    cmd_parts, use_shell = _format_cmd(cmd_template, values)
    popen = starter or subprocess.Popen

    if background:
        process = popen(
            cmd_parts,
            cwd=cwd_value,
            shell=use_shell,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        cmd_text = cmd_parts if isinstance(cmd_parts, str) else " ".join(shlex.quote(part) for part in cmd_parts)
        values.update({
            "pid": process.pid,
            "cwd": cwd_value,
            "local_ip": _get_local_ip(),
            "cmd": cmd_text,
        })
        template = success_template or _default_background_template(cmd_parts)
        return _format_text(template, values)

    process = popen(
        cmd_parts,
        cwd=cwd_value,
        shell=use_shell,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=False,
    )
    stdout, stderr = process.communicate()
    return_code = getattr(process, "returncode", 0)
    values.update({
        "cwd": cwd_value,
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
        "returncode": return_code,
        "local_ip": _get_local_ip(),
    })
    if return_code != 0:
        raise ValueError(
            "命令执行失败。\n"
            f"- 退出码: {return_code}\n"
            f"- stderr: {stderr.strip()}"
        )
    if success_template:
        return _format_text(success_template, values)
    return (
        "命令执行完成。\n"
        f"- stdout: {stdout.strip() or '（空）'}\n"
        f"- stderr: {stderr.strip() or '（空）'}"
    )


def _default_background_template(cmd_parts) -> str:
    lines = [
        "命令已后台启动。",
        "- PID={pid}",
        "- 工作目录: {cwd}",
        "- 本机 IP: {local_ip}",
        "- 命令: {cmd}",
    ]
    port = _extract_option(cmd_parts, "-p") or _extract_option(cmd_parts, "--port")
    if port:
        lines.extend([
            f"- 本机访问: http://localhost:{port}",
            f"- 局域网访问: http://{{local_ip}}:{port}",
        ])
    return "\n".join(lines)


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
    return any(token in command for token in ("&&", "||", "|", ";", ">", "<", "&"))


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
