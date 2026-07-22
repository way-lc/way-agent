import os
import tempfile
import unittest

from path_setup import ensure_src_path

ensure_src_path()

import skill_registry
from skill_registry import SkillRegistry
from shell_exec_tool import shell_exec


class SkillRegistryTest(unittest.TestCase):
    def _write_skill(self, directory, filename, content):
        path = os.path.join(directory, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def test_catalog_is_concise_and_details_are_loaded_separately(self):
        registry = SkillRegistry()

        catalog = registry.catalog_prompt()
        details = registry.load_details("file_server")

        self.assertIn("file_server", catalog)
        self.assertIn("启动本地文件服务", catalog)
        self.assertIn("调用具体 Tool", catalog)
        self.assertNotIn("具体 Action", catalog)
        self.assertNotIn("/Users/liuchong/workspace/bin/file_server.py", catalog)
        self.assertIn("/Users/liuchong/workspace/bin/file_server.py", details)
        self.assertIn("directory", details)
        self.assertIn("Tool 执行成功后", details)
        self.assertNotIn("Action 执行成功后", details)

    def test_registry_only_loads_skill_text_without_execution_dispatch(self):
        registry = SkillRegistry()

        self.assertFalse(hasattr(skill_registry, "FileServerExecutor"))
        self.assertFalse(hasattr(skill_registry, "ShellRunCmdTool"))
        self.assertTrue(callable(shell_exec))
        self.assertFalse(hasattr(registry, "run"))

    def test_loads_skill_definitions_from_markdown_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._write_skill(
                tmpdir,
                "demo.md",
                """---
name: demo_skill
title: 演示技能
usage: '{"topic": "主题"}'
---

## brief
这是一个只靠文本文件声明的演示技能。

## details
详细 Tool 说明会在 skill_load 时注入上下文。
""",
            )
            registry = SkillRegistry(skills_dir=tmpdir)

            catalog = registry.catalog_prompt()
            details = registry.load_details("demo_skill")

        self.assertIn("demo_skill", catalog)
        self.assertIn("这是一个只靠文本文件声明的演示技能", catalog)
        self.assertIn("详细 Tool 说明会在 skill_load 时注入上下文", details)

    def test_file_server_details_direct_model_to_call_shell_exec(self):
        registry = SkillRegistry()

        details = registry.load_details("file_server")

        self.assertIn("shell_exec", details)
        self.assertIn("python3 {serverfile} -d {directory} -p {port}", details)
        self.assertIn("后台启动文件服务", details)
        self.assertNotIn("shell_run_cmd", details)
        self.assertNotIn("skill_run", details)


if __name__ == "__main__":
    unittest.main()
