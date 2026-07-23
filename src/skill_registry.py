"""
Project-native skill registry for Way Agent.

Skills use two-stage loading:
  1. The system prompt exposes only a concise catalog from src/skills/*.md.
  2. The model calls skill_load to inject the detailed Tool guide, then
     follows that guide to call concrete Tools such as shell_exec.
"""

from dataclasses import dataclass
import os
import re
import sys
from typing import Dict, List, Optional

import yaml


def _default_skills_dir() -> str:
    candidates = [
        os.path.join(getattr(sys, "_MEIPASS", ""), "skills"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills"),
        os.path.join(os.path.dirname(sys.executable), "skills") if getattr(sys, "frozen", False) else "",
    ]
    for path in candidates:
        if path and os.path.isdir(path):
            return path
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills")


@dataclass(frozen=True)
class SkillDefinition:
    name: str
    title: str
    usage: str
    brief: str
    details: str
    metadata: Dict[str, object]


class SkillRegistry:
    """Registry for file-defined project skills."""

    def __init__(
        self,
        skills_dir: Optional[str] = None,
    ):
        self.skills_dir = skills_dir or _default_skills_dir()
        self._skills = self._load_skills(self.skills_dir)

    def catalog_prompt(self) -> str:
        lines = [
            "# Skills（两段式加载）",
            "你可以使用以下技能。system prompt 中只提供简洁描述；当需要使用某个技能时，先调用 `skill_load` 加载详细 Tool 说明，再按照说明调用具体 Tool。",
            "",
            "可用 Skills：",
        ]
        if not self._skills:
            lines.append("- 暂无可用 Skill。")
            return "\n".join(lines)

        for skill in self._skills.values():
            lines.append(f"- `{skill.name}`: {skill.brief} 参数摘要: `{skill.usage}`")
        return "\n".join(lines)

    def load_details(self, skill_name: str) -> str:
        skill = self._get(skill_name)
        return skill.details

    def match_request(self, user_input: str) -> Optional[str]:
        """Return the Skill whose title is explicitly present in the request."""
        normalized_input = self._normalize_match_text(user_input)
        if not normalized_input:
            return None
        for skill in self._skills.values():
            normalized_title = self._normalize_match_text(skill.title)
            if normalized_title and normalized_title in normalized_input:
                return skill.name
        return None

    def _get(self, skill_name: str) -> SkillDefinition:
        normalized = (skill_name or "").strip()
        if not normalized:
            raise ValueError("缺少 skill 参数。")
        skill = self._skills.get(normalized)
        if skill is None:
            raise ValueError(f"未知 Skill: {normalized}")
        return skill

    @staticmethod
    def _normalize_match_text(text: str) -> str:
        return re.sub(r"[\s，。！？、：；,.!?:;`'\"]+", "", str(text or "")).lower()

    @classmethod
    def _load_skills(cls, skills_dir: str) -> Dict[str, SkillDefinition]:
        if not os.path.isdir(skills_dir):
            return {}

        skills: Dict[str, SkillDefinition] = {}
        for filename in sorted(os.listdir(skills_dir)):
            if not filename.endswith(".md"):
                continue
            path = os.path.join(skills_dir, filename)
            skill = cls._load_skill_file(path)
            if skill.name in skills:
                raise ValueError(f"重复的 Skill 名称: {skill.name}")
            skills[skill.name] = skill
        return skills

    @classmethod
    def _load_skill_file(cls, path: str) -> SkillDefinition:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        metadata, body = cls._split_front_matter(raw)
        sections = cls._parse_sections(body)

        name = str(metadata.get("name") or "").strip()
        if not name:
            raise ValueError(f"Skill 文件缺少 name: {path}")
        title = str(metadata.get("title") or name).strip()
        usage = str(metadata.get("usage") or "{}").strip()
        brief = sections.get("brief", "").strip()
        details = sections.get("details", "").strip()
        if not brief:
            raise ValueError(f"Skill 文件缺少 ## brief: {path}")
        if not details:
            raise ValueError(f"Skill 文件缺少 ## details: {path}")

        return SkillDefinition(
            name=name,
            title=title,
            usage=usage,
            brief=brief,
            details=details,
            metadata=metadata,
        )

    @staticmethod
    def _split_front_matter(raw: str) -> tuple[Dict[str, object], str]:
        if not raw.startswith("---\n"):
            return {}, raw
        end = raw.find("\n---", 4)
        if end < 0:
            raise ValueError("Skill front matter 未闭合。")
        metadata_text = raw[4:end].strip()
        body = raw[end + 4:].lstrip()
        metadata = yaml.safe_load(metadata_text) or {}
        if not isinstance(metadata, dict):
            raise ValueError("Skill front matter 必须是 YAML object。")
        return metadata, body

    @staticmethod
    def _parse_sections(body: str) -> Dict[str, str]:
        sections: Dict[str, List[str]] = {}
        current = None
        for line in body.splitlines():
            stripped = line.strip().lower()
            if stripped in ("## brief", "## details"):
                current = stripped.replace("## ", "")
                sections[current] = []
                continue
            if current:
                sections[current].append(line)
        return {name: "\n".join(lines).strip() for name, lines in sections.items()}
