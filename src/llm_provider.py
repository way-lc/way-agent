import os
import shutil
import sys
from abc import ABC, abstractmethod
from typing import Dict, Generator, Optional

import yaml


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, messages: list, **kwargs) -> Generator[str, None, None]:
        pass

    @abstractmethod
    def get_name(self) -> str:
        pass


class DeepSeekProvider(LLMProvider):
    def __init__(self, config: Dict):
        from openai import OpenAI
        api_key = config.get("api_key") or os.getenv("DEEPSEEK_API_KEY")
        base_url = config.get("base_url") or "https://api.deepseek.com"
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        self.model = config.get("model", "deepseek-v4-flash")
        self.max_tokens = config.get("max_tokens", 4096)
        self.temperature = config.get("temperature", 0.7)

    def generate(self, messages: list, **kwargs) -> Generator[str, None, None]:
        allow_external = kwargs.pop("allow_external", True)
        request = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
            **kwargs,
        }
        if allow_external:
            request["extra_body"] = {
                "search_mode": "auto",
                "enable_search": "true",
            }
        response = self.client.chat.completions.create(**request)
        for chunk in response:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

    def get_name(self) -> str:
        return "deepseek"


class OpenAIProvider(LLMProvider):
    def __init__(self, config: Dict):
        from openai import OpenAI
        self.client = OpenAI(
            api_key=config.get("api_key") or os.getenv("OPENAI_API_KEY"),
            base_url=config.get("base_url")
        )
        self.model = config.get("model", "gpt-4o-mini")
        self.max_tokens = config.get("max_tokens", 4096)
        self.temperature = config.get("temperature", 0.7)

    def generate(self, messages: list, **kwargs) -> Generator[str, None, None]:
        kwargs.pop("allow_external", None)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=True,
            **kwargs
        )
        for chunk in response:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def get_name(self) -> str:
        return "openai"


class AnthropicProvider(LLMProvider):
    def __init__(self, config: Dict):
        from anthropic import Anthropic
        self.client = Anthropic(
            api_key=config.get("api_key") or os.getenv("ANTHROPIC_API_KEY")
        )
        self.model = config.get("model", "claude-3-sonnet-20240229")
        self.max_tokens = config.get("max_tokens", 4096)
        self.temperature = config.get("temperature", 0.7)

    def generate(self, messages: list, **kwargs) -> Generator[str, None, None]:
        kwargs.pop("allow_external", None)
        system_prompt = ""
        anthropic_messages = []
        
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            else:
                anthropic_messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })

        with self.client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=anthropic_messages,
            **kwargs
        ) as stream:
            for text in stream.text_stream:
                yield text

    def get_name(self) -> str:
        return "anthropic"


class OllamaProvider(LLMProvider):
    def __init__(self, config: Dict):
        from openai import OpenAI
        self.client = OpenAI(
            base_url=config.get("base_url", "http://localhost:11434/v1"),
            api_key="ollama"
        )
        self.model = config.get("model", "llama3")
        self.max_tokens = config.get("max_tokens", 4096)
        self.temperature = config.get("temperature", 0.7)

    def generate(self, messages: list, **kwargs) -> Generator[str, None, None]:
        kwargs.pop("allow_external", None)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=True,
            **kwargs
        )
        for chunk in response:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def get_name(self) -> str:
        return "ollama"


class ProviderFactory:
    _providers = {
        "deepseek": DeepSeekProvider,
        "openai": OpenAIProvider,
        "anthropic": AnthropicProvider,
        "ollama": OllamaProvider
    }

    @classmethod
    def create(cls, provider_name: str, config: Dict) -> LLMProvider:
        if provider_name not in cls._providers:
            raise ValueError(f"Unsupported provider: {provider_name}")
        return cls._providers[provider_name](config)

    @classmethod
    def get_supported_providers(cls) -> list:
        return list(cls._providers.keys())


def _is_dev_mode() -> bool:
    """开发模式判断：设置环境变量 WAYAGENT_DEV=1 或未打包时自动为开发模式。"""
    import sys
    if os.environ.get("WAYAGENT_DEV", "") == "1":
        return True
    # PyInstaller 打包后 sys.frozen=True，未打包即开发模式
    return not getattr(sys, "frozen", False)


def get_project_dir() -> str:
    """返回运行源码目录（llm_provider.py 所在目录）。"""
    return os.path.dirname(os.path.abspath(__file__))


def get_bundled_resource_path(filename: str) -> str:
    """Return a bundled resource path for both dev and PyInstaller builds."""
    candidates = [
        os.path.join(getattr(sys, "_MEIPASS", ""), filename),
        os.path.join(get_project_dir(), filename),
        os.path.join(os.path.dirname(sys.executable), filename) if getattr(sys, "frozen", False) else "",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return os.path.join(get_project_dir(), filename)


def get_user_data_dir() -> str:
    """返回用户数据目录（打包后 app 使用）。"""
    if os.name == "posix":
        return os.path.expanduser("~/Library/Application Support/WayAgent")
    elif os.name == "nt":
        return os.path.join(os.environ.get("APPDATA", ""), "WayAgent")
    return os.path.expanduser("~/.WayAgent")


def get_app_dir() -> str:
    """
    返回当前运行环境的数据根目录：
    - 开发模式：src 目录（config.yaml 与源码同级）
    - 生产模式：~/Library/Application Support/WayAgent/
    """
    if _is_dev_mode():
        return get_project_dir()
    return get_user_data_dir()


def get_config_path() -> str:
    """返回当前环境下的 config.yaml 完整路径。"""
    app_dir = get_app_dir()
    os.makedirs(app_dir, exist_ok=True)
    return os.path.join(app_dir, "config.yaml")


def load_config(config_path: str = None) -> Dict:
    """
    加载配置文件。
    - 开发模式：直接读 src/config.yaml
    - 生产模式：读用户数据目录；首次运行时从项目内置 config.yaml 复制初始化
    """
    if config_path is None:
        config_path = get_config_path()

    # 生产模式下，用户数据目录不存在配置时，从内置模板复制
    if not os.path.exists(config_path) and not _is_dev_mode():
        bundled = get_bundled_resource_path("config.yaml")
        if os.path.exists(bundled):
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            shutil.copy2(bundled, config_path)
        else:
            _write_minimal_config(config_path)

    if not os.path.exists(config_path):
        _write_minimal_config(config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # 补全必要顶层 key
    cfg.setdefault("current_provider", "deepseek")
    cfg.setdefault("providers", {})
    app_defaults = {
        "max_history": 20,
        "system_prompt": "你是一个友好的个人助手，帮助用户完成各种任务。",
    }
    cfg.setdefault("app", app_defaults)
    for k, v in app_defaults.items():
        cfg["app"].setdefault(k, v)

    # 将 conversation_dir 解析为绝对路径，相对路径以 config 文件所在目录为基准
    conv_dir = cfg["app"].get("conversation_dir", "conversations")
    if not os.path.isabs(conv_dir):
        conv_dir = os.path.join(os.path.dirname(config_path), conv_dir)
    cfg["app"]["conversation_dir"] = os.path.normpath(conv_dir)

    return cfg


def _write_minimal_config(path: str) -> None:
    """写入最小可用配置（仅在找不到任何 config.yaml 时兜底使用）。"""
    conversation_dir = "../conversations" if _is_dev_mode() else "./conversations"
    minimal = {
        "current_provider": "deepseek",
        "providers": {
            "deepseek": {
                "api_key": "",
                "model": "deepseek-v4-flash",
                "base_url": "https://api.deepseek.com/v1",
                "max_tokens": 4096,
                "temperature": 0.7,
            }
        },
        "app": {
            "conversation_dir": conversation_dir,
            "max_history": 20,
            "system_prompt": "你是一个友好的个人助手，帮助用户完成各种任务。",
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(minimal, f, default_flow_style=False, allow_unicode=True)


def save_config(config: Dict, config_path: str = None) -> None:
    if config_path is None:
        config_path = get_config_path()
    
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
