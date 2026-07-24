import unittest

from path_setup import ensure_src_path

ensure_src_path()

from llm_provider import (
    AnthropicProvider,
    DeepSeekProvider,
    OllamaProvider,
    OpenAIProvider,
)


class _FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return []


class _FakeOpenAIClient:
    def __init__(self):
        self.completions = _FakeCompletions()
        self.chat = type("Chat", (), {"completions": self.completions})()


class _FakeStream:
    text_stream = ()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeAnthropicMessages:
    def __init__(self):
        self.calls = []

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeStream()


class LLMProviderTest(unittest.TestCase):
    @staticmethod
    def _provider(provider_type, client):
        provider = provider_type.__new__(provider_type)
        provider.client = client
        provider.model = "test-model"
        provider.max_tokens = 10
        provider.temperature = 0.1
        return provider

    def test_deepseek_disables_auto_search_when_external_access_is_forbidden(self):
        client = _FakeOpenAIClient()
        provider = self._provider(DeepSeekProvider, client)

        self.assertEqual(list(provider.generate([], allow_external=False)), [])

        self.assertNotIn("extra_body", client.completions.calls[0])

    def test_deepseek_keeps_auto_search_enabled_by_default(self):
        client = _FakeOpenAIClient()
        provider = self._provider(DeepSeekProvider, client)

        self.assertEqual(list(provider.generate([])), [])

        self.assertEqual(client.completions.calls[0]["extra_body"], {
            "search_mode": "auto",
            "enable_search": "true",
        })

    def test_non_deepseek_providers_do_not_forward_allow_external(self):
        cases = (
            (OpenAIProvider, _FakeOpenAIClient(), "completions"),
            (OllamaProvider, _FakeOpenAIClient(), "completions"),
            (AnthropicProvider, type("Client", (), {"messages": _FakeAnthropicMessages()})(), "messages"),
        )

        for provider_type, client, client_part in cases:
            with self.subTest(provider_type=provider_type.__name__):
                provider = self._provider(provider_type, client)
                self.assertEqual(list(provider.generate([], allow_external=False)), [])
                if client_part == "completions":
                    call = client.completions.calls[0]
                else:
                    call = client.messages.calls[0]
                self.assertNotIn("allow_external", call)


if __name__ == "__main__":
    unittest.main()
