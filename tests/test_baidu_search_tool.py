import unittest

from path_setup import ensure_src_path

ensure_src_path()

from baidu_search_tool import baidu_search


class FakeResponse:
    def __init__(self, body: str):
        self.body = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return self.body


class FakeOpener:
    def __init__(self, body: str):
        self.body = body
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append((request, timeout))
        return FakeResponse(self.body)


class BaiduSearchToolTest(unittest.TestCase):
    def test_builds_baidu_search_url_and_extracts_results(self):
        html = """
        <html><body>
          <div class="result">
            <h3 class="t"><a href="https://example.com/a">特朗普最新消息</a></h3>
            <div class="c-abstract">这里是第一条摘要。</div>
          </div>
          <div class="result">
            <h3 class="t"><a href="https://example.com/b">特朗普新闻第二条</a></h3>
            <span class="content-right_8Zs40">这里是第二条摘要。</span>
          </div>
        </body></html>
        """
        opener = FakeOpener(html)

        output = baidu_search("特朗普", max_results=2, opener=opener)

        request, timeout = opener.requests[0]
        self.assertEqual(request.full_url, "https://www.baidu.com/s?wd=%E7%89%B9%E6%9C%97%E6%99%AE")
        self.assertEqual(timeout, 8)
        self.assertIn("1. 特朗普最新消息", output)
        self.assertIn("这里是第一条摘要。", output)
        self.assertIn("https://example.com/a", output)
        self.assertIn("2. 特朗普新闻第二条", output)

    def test_returns_clear_message_when_no_result_blocks_exist(self):
        opener = FakeOpener("<html><body>没有标准结果</body></html>")

        output = baidu_search("不存在的关键词", opener=opener)

        self.assertIn("未解析到百度搜索结果", output)


if __name__ == "__main__":
    unittest.main()
