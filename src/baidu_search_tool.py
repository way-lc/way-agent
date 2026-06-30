import html
import re
from typing import Callable, List, Optional
from urllib.parse import quote
from urllib.request import Request, urlopen


BAIDU_SEARCH_URL = "https://www.baidu.com/s?wd={query}"


def baidu_search(
    query: str,
    max_results: int = 5,
    timeout: int = 8,
    opener: Optional[Callable] = None,
) -> str:
    """Run a simple Baidu HTML search and return a compact text summary."""
    query = (query or "").strip()
    if not query:
        return "百度搜索失败：缺少 query 参数。"

    opener = opener or urlopen
    url = BAIDU_SEARCH_URL.format(query=quote(query))
    request = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )

    try:
        with opener(request, timeout=timeout) as response:
            body = response.read()
    except Exception as e:
        return f"百度搜索失败：{e}"

    page = body.decode("utf-8", errors="replace")
    results = _extract_results(page, max_results=max_results)
    if not results:
        return f"未解析到百度搜索结果。请求地址：{url}"

    lines = [f"百度搜索：{query}", f"请求地址：{url}"]
    for i, item in enumerate(results, start=1):
        lines.append(f"{i}. {item['title']}")
        if item["snippet"]:
            lines.append(f"   摘要：{item['snippet']}")
        if item["url"]:
            lines.append(f"   链接：{item['url']}")
    return "\n".join(lines)


def _extract_results(page: str, max_results: int) -> List[dict]:
    anchors = list(re.finditer(
        r"<h3[^>]*>.*?<a[^>]+href=[\"'](?P<href>[^\"']+)[\"'][^>]*>(?P<title>.*?)</a>.*?</h3>",
        page,
        flags=re.IGNORECASE | re.DOTALL,
    ))
    results: List[dict] = []
    for index, anchor in enumerate(anchors):
        next_start = anchors[index + 1].start() if index + 1 < len(anchors) else len(page)
        following_html = page[anchor.end():next_start]
        item = _parse_anchor_result(anchor, following_html)
        if item["title"]:
            results.append(item)
        if len(results) >= max_results:
            break
    return results


def _parse_anchor_result(anchor: re.Match, following_html: str) -> dict:
    snippet_match = re.search(
        r"<(?:div|span)[^>]+class=[\"'][^\"']*(?:abstract|content-right|c-span-last)[^\"']*[\"'][^>]*>"
        r"(?P<snippet>.*?)</(?:div|span)>",
        following_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return {
        "title": _clean_text(anchor.group("title")),
        "url": html.unescape(anchor.group("href")).strip(),
        "snippet": _clean_text(snippet_match.group("snippet")) if snippet_match else "",
    }


def _clean_text(value: str) -> str:
    value = re.sub(r"<[^>]+>", "", value)
    value = html.unescape(value)
    return re.sub(r"\s+", " ", value).strip()
