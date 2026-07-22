from datetime import datetime, timedelta, timezone
import unittest

from path_setup import ensure_src_path

ensure_src_path()

from date_context_tool import (
    build_date_context,
    normalize_iso8601,
    now_iso8601,
)


class DateContextToolTest(unittest.TestCase):
    def test_now_iso8601_uses_shanghai_timezone_with_seconds(self):
        fixed_now = datetime(2026, 7, 22, 2, 15, 30, tzinfo=timezone.utc)

        timestamp = now_iso8601(now=fixed_now)

        self.assertEqual(timestamp, "2026-07-22T10:15:30+08:00")

    def test_normalize_iso8601_adds_timezone_to_legacy_naive_value(self):
        timestamp = normalize_iso8601("2026-07-22T10:15:30")

        parsed = datetime.fromisoformat(timestamp)
        self.assertEqual(timestamp, "2026-07-22T10:15:30+08:00")
        self.assertEqual(parsed.utcoffset(), timedelta(hours=8))

    def test_builds_chinese_date_context_for_relative_dates(self):
        fixed_now = datetime(2026, 6, 29, 9, 30, tzinfo=timezone.utc)

        context = build_date_context(now=fixed_now, tz_name="Asia/Shanghai")

        self.assertIn("# 当前日期上下文", context)
        self.assertIn("当前时区：Asia/Shanghai", context)
        self.assertIn("当前日期：2026-06-29", context)
        self.assertIn("星期：星期一", context)
        self.assertIn("昨天：2026-06-28（星期日）", context)
        self.assertIn("今天：2026-06-29（星期一）", context)
        self.assertIn("明天：2026-06-30（星期二）", context)
        self.assertIn("搜索实时信息时，应把相对日期改写为明确日期", context)


if __name__ == "__main__":
    unittest.main()
