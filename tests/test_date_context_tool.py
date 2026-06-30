from datetime import datetime, timezone
import unittest

from path_setup import ensure_src_path

ensure_src_path()

from date_context_tool import build_date_context


class DateContextToolTest(unittest.TestCase):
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
