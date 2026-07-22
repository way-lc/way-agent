from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


WEEKDAYS_CN = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
DEFAULT_TIMEZONE = "Asia/Shanghai"


def now_iso8601(now: datetime = None, tz_name: str = DEFAULT_TIMEZONE) -> str:
    """Return a timezone-aware ISO 8601 timestamp with second precision."""
    tz = ZoneInfo(tz_name)
    if now is None:
        current = datetime.now(tz)
    elif now.tzinfo is None:
        current = now.replace(tzinfo=tz)
    else:
        current = now.astimezone(tz)
    return current.isoformat(timespec="seconds")


def normalize_iso8601(value: str, tz_name: str = DEFAULT_TIMEZONE) -> str:
    """Normalize stored timestamps, assigning the default timezone to legacy naive values."""
    if not value or not str(value).strip():
        return ""
    text = str(value).strip()
    parseable = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(parseable)
    except ValueError:
        return text
    tz = ZoneInfo(tz_name)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=tz)
    else:
        parsed = parsed.astimezone(tz)
    return parsed.isoformat(timespec="seconds")


def build_date_context(now: datetime = None, tz_name: str = DEFAULT_TIMEZONE) -> str:
    """Build current date context for prompts, anchored to a timezone."""
    tz = ZoneInfo(tz_name)
    if now is None:
        current = datetime.now(tz)
    elif now.tzinfo is None:
        current = now.replace(tzinfo=tz)
    else:
        current = now.astimezone(tz)

    today = current.date()
    yesterday = today - timedelta(days=1)
    tomorrow = today + timedelta(days=1)

    return "\n".join([
        "# 当前日期上下文",
        f"当前时区：{tz_name}",
        f"当前日期：{today.isoformat()}",
        f"当前时间：{current.strftime('%H:%M')}",
        f"星期：{_weekday_cn(today)}",
        "",
        "相对日期锚点：",
        f"- 昨天：{yesterday.isoformat()}（{_weekday_cn(yesterday)}）",
        f"- 今天：{today.isoformat()}（{_weekday_cn(today)}）",
        f"- 明天：{tomorrow.isoformat()}（{_weekday_cn(tomorrow)}）",
        "",
        "规则：用户提到今天、明天、昨天、本周等相对日期时，必须按以上日期理解；"
        "搜索实时信息时，应把相对日期改写为明确日期。",
    ])


def _weekday_cn(day) -> str:
    return WEEKDAYS_CN[day.weekday()]
