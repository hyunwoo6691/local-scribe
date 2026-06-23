"""Deterministic resolution of relative-date tokens emitted by the summarizer.

The model is instructed NOT to do date arithmetic; instead it wraps relative deadline
expressions as `{{REL:<expression>}}` tokens. This module replaces each token with an
absolute YYYY-MM-DD date computed from the meeting date, so date math is deterministic
and free of the model's off-by-one / weekday errors.

Resolved dates are always on or after the meeting date. Expressions that can't be
interpreted are left visible as `(<expression>)` rather than guessed.
"""
import re
from datetime import datetime, timedelta

_TOKEN = re.compile(r"\{\{REL:(.*?)\}\}")

# weekday name -> Monday=0 .. Sunday=6
_WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
    "월요일": 0, "화요일": 1, "수요일": 2, "목요일": 3,
    "금요일": 4, "토요일": 5, "일요일": 6,
}


def _this_weekday(meeting_date: datetime, target: int) -> datetime:
    """Nearest occurrence of `target` weekday on or after the meeting date."""
    return meeting_date + timedelta(days=(target - meeting_date.weekday()) % 7)


def _next_weekday(meeting_date: datetime, target: int) -> datetime:
    """The `target` weekday in the week after the meeting date's week (week starts Mon)."""
    next_monday = meeting_date + timedelta(days=(7 - meeting_date.weekday()))
    return next_monday + timedelta(days=target)


def _find_weekday(s: str, s_nospace: str):
    for name, idx in _WEEKDAYS.items():
        if name.isascii():
            if re.search(rf"\b{name}\b", s):
                return idx
        elif name in s_nospace:
            return idx
    return None


def _interpret(expr: str, meeting_date: datetime):
    """Return a datetime for a relative expression, or None if not understood."""
    s = expr.strip().lower()
    s_nospace = s.replace(" ", "")

    if s == "today" or "오늘" in s_nospace:
        return meeting_date
    if "dayaftertomorrow" in s_nospace or "모레" in s_nospace:
        return meeting_date + timedelta(days=2)
    if s == "tomorrow" or "내일" in s_nospace:
        return meeting_date + timedelta(days=1)

    m = re.search(r"in\s+(\d+)\s+days?", s) or re.search(r"(\d+)\s*일\s*후", expr)
    if m:
        return meeting_date + timedelta(days=int(m.group(1)))

    target = _find_weekday(s, s_nospace)
    if target is not None:
        is_next = ("next" in s) or ("다음" in s_nospace)
        return _next_weekday(meeting_date, target) if is_next else _this_weekday(meeting_date, target)

    if "endofweek" in s_nospace or "endofthisweek" in s_nospace:
        return _this_weekday(meeting_date, 4)  # Friday (end of work week)
    if "주말" in s_nospace:
        return _this_weekday(meeting_date, 5)  # Saturday (weekend)
    if "nextweek" in s_nospace or "다음주" in s_nospace:
        return meeting_date + timedelta(days=7)

    return None


def resolve(text: str, meeting_date: datetime) -> str:
    """Replace every {{REL:...}} token in `text` with an absolute YYYY-MM-DD date.

    Text without tokens (including '—' deadlines) is returned unchanged.
    """
    def _repl(match: re.Match) -> str:
        expr = match.group(1).strip()
        resolved = _interpret(expr, meeting_date)
        if resolved is None:
            return f"({expr})"
        return resolved.strftime("%Y-%m-%d")

    return _TOKEN.sub(_repl, text)
