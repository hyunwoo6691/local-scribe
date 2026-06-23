"""Notion output target (optional).

Creates a Notion page from a meeting result. Markdown -> Notion blocks conversion is
deliberately simple and robust (headings / bullets / paragraphs; table rows degrade to
paragraphs) — per spec we prefer "never breaks" over a perfect mapping. Any failure
(missing token/parent, SDK not installed, API error) raises and the pipeline turns it
into a graceful skip; the Obsidian note / transcript are unaffected.
"""
import re
from datetime import datetime
from typing import Optional

from ..models import MeetingResult

_MAX_RT = 2000      # Notion rich_text content cap
_MAX_CHILDREN = 100  # Notion blocks-per-request cap


class NotionUnavailable(RuntimeError):
    """Notion output can't run (no token/parent, SDK missing). Treated as a skip."""


def _clean(text: str) -> str:
    # Drop the most common inline markdown emphasis so it doesn't render literally.
    return re.sub(r"\*\*|__|`", "", text).strip()


def _rt(text: str) -> list:
    text = text or ""
    if not text:
        return [{"type": "text", "text": {"content": ""}}]
    return [{"type": "text", "text": {"content": text[i:i + _MAX_RT]}}
            for i in range(0, len(text), _MAX_RT)]


def _para(text: str) -> dict:
    return {"object": "block", "type": "paragraph", "paragraph": {"rich_text": _rt(text)}}


def _heading(level: int, text: str) -> dict:
    t = f"heading_{level}"
    return {"object": "block", "type": t, t: {"rich_text": _rt(text)}}


def _bullet(text: str) -> dict:
    return {"object": "block", "type": "bulleted_list_item",
            "bulleted_list_item": {"rich_text": _rt(text)}}


def _is_table_separator(s: str) -> bool:
    return bool(re.fullmatch(r"[\s|:\-]+", s)) and "-" in s


def markdown_to_blocks(md: str) -> list:
    """Convert summary markdown to a list of Notion block dicts (best-effort)."""
    blocks = []
    for raw in (md or "").splitlines():
        s = raw.strip()
        if not s:
            continue
        if _is_table_separator(s):
            continue
        if s.startswith("### "):
            blocks.append(_heading(3, _clean(s[4:])))
        elif s.startswith("## "):
            blocks.append(_heading(2, _clean(s[3:])))
        elif s.startswith("# "):
            blocks.append(_heading(1, _clean(s[2:])))
        elif s.startswith(("- ", "* ")):
            blocks.append(_bullet(_clean(s[2:])))
        else:
            blocks.append(_para(_clean(s)))
    return blocks


def _mmss(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


class NotionWriter:
    def __init__(self, token: str, parent_type: str, parent_id: str):
        self._token = token
        self._parent_type = parent_type
        self._parent_id = parent_id
        self._client = None

    @classmethod
    def from_config(cls, config: dict) -> "NotionWriter":
        try:
            import notion_client  # noqa: F401
        except Exception as e:
            raise NotionUnavailable(f"notion-client not installed ({e})")
        from ..config import get_api_key
        ncfg = ((config.get("output", {}) or {}).get("notion", {})) or {}
        token = get_api_key("NOTION_TOKEN", config.get("_source")) or ncfg.get("token")
        parent_id = ncfg.get("parent_id")
        parent_type = (ncfg.get("parent_type") or "page").lower()
        if not token:
            raise NotionUnavailable("Notion token not set (NOTION_TOKEN or output.notion.token)")
        if not parent_id:
            raise NotionUnavailable("output.notion.parent_id not set")
        return cls(token, parent_type, parent_id)

    def _get_client(self):
        if self._client is None:
            from notion_client import Client
            self._client = Client(auth=self._token)
        return self._client

    def write(self, result: MeetingResult, title: Optional[str], attendees: Optional[list],
              summary_model: str, transcription_model: str,
              speaker_segments: Optional[list[dict]] = None) -> str:
        client = self._get_client()
        dt = result.meta.start_time
        page_title = title or f"{dt.strftime('%Y-%m-%d')} Meeting"

        children = markdown_to_blocks(result.summary or "")
        children.append(_heading(2, "Transcript"))
        if speaker_segments:
            for s in speaker_segments:
                children.append(_para(
                    f"{s['speaker']} [{_mmss(s['start'])} - {_mmss(s['end'])}]: {s['text']}"))
        else:
            for c in result.transcript:
                children.append(_para(f"[{c.timestamp}] {c.speaker}: {c.text}"))

        if self._parent_type == "database":
            parent = {"database_id": self._parent_id}
            properties = self._db_properties(client, page_title, dt, attendees)
        else:
            parent = {"page_id": self._parent_id}
            properties = {"title": {"title": _rt(page_title)}}

        page = client.pages.create(parent=parent, properties=properties,
                                   children=children[:_MAX_CHILDREN])
        for i in range(_MAX_CHILDREN, len(children), _MAX_CHILDREN):
            client.blocks.children.append(block_id=page["id"],
                                          children=children[i:i + _MAX_CHILDREN])
        return page.get("url", "")

    def _db_properties(self, client, title: str, dt: datetime, attendees) -> dict:
        """Only set properties that actually exist in the target DB schema, so a
        mismatched DB never causes a hard failure. The title property is required."""
        schema = (client.databases.retrieve(self._parent_id) or {}).get("properties", {})
        props = {}
        for name, meta in schema.items():
            if meta.get("type") == "title":
                props[name] = {"title": _rt(title)}
                break
        for name, meta in schema.items():
            t = meta.get("type")
            low = name.lower()
            if t == "date" and low in ("date", "meeting date", "날짜"):
                props[name] = {"date": {"start": dt.strftime("%Y-%m-%d")}}
            elif t == "multi_select" and low in ("tags", "tag", "태그"):
                props[name] = {"multi_select": [{"name": "meeting"}]}
            elif t == "multi_select" and low in ("attendees", "participants", "참석자") and attendees:
                props[name] = {"multi_select": [{"name": a} for a in attendees if a]}
        return props
