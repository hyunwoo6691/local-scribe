"""Load summary rules from file, creating default if absent."""
import os
from pathlib import Path

DEFAULT_RULES = """\
# LocalScribe summary rules

## 언어 규칙
- 한국어 미팅 → 한국어 전사 + 영어 요약
- 영어 미팅 → 영어 전사 + 영어 요약
- 혼합 언어 → 주요 언어 기준으로 처리

## 요약 포맷
반드시 아래 섹션을 순서대로 포함할 것:
1. **Meeting Overview** — 2~3문장, 미팅 목적과 결과 요약
2. **Key Discussion Points** — 주요 논의 항목 bullet list
3. **Action Items** — 담당자 + 내용 + 기한 표 형식
4. **Decisions Made** — 확정된 결정사항 bullet list
5. **Follow-up Required** — 다음 미팅 전 확인이 필요한 항목

## 주의사항
- 기술 용어(beamforming, photoacoustic, diarization 등)는 번역하지 말 것
- Action Item에는 반드시 담당자 이름을 명시할 것
- 불확실한 내용은 요약에 포함하지 말 것

## Action Item 마감일 규칙
- 마감일(기한)은 회의에서 **명시적으로 언급된 경우에만** 채운다. 추측·추론으로 날짜를 만들어내지 말 것.
- 마감일이 언급되지 않았으면 기한 칸을 정확히 `—` 로 둘 것 (날짜를 지어내지 않는다).
- "불확실한 내용은 포함하지 말 것" 규칙은 **마감일 칸에도 동일하게 적용**된다 — 확실하지 않으면 `—`.
"""


def load_rules(rules_file: str) -> str:
    """
    Load summary rules from path. Expands ~.
    Creates file with default template if it does not exist.
    Returns rules string.
    """
    path = Path(rules_file).expanduser()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(DEFAULT_RULES, encoding="utf-8")
    return path.read_text(encoding="utf-8")
