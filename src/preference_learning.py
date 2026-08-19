"""Rule-based extraction of user preferences (naming, style, frameworks).

Turns phrasing like "please use snake_case for variables" or "we use FastAPI
for the backend" into durable ``preference`` memory entries, so future
sessions already know the user's conventions without being told again.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Sentences / subjects that carry no durable preference; skip them.
GENERIC_SUBJECTS = frozenset(
    {
        "the tools",
        "your tools",
        "these tools",
        "those tools",
        "the tool",
        "the workspace",
        "common sense",
        "good judgment",
        "your best judgment",
        "only when necessary",
        "only when needed",
        "it",
        "them",
        "this",
        "that",
        "they",
        "you",
        "your",
    }
)

_NAMING = re.compile(
    r"\bsnake[-_ ]?case\b|\bkebab[-_ ]?case\b|\bpascal[-_ ]?case\b|"
    r"\bcamel[-_ ]?case\b|\bsnake\b|\bkebab\b|\bpascal\b|\bcamel\b|\bnaming\b|"
    r"\bvariable names?\b|\bfunction names?\b|\bclass names?\b|\bcase(s)?\b|"
    r"\bunderscore(s)?\b"
)
_STYLE = re.compile(
    r"\btype hints?\b|\bannotation(s)?\b|\bdocstring(s)?\b|\bformat(s|ting)?\b|"
    r"\bblack\b|\bruff\b|\bisort\b|\bline length\b|\btab(s)?\b|\bspace(s)?\b|"
    r"\bindent(ed|ation)?\b|\bquote(s|d)?\b|\bstyle(s)?\b|\bconvention(s)?\b|"
    r"\blint(ing)?\b|\bsort(ing|ed)?\b|\bcomment(s)?\b"
)
_FRAMEWORK = re.compile(
    r"\bframework(s)?\b|\blibrar(y|ies)\b|\bstack\b|\bfastapi\b|\bdjango\b|"
    r"\bflask\b|\breact\b|\bvue\b|\bsvelte\b|\bpytest\b|\bunittest\b|"
    r"\bpolars\b|\bpandas\b|\bsqlalchemy\b|\bsqlite\b|\bpostgres\b|\btorch\b|"
    r"\btensorflow\b|\bjax\b|\bnumpy\b|\bwebsocket(s)?\b|\bgrpc\b|\brest\b"
)

# (category of phrase, regex with ``subject`` group, output template,
#  require_category_keyword). The last flag keeps broad rules like ``using``
#  and ``keep`` from firing on ordinary chatter: they only save a preference
#  when the subject mentions a naming/style/framework keyword (or, for
#  ``keep``, a numeric bound like "20 lines").
_RULES: list[tuple[str, re.Pattern[str], str, bool]] = [
    (
        "prefer",
        re.compile(r"(?:i\s+)?prefer\s+(?P<subject>.+)$", re.IGNORECASE),
        "Prefer {subject}",
        False,
    ),
    (
        "do_not_use",
        re.compile(
            r"(?:please\s+)?(?:don't|do not|dont)\s+use\s+(?P<subject>.+)$",
            re.IGNORECASE,
        ),
        "Do not use {subject}",
        False,
    ),
    (
        "never_use",
        re.compile(r"never\s+use\s+(?P<subject>.+)$", re.IGNORECASE),
        "Do not use {subject}",
        False,
    ),
    (
        "avoid",
        re.compile(r"avoid\s+(?P<subject>.+)$", re.IGNORECASE),
        "Avoid {subject}",
        False,
    ),
    (
        "use",
        re.compile(
            r"(?:please\s+)?(?:always\s+|really\s+)?(?:i\s+)?"
            r"(?:want\s+you\s+to\s+)?use\s+(?P<subject>.+)$",
            re.IGNORECASE,
        ),
        "Use {subject}",
        False,
    ),
    (
        "we_use",
        re.compile(
            r"(?:we|our project|our codebase|the project|the team)\s+"
            r"(?:use|uses|are using|are standardizing on)\s+(?P<subject>.+)$",
            re.IGNORECASE,
        ),
        "Use {subject}",
        False,
    ),
    (
        "using",
        re.compile(r"\busing\s+(?P<subject>.+)$", re.IGNORECASE),
        "Use {subject}",
        True,
    ),
    (
        "keep",
        re.compile(r"keep\s+(?P<subject>.+)$", re.IGNORECASE),
        "Keep {subject}",
        True,
    ),
]

_MAX_SUBJECT_LEN = 120
_MAX_PREFERENCES = 10


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", (text or "").strip())
    parts = re.split(r"(?<=[.!?;])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def _clean_subject(subject: str) -> str:
    subject = re.sub(r"\s+", " ", subject or "").strip()
    subject = subject.rstrip(".,;!?")
    subject = subject.replace("`", "")
    subject = re.sub(r"^using\s+", "", subject)
    subject = re.sub(r"\s+", " ", subject).strip()
    return subject[: _MAX_SUBJECT_LEN]


def _is_generic(subject: str) -> bool:
    lowered = subject.strip().lower()
    return (
        lowered in GENERIC_SUBJECTS
        or len(subject) < 2
        or bool(re.match(r"^(it|them|this|that|those|they|you|your|the tools?)\b", lowered))
    )


def _categorize(subject: str) -> str:
    lowered = subject.lower()
    if _FRAMEWORK.search(lowered):
        return "framework"
    if _NAMING.search(lowered):
        return "naming"
    if _STYLE.search(lowered):
        return "style"
    return "preference"


def extract_preferences(texts: Iterable[str]) -> list[dict[str, str]]:
    """Extract normalized preference statements from user-provided text.

    Returns up to ``_MAX_PREFERENCES`` entries of the form
    ``{"category": ..., "content": ...}``, deduplicated within this call.
    """
    found: dict[str, dict[str, str]] = {}
    for text in texts:
        for sentence in _split_sentences(str(text)):
            if len(found) >= _MAX_PREFERENCES:
                return list(found.values())
            for _kind, pattern, template, require_keyword in _RULES:
                match = pattern.search(sentence)
                if not match:
                    continue
                subject = _clean_subject(match.group("subject"))
                if not subject or _is_generic(subject):
                    break
                category = _categorize(subject)
                if require_keyword and category == "preference":
                    if not (_kind == "keep" and re.search(r"\d", subject)):
                        break
                content = template.format(subject=subject)
                key = content.lower()
                if key not in found:
                    found[key] = {
                        "category": category,
                        "content": content,
                    }
                break
    return list(found.values())
