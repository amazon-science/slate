# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""
Deterministic argument matching for SLATE.

Decides whether an agent's tool call is the grounded call of a plan step. The
rules depend only on the ground-truth value, never on an LLM, so a trajectory
scores the same on every run and for every agent model:

  - identifiers / single tokens: equal after case-folding and trimming
  - numbers (also numeric strings such as "$29.99" or "15%"): equal to the cent (or 0.001%)
  - booleans (also "true"/"false" strings): equal
  - dates ("2023-09-15", "September 15, 2023", "09/15/2023", ...): same calendar date
  - short phrases (product names, reasons, ...): the content words of one contain
    those of the other, or they overlap by at least half
  - free text (sentences or 10+ words: messages, summaries): any non-empty text
  - lists: same length, elements matched one-to-one in any order
  - dicts: every ground-truth key present and matching

Extra arguments the agent passes are ignored; every ground-truth argument must
be present unless its value is empty (None, "", [], {}).
"""

from __future__ import annotations

import ast
import re
from datetime import datetime
from typing import Any

_JSON_CONSTANTS = {"true": True, "false": False, "null": None}

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%d %B %Y",
    "%d %b %Y",
)
_DATETIME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})(:\d{2})?(\.\d+)?(Z|[+-]\d{2}:?\d{2})?$")
_NUMBER_RE = re.compile(r"^[$€£]?\s*-?\d[\d,]*(\.\d+)?\s*%?$")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset("a an the and or of for to in on with by at from is are be".split())


# ---------------------------------------------------------------------------
# Tool-call parsing
# ---------------------------------------------------------------------------


def parse_tool_call(tool_call: str) -> tuple[str | None, dict[str, Any]]:
    """Parse 'tool_name(arg1='val1', arg2=123)' into (name, {args}).

    Returns (None, {}) if the string is not a call.
    """
    tool_call = (tool_call or "").strip()
    name_match = re.match(r"^([a-zA-Z0-9_]+)\(", tool_call)
    if not name_match:
        return None, {}

    tool_name = name_match.group(1)
    parsed = _parse_call_literal(tool_call)
    if parsed is not None and parsed[0] == tool_name:
        return parsed

    # Fallback for calls that are not valid Python literals (e.g. unquoted placeholders).
    args_str = tool_call[len(tool_name) + 1 : -1]  # Strip name( and )

    arguments: dict[str, Any] = {}
    pattern = r"([a-zA-Z0-9_]+)=(?:'([^']*?)'|\"([^\"]*?)\"|(True|False|None|\d+(?:\.\d+)?))"

    for match in re.finditer(pattern, args_str):
        arg_name = match.group(1)
        if match.group(2) is not None:
            arguments[arg_name] = match.group(2)
        elif match.group(3) is not None:
            arguments[arg_name] = match.group(3)
        else:
            raw = match.group(4)
            if raw == "True":
                arguments[arg_name] = True
            elif raw == "False":
                arguments[arg_name] = False
            elif raw == "None":
                arguments[arg_name] = None
            elif "." in raw:
                arguments[arg_name] = float(raw)
            else:
                arguments[arg_name] = int(raw)

    return tool_name, arguments


def _parse_call_literal(tool_call: str) -> tuple[str, dict[str, Any]] | None:
    """Parse a keyword-only call whose argument values are literals.

    Handles strings containing commas/parentheses, lists, dicts, and both Python
    (True/False/None) and JSON (true/false/null) constants. Returns None when the
    string is not such a call, so the caller can fall back to the regex parser.
    """
    try:
        node = ast.parse(tool_call, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
        return None

    def value(n: ast.AST) -> Any:
        if isinstance(n, ast.Name) and n.id in _JSON_CONSTANTS:
            return _JSON_CONSTANTS[n.id]
        if isinstance(n, ast.List):
            return [value(x) for x in n.elts]
        if isinstance(n, ast.Dict):
            return {value(k): value(v) for k, v in zip(n.keys, n.values) if k is not None}
        return ast.literal_eval(n)

    try:
        return node.func.id, {kw.arg: value(kw.value) for kw in node.keywords if kw.arg}
    except (ValueError, TypeError, SyntaxError):
        return None


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def arguments_match(args: dict[str, Any], gold: dict[str, Any]) -> bool:
    """True if `args` supplies every ground-truth argument with a matching value."""
    for key, gold_value in gold.items():
        if _is_empty(gold_value) and _is_empty(args.get(key)):
            continue
        if key not in args or not values_match(args[key], gold_value):
            return False
    return True


def values_match(value: Any, gold: Any) -> bool:
    """True if an agent-supplied value matches a ground-truth value (rules in module doc)."""
    if _is_empty(gold):
        return _is_empty(value)
    if isinstance(gold, bool):
        return _as_bool(value) is gold
    if isinstance(gold, (int, float)):
        return _numbers_match(_as_number(value), float(gold))
    if isinstance(gold, dict):
        return isinstance(value, dict) and arguments_match(value, gold)
    if isinstance(gold, list):
        return _lists_match(value, gold)
    if isinstance(gold, str):
        return _strings_match(value, gold)
    return value == gold


def is_free_text(text: str) -> bool:
    """Prose such as messages and summaries: sentence punctuation, or 10+ words."""
    words = text.split()
    return len(words) >= 10 or (len(words) >= 6 and bool(re.search(r"[.!?\n:;]", text)))


def _strings_match(value: Any, gold: str) -> bool:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        gold_num = _as_number(gold)
        return gold_num is not None and _numbers_match(float(value), gold_num)
    if isinstance(value, bool):
        return _as_bool(gold) is value
    if not isinstance(value, str):
        return False

    if is_free_text(gold):
        return bool(value.strip())

    gold_date, value_date = _as_date(gold), _as_date(value)
    if gold_date is not None:
        if value_date is None:
            return _norm(value) == _norm(gold)
        same_time = gold_date[1] is None or value_date[1] is None or gold_date[1] == value_date[1]
        return gold_date[0] == value_date[0] and same_time

    gold_num = _as_number(gold)
    if gold_num is not None:
        return _numbers_match(_as_number(value), gold_num)

    if _norm(value) == _norm(gold):
        return True
    if len(gold.split()) == 1:  # identifiers, codes, enums: exact (case-insensitive)
        return False

    gold_words, value_words = _content_words(gold), _content_words(value)
    if not gold_words or not value_words:
        return False
    if gold_words <= value_words or value_words <= gold_words:
        return True
    return len(gold_words & value_words) / len(gold_words | value_words) >= 0.5


def _lists_match(value: Any, gold: list[Any]) -> bool:
    if not isinstance(value, list):
        return len(gold) == 1 and values_match(value, gold[0])
    if all(isinstance(g, str) and is_free_text(g) for g in gold):
        return any(isinstance(v, str) and v.strip() for v in value)
    if len(value) != len(gold):
        return False
    remaining = list(value)
    for g in gold:  # greedy one-to-one assignment, order-insensitive
        hit = next((i for i, v in enumerate(remaining) if values_match(v, g)), None)
        if hit is None:
            return False
        remaining.pop(hit)
    return True


def _is_empty(v: Any) -> bool:
    return v is None or v == "" or v == [] or v == {}


def _norm(s: str) -> str:
    return " ".join(s.strip().strip("'\"").casefold().split())


def _content_words(s: str) -> set[str]:
    return {w for w in _WORD_RE.findall(s.casefold()) if w not in _STOPWORDS}


def _as_bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().casefold() in ("true", "false", "yes", "no"):
        return v.strip().casefold() in ("true", "yes")
    return None


def _as_number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and _NUMBER_RE.match(v.strip()):
        return float(re.sub(r"[^\d.\-]", "", v))
    return None


def _numbers_match(a: float | None, b: float) -> bool:
    return a is not None and abs(a - b) <= max(0.005, 1e-5 * abs(b))


def _as_date(s: str) -> tuple[str, str | None] | None:
    """('YYYY-MM-DD', 'HH:MM' or None) for a date string, else None."""
    s = s.strip()
    m = _DATETIME_RE.match(s)
    if m:
        return m.group(1), m.group(2)
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d"), None
        except ValueError:
            continue
    return None
