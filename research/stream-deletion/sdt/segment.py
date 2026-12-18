"""Split a model response into deletable units while keeping its layout.

A response becomes a list of ``Unit`` objects. Each unit is one sentence (or
one code block / heading) and remembers the line it came from and the line's
markdown prefix (bullet, number, quote marker), so a response with some
units deleted can be rebuilt with its structure intact.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

# Sentence end: end punctuation plus any closing quote, bracket or markdown
# emphasis, when followed by whitespace and a plausible sentence start.
_SENT_END = re.compile(r'[.!?]["\'”’)\]*_]*(?=\s+["\'“‘(\[*_]*[A-Z0-9])')
_PREFIX = re.compile(r'^(\s*(?:[-*+•]|\d+[.)]|>)\s+)')
_HEADING = re.compile(r'^\s*#{1,6}\s+')
_RULE = re.compile(r'^\s*([-*_]\s*){3,}$')
# Abbreviations that should not end a sentence.
_ABBREV = re.compile(r'\b(?:e\.g|i\.e|etc|vs|Dr|Mr|Mrs|Ms|St|No|approx|U\.S|a\.m|p\.m)\.$', re.I)


@dataclass
class Unit:
    text: str          # unit text without the line prefix
    line: int          # index of the source line
    prefix: str        # markdown prefix of the source line ('' if none)
    kind: str          # 'sentence' | 'heading' | 'code' | 'table' | 'rule'

    def to_dict(self):
        return asdict(self)


def _split_sentences(text: str) -> list[str]:
    text = text.strip()
    parts, start = [], 0
    for m in _SENT_END.finditer(text):
        parts.append(text[start:m.end()])
        start = m.end()
    parts.append(text[start:])
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # Re-join pieces wrongly split after an abbreviation.
        if out and _ABBREV.search(out[-1]):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def segment(response: str) -> list[Unit]:
    """Segment ``response`` into units (sentences, headings, code blocks)."""
    units: list[Unit] = []
    lines = response.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            # Whole fenced code block is one unit.
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            block = "\n".join(lines[i:j + 1])
            units.append(Unit(block, i, "", "code"))
            i = j + 1
            continue
        if not line.strip():
            i += 1
            continue
        if _RULE.match(line):
            units.append(Unit(line.strip(), i, "", "rule"))
            i += 1
            continue
        if line.lstrip().startswith("|"):
            # Markdown table: the whole table is one content unit.
            j = i
            while j + 1 < len(lines) and lines[j + 1].lstrip().startswith("|"):
                j += 1
            units.append(Unit("\n".join(lines[i:j + 1]), i, "", "table"))
            i = j + 1
            continue
        if _HEADING.match(line):
            units.append(Unit(line.strip(), i, "", "heading"))
            i += 1
            continue
        m = _PREFIX.match(line)
        prefix = m.group(1) if m else ""
        body = line[len(prefix):]
        # A short line that is only bold text works as a heading.
        if re.fullmatch(r'\s*\*\*[^*]+\*\*:?\s*', body) and len(body) < 90:
            units.append(Unit(body.strip(), i, prefix, "heading"))
            i += 1
            continue
        for s in _split_sentences(body):
            units.append(Unit(s, i, prefix, "sentence"))
        i += 1
    return units


def rebuild(units: list[Unit], keep: list[bool]) -> str:
    """Rebuild text from the kept units, preserving line structure."""
    by_line: dict[int, list[Unit]] = {}
    order: list[int] = []
    for u, k in zip(units, keep):
        if not k:
            continue
        if u.line not in by_line:
            by_line[u.line] = []
            order.append(u.line)
        by_line[u.line].append(u)
    out_lines = []
    prev_line = None
    for ln in order:
        us = by_line[ln]
        if us[0].kind in ("code", "table"):
            text = us[0].text
        else:
            text = us[0].prefix + " ".join(u.text for u in us)
        # Keep paragraph breaks where the original had a gap of lines.
        if prev_line is not None and ln - prev_line > 1:
            out_lines.append("")
        out_lines.append(text)
        prev_line = ln
    return "\n".join(out_lines).strip()


def n_tokens(text: str) -> int:
    """Whitespace token count (tokenizer-free proxy for length)."""
    return len(text.split())
