"""
Parse sqlcmd output files (pipe-separated, '-W') into lists of result sets.

Each result set is a dict: {"columns": [...], "rows": [[...], ...]}.
A result set starts at a header line followed by a line made only of '-' and '|'.
"""
import re
from pathlib import Path

DASHES = re.compile(r"^-+(\|-+)*$")
NOISE = re.compile(r"^(Warning: Null value|Changed database context|\(\d+ rows? affected\)|Msg \d+|The statement has been terminated)")


def parse(path):
    lines = [l.rstrip("\n") for l in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()]
    lines = [l for l in lines if l.strip() and not NOISE.match(l.strip())]
    sets, i = [], 0
    while i < len(lines):
        if i + 1 < len(lines) and DASHES.match(lines[i + 1].strip()) and "|" in lines[i] or (
                i + 1 < len(lines) and DASHES.match(lines[i + 1].strip()) and lines[i + 1].count("|") == lines[i].count("|")):
            cols = lines[i].split("|")
            rows = []
            j = i + 2
            while j < len(lines):
                if j + 1 < len(lines) and DASHES.match(lines[j + 1].strip()) and lines[j + 1].count("|") == lines[j].count("|"):
                    break
                parts = lines[j].split("|")
                if len(parts) == len(cols):
                    rows.append(parts)
                j += 1
            sets.append({"columns": cols, "rows": rows})
            i = j
        else:
            i += 1
    return sets


def num(x):
    """'1234.5000' -> 1234.5 ; 'NULL' -> None"""
    if x is None:
        return None
    x = str(x).strip()
    if x in ("", "NULL"):
        return None
    try:
        return float(x) if any(c in x for c in ".eE") else int(x)
    except ValueError:
        return x


def as_dicts(rs):
    return [dict(zip(rs["columns"], r)) for r in rs["rows"]]
