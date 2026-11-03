"""
Scores the labelled sample of the partner-name resolution (Table "Evaluation of the partner-name resolution").

Input : data/er_annotation_sample.xlsx (column F filled with Same / Different / Unsure by the annotator; another
        path can be given as the first argument), data/er_annotation_key.csv, data/er_annotation_strata.csv
        (all written by src/er_sample.py)
Output: results/er_scores.txt
  P strata: precision of the merges = Same / (Same + Different), with a Wilson 95% interval, and the precision of
            all merged spellings, weighting each stratum by its size in the whole name map.
  S strata: share of near-miss pairs of different groups that are the same party (missed merges).
Unsure items are counted but left out of the rates.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent.parent
sheet = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "er_annotation_sample.xlsx"
COL = 5                                                 # column F: label


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


key = {r["id"]: r for r in csv.DictReader((HERE / "data" / "er_annotation_key.csv").open(encoding="utf-8"))}
pop = {r["stratum"]: r["population"] for r in csv.DictReader((HERE / "data" / "er_annotation_strata.csv").open())}
labels = {}
for r in load_workbook(sheet)["Items"].iter_rows(min_row=2, values_only=True):
    if r[0]:
        labels[r[0]] = (r[COL] if len(r) > COL and r[COL] else "").strip().capitalize()

count = defaultdict(lambda: {"Same": 0, "Different": 0, "Unsure": 0, "": 0})
for i, k in key.items():
    count[k["stratum"]][labels.get(i, "") if labels.get(i, "") in ("Same", "Different", "Unsure") else ""] += 1

lines = [f"entity-resolution evaluation: {sheet.name}",
         "stratum|population|labelled|same|different|unsure|missing|rate|ci_low|ci_high"]
weighted, total_pop = 0.0, 0
for s in sorted(count):
    c = count[s]
    n = c["Same"] + c["Different"]
    rate = c["Same"] / n if n else float("nan")
    lo, hi = wilson(c["Same"], n)
    lines.append(f"{s}|{pop.get(s, '')}|{n}|{c['Same']}|{c['Different']}|{c['Unsure']}|{c['']}|"
                 f"{rate * 100:.1f}|{lo * 100:.1f}|{hi * 100:.1f}")
    if s.startswith("P") and n and pop.get(s):
        weighted += rate * int(pop[s])
        total_pop += int(pop[s])
if total_pop:
    lines.append(f"precision of all merged spellings (weighted by stratum size)|{total_pop}|||||||{weighted / total_pop * 100:.1f}||")
lines.append("P rates = precision of the merges; S rates = share of near-miss pairs that are the same party (missed merges).")
(HERE / "results").mkdir(exist_ok=True)
out = HERE / "results" / "er_scores.txt"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
