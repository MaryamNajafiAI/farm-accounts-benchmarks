"""
Stratified sample for the evaluation of the partner-name resolution (Section "Evaluation of the partner-name
resolution").

Input : data/name_map.tsv (output of the name-resolution step; one row per raw spelling: raw, key, family key,
        family name, brand group, final group after renames, placeholder flag, method) and data/names_raw*.txt
        (raw spelling and number of uses, fields separated by \\x1f).
Output: data/er_annotation_sample.xlsx   the sheet for the labellers (instructions + 300 shuffled items)
        data/er_annotation_key.csv       item id -> stratum, method, similarity, group sizes (not shown to labellers)
        data/er_annotation_strata.csv    the size of every stratum in the whole map, to weight the estimates

Two parts, each item shown as "name A / name B, same organisation or person?":
  P  precision of the merges: a random spelling that was merged into a group (not the group's main spelling),
     next to the group's main spelling (the most used one). 60 items in each of three strata:
       P1 normalisation  (same family key: case, accents, punctuation, legal suffixes, spaces)
       P2 fuzzy          (folded into a big family by the rapidfuzz ratio >= 92)
       P3 brand/rename   (joined by a brand rule or a company rename)
  S  false splits: the most similar group (by its main spelling) that was NOT merged with a random group:
       S1 similarity >= 92 (60 items)   S2 similarity 85-91.9 (60 items)
     This measures how often near-miss pairs are the same party; it is not a full recall estimate, which would
     need a sample of all true matches.
Placeholders ("Sundry", "Cattle", ...) are left out. Names may refer to private persons: the files stay within
the data owner and the research team and must not be shared further.
"""
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from rapidfuzz import fuzz, process

HERE = Path(__file__).resolve().parent.parent
(HERE / "data").mkdir(exist_ok=True)
csv.field_size_limit(sys.maxsize)
SEED = 20261031
N_P, N_S = 60, 60

rng = random.Random(SEED)

# uses per raw spelling
uses = Counter()
for path in (HERE / "data" / "names_raw.txt", HERE / "data" / "names_raw_E2.txt"):
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\x1f")
            if len(p) >= 3:
                try:
                    uses[p[1]] += int(p[2])
                except ValueError:
                    pass

rows = []
with (HERE / "data" / "name_map.tsv").open(encoding="utf-8", newline="") as f:
    for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"):
        if len(r) == 8 and r[6] == "0":                 # named parties only
            rows.append(r)

members = defaultdict(list)                             # final group -> raw spellings
for raw, key, fam, fam_disp, grp, final, ph, method in rows:
    members[final].append((raw, method, fam, grp))
main = {g: max(m, key=lambda x: (uses[x[0]], x[0]))[0] for g, m in members.items()}

# ---- P: merged spellings next to the main spelling of their group -------------------------------------------
strata_p = {"P1 normalisation": [], "P2 fuzzy": [], "P3 brand/rename": []}
fam_of_main = {g: next(x[2] for x in m if x[0] == main[g]) for g, m in members.items()}
for g, m in members.items():
    if len(m) < 2:
        continue
    for raw, method, fam, grp in m:
        if raw == main[g] or raw.strip().upper() == main[g].strip().upper():
            continue                                    # identical apart from case: nothing to judge
        if "brand" in method or grp != g or fam != fam_of_main[g]:
            strata_p["P3 brand/rename"].append((raw, g, method))
        elif method.startswith("fuzzy"):
            strata_p["P2 fuzzy"].append((raw, g, method))
        else:
            strata_p["P1 normalisation"].append((raw, g, method))

items = []
for name, pool in strata_p.items():
    for raw, g, method in rng.sample(pool, min(N_P, len(pool))):
        items.append({"a": raw, "b": main[g], "stratum": name, "method": method, "similarity": "",
                      "size_a": len(members[g]), "size_b": len(members[g]), "uses_a": uses[raw], "uses_b": uses[main[g]]})

# ---- S: near-miss pairs of different groups --------------------------------------------------------------------
def compact(s):
    return "".join(ch for ch in s.upper() if ch.isalnum())

groups = [g for g in members if len(compact(g)) >= 6]
blocks = defaultdict(list)
for g in groups:
    blocks[compact(g)[:3]].append(g)
need = {"S1 similarity >= 92": N_S, "S2 similarity 85-92": N_S}
seen_pairs = set()
order = groups[:]
rng.shuffle(order)
for g in order:
    if all(v == 0 for v in need.values()):
        break
    block = blocks[compact(g)[:3]]
    if len(block) < 2:
        continue
    best = process.extract(g, block, scorer=fuzz.ratio, limit=2, score_cutoff=85)
    best = [b for b in best if b[0] != g]
    if not best:
        continue
    h, score, _ = best[0]
    pair = tuple(sorted((g, h)))
    if pair in seen_pairs:
        continue
    stratum = "S1 similarity >= 92" if score >= 92 else "S2 similarity 85-92"
    if need[stratum] == 0:
        continue
    seen_pairs.add(pair)
    need[stratum] -= 1
    items.append({"a": main[g], "b": main[h], "stratum": stratum, "method": "not merged", "similarity": round(score, 1),
                  "size_a": len(members[g]), "size_b": len(members[h]), "uses_a": uses[main[g]], "uses_b": uses[main[h]]})

rng.shuffle(items)
for i, it in enumerate(items, 1):
    it["id"] = f"ER{i:03d}"

# ---- outputs ----------------------------------------------------------------------------------------------------
wb = Workbook()
ins = wb.active
ins.title = "Instructions"
text = [
    "Manual check of the partner-name resolution (farm accounts dataset)",
    "",
    "Each row on the sheet 'Items' shows two names as they were typed in the bookkeeping records.",
    "Decide whether both names refer to the SAME organisation or person.",
    "Choose in column 'Label': Same / Different / Unsure.  Use 'Unsure' only when you really cannot tell.",
    "Same: spelling variants, abbreviations, typing errors, a branch or trading name of the same company,",
    "      or a company and its new name after a rename (for example Glanbia Ireland and Tirlan).",
    "Different: two different companies or persons, even if the names look alike.",
    "The columns 'Uses' give how many times each name was used in the records, for context only.",
    "Add a short comment when the decision needs knowledge of the clients or of the trade.",
    "",
    "Please do not change the other columns or the order of the rows.",
    "CONFIDENTIAL: the names may refer to private persons. Keep this file within the data owner and the",
    "research team; do not e-mail it outside or upload it anywhere.",
]
for i, line in enumerate(text, 1):
    ins.cell(row=i, column=1, value=line)
ins["A1"].font = Font(bold=True, size=13)
ins.column_dimensions["A"].width = 110

ws = wb.create_sheet("Items")
head = ["ID", "Name A", "Name B", "Uses A", "Uses B", "Label", "Comment"]
ws.append(head)
for c in ws[1]:
    c.font = Font(bold=True)
    c.fill = PatternFill("solid", fgColor="EEF4FC")
for it in items:
    ws.append([it["id"], it["a"], it["b"], it["uses_a"], it["uses_b"], "", ""])
dv = DataValidation(type="list", formula1='"Same,Different,Unsure"', allow_blank=True)
ws.add_data_validation(dv)
dv.add(f"F2:F{len(items) + 1}")
for col, w in zip("ABCDEFG", (8, 45, 45, 9, 9, 12, 40)):
    ws.column_dimensions[col].width = w
for row in ws.iter_rows(min_row=2):
    for c in row:
        c.alignment = Alignment(vertical="top", wrap_text=True)
ws.freeze_panes = "A2"
wb.save(HERE / "data" / "er_annotation_sample.xlsx")

with (HERE / "data" / "er_annotation_key.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "stratum", "method", "similarity", "size_a", "size_b", "uses_a", "uses_b"])
    w.writeheader()
    for it in sorted(items, key=lambda x: x["id"]):
        w.writerow({k: it[k] for k in w.fieldnames})

with (HERE / "data" / "er_annotation_strata.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["stratum", "population", "sampled"])
    for name, pool in strata_p.items():
        w.writerow([name, len(pool), sum(1 for it in items if it["stratum"] == name)])
    for name in ("S1 similarity >= 92", "S2 similarity 85-92"):
        w.writerow([name, "", sum(1 for it in items if it["stratum"] == name)])

print(f"named spellings {len(rows)}, groups {len(members)}")
for name, pool in strata_p.items():
    print(f"{name}: population {len(pool)}")
print(Counter(it["stratum"] for it in items))
