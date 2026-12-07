"""Task 6 (human part): blind A/B win rate, RLHF model vs baseline, on the eval set.

Reads outputs/winrate_pairs.json (written by 07). For each eval sentence the two outputs
are shown in random order as A / B; the evaluator does not know which model wrote which.
Identical outputs are recorded automatically as ties (nothing to judge).
Same criteria as Task 3: fixes the error > keeps meaning > no extra changes.

Win rate = RLHF wins / (RLHF wins + baseline wins)        (ties excluded)
also reported: (wins + 0.5 * ties) / all comparisons     (ties counted as half)

Run:  uv run 08_human_winrate.py --annotator A1
"""
import argparse
import json
import os
import random

import pandas as pd

OUT_CSV = "outputs/winrate_dataset.csv"
COLS = ["id", "annotator", "input", "response_a", "response_b", "preferred", "winner"]

ap = argparse.ArgumentParser()
ap.add_argument("--annotator", default="A1", help="anonymous label, no real names")
args = ap.parse_args()

pairs = json.load(open("outputs/winrate_pairs.json", encoding="utf-8"))
done = (pd.read_csv(OUT_CSV, dtype={"annotator": str}, keep_default_na=False)
        if os.path.exists(OUT_CSV) else pd.DataFrame(columns=COLS))


def key(i, a, b):   # the texts are part of the key, so a retrained RLHF model gets judged again
    return int(i), frozenset((a.strip(), b.strip()))


current = {key(p["id"], p["baseline"], p["rlhf"]) for p in pairs}
seen = {(key(r.id, r.response_a, r.response_b), r.annotator) for r in done.itertuples()}
todo = [p for p in pairs if (key(p["id"], p["baseline"], p["rlhf"]), args.annotator) not in seen]
random.Random(sum(map(ord, args.annotator))).shuffle(todo)

print(__doc__)
print("Answer: a / b / t (tie) / q (quit)\n")


def save(row):
    global done
    done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
    done.to_csv(OUT_CSV, index=False)


for p in todo:
    if p["baseline"].strip() == p["rlhf"].strip():
        save(dict(id=p["id"], annotator=args.annotator, input=p["input"],
                  response_a=p["baseline"], response_b=p["rlhf"], preferred="tie", winner="tie"))
        continue
    flip = random.random() < 0.5
    a, b = (p["rlhf"], p["baseline"]) if flip else (p["baseline"], p["rlhf"])
    src = {"A": "rlhf" if flip else "baseline", "B": "baseline" if flip else "rlhf"}
    print(f"Input : {p['input']}\n    A : {a}\n    B : {b}")
    ans = ""
    while ans not in {"a", "b", "t", "q"}:
        ans = input("Better? (a/b/t/q): ").strip().lower()
    if ans == "q":
        break
    pref = "tie" if ans == "t" else ans.upper()
    save(dict(id=p["id"], annotator=args.annotator, input=p["input"], response_a=a,
              response_b=b, preferred=pref, winner="tie" if pref == "tie" else src[pref]))
    print()

valid = [key(r.id, r.response_a, r.response_b) in current for r in done.itertuples()]
if not all(valid):
    print(f"Ignoring {valid.count(False)} old votes on outputs of an earlier RLHF model.")
w = done.loc[valid].winner.value_counts().to_dict()
rl, bl, tie = w.get("rlhf", 0), w.get("baseline", 0), w.get("tie", 0)
n = rl + bl + tie
summary = {"comparisons": n, "rlhf_wins": rl, "baseline_wins": bl, "ties": tie,
           "win_rate_excl_ties": rl / (rl + bl) if rl + bl else None,
           "win_rate_ties_half": (rl + 0.5 * tie) / n if n else None}
json.dump(summary, open("outputs/winrate_summary.json", "w"), indent=2)
print("\n", json.dumps(summary, indent=2))
print("Re-run 07_evaluate.py to include this in eval_results.json / results_summary.md")
