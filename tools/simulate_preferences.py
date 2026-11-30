"""SMOKE TEST ONLY - NOT HUMAN FEEDBACK. Do not submit this file as your preference dataset.

Fills outputs/preference_dataset_SIMULATED.csv with labels from an automatic "oracle"
(prefers the candidate closer to the gold target) so you can test scripts 05-07 end to end
before you have finished collecting real labels:

    uv run tools/simulate_preferences.py
    uv run 05_train_reward_model.py --prefs outputs/preference_dataset_SIMULATED.csv --out outputs/rm_SIMULATED
"""
import json
from difflib import SequenceMatcher

import pandas as pd

raw = open("data/candidates.json", "rb").read()
try:
    pairs = json.loads(raw.decode("utf-8"))
except UnicodeDecodeError:          # file was written on Windows with the cp1252 code page
    pairs = json.loads(raw.decode("cp1252"))
gold = dict(zip(pd.read_csv("data/full.csv").id, pd.read_csv("data/full.csv").target))

rows = []
for p in pairs:
    t = gold[p["pair_id"]]
    sg, ss = SequenceMatcher(None, p["greedy"], t).ratio(), SequenceMatcher(None, p["sampled"], t).ratio()
    if sg == ss:
        pref, ch, rj, cs = "tie", "", "", ""
    else:
        ch, rj, cs = (p["greedy"], p["sampled"], "greedy") if sg > ss else (p["sampled"], p["greedy"], "sampled")
        pref = "A" if cs == "greedy" else "B"
    rows.append(dict(pair_id=p["pair_id"], annotator="SIMULATED", input=p["input"],
                     response_a=p["greedy"], response_b=p["sampled"], preferred=pref,
                     chosen=ch, rejected=rj, chosen_source=cs))
pd.DataFrame(rows).to_csv("outputs/preference_dataset_SIMULATED.csv", index=False)
print(f"wrote {len(rows)} SIMULATED comparisons -> outputs/preference_dataset_SIMULATED.csv")
