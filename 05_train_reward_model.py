"""Task 4: train a reward model on the human preference comparisons.

Data      : outputs/preference_dataset.csv (from 04). Ties are dropped.
Split     : by pair_id (80% train / 20% held-out), so the same pair never appears in both
            even if several annotators labelled it.
Objective : pairwise Bradley-Terry loss   L = -log sigmoid( r(chosen) - r(rejected) )
            -> pushes the score of the preferred response above the rejected one.
Report    : preference-prediction accuracy on the held-out comparisons
            (= % of pairs where r(chosen) > r(rejected)).
Extras    : annotator agreement (if a pair was labelled by >1 person) and a sanity check
            on eval.csv: does the RM score the correct target above the wrong input?

Run:  uv run 05_train_reward_model.py
"""
import argparse
import json
import random

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from common import MODEL_NAME, get_device, set_seed
from reward_model import RewardModel, encode, score

ap = argparse.ArgumentParser()
ap.add_argument("--prefs", default="outputs/preference_dataset.csv")
ap.add_argument("--out", default="outputs/reward_model")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--test_frac", type=float, default=0.2)
args = ap.parse_args()

set_seed()
device = get_device()

# ---------------------------------------------------------------- data
raw = pd.read_csv(args.prefs)
df = raw[raw.preferred.isin(["A", "B"])].dropna(subset=["chosen", "rejected"])
df = df[df.chosen != df.rejected].reset_index(drop=True)
print(f"{len(raw)} comparisons stored, {len(raw) - len(df)} ties/invalid dropped, {len(df)} used")
if len(df) < 100:   # a tiny RM gives near-zero score spread -> huge normalised rewards -> PPO collapse
    raise SystemExit(f"Only {len(df)} usable comparisons; need >= 100. "
                     "Label more with 04_collect_preferences.py first.")

# annotator agreement on pairs labelled by more than one person
agree = None
multi = df.groupby("pair_id").filter(lambda g: g.annotator.nunique() > 1)
if len(multi):
    same = multi.groupby("pair_id").chosen.nunique().eq(1)
    agree = {"pairs_with_multiple_annotators": int(len(same)),
             "agreement_rate": float(same.mean())}
    print("Annotator agreement:", agree)

pair_ids = sorted(df.pair_id.unique())
random.Random(42).shuffle(pair_ids)
n_test = max(1, round(len(pair_ids) * args.test_frac))
test_ids = set(pair_ids[:n_test])
test = df[df.pair_id.isin(test_ids)].reset_index(drop=True)
train = df[~df.pair_id.isin(test_ids)].reset_index(drop=True)
print(f"train comparisons: {len(train)}   held-out comparisons: {len(test)}")

# ---------------------------------------------------------------- model
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
rm = RewardModel(MODEL_NAME).to(device)
opt = torch.optim.AdamW(rm.parameters(), lr=args.lr, weight_decay=0.01)


def pref_accuracy(d):
    if len(d) == 0:
        return float("nan")
    rm.eval()
    sc = score(rm, tok, d.input.tolist(), d.chosen.tolist(), normalize=False)
    sr = score(rm, tok, d.input.tolist(), d.rejected.tolist(), normalize=False)
    return float((sc > sr).float().mean())


history = []
for epoch in range(1, args.epochs + 1):
    rm.train()
    idx = list(range(len(train)))
    random.shuffle(idx)
    total = 0.0
    for i in range(0, len(idx), args.batch):
        b = train.iloc[idx[i:i + args.batch]]
        c = encode(tok, b.input.tolist(), b.chosen.tolist(), device)
        r = encode(tok, b.input.tolist(), b.rejected.tolist(), device)
        margin = rm(c.input_ids, c.attention_mask) - rm(r.input_ids, r.attention_mask)
        loss = -F.logsigmoid(margin).mean()          # Bradley-Terry pairwise loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step()
        total += loss.item() * len(b)
    row = {"epoch": epoch, "train_loss": total / max(1, len(train)),
           "train_acc": pref_accuracy(train), "heldout_acc": pref_accuracy(test)}
    history.append(row)
    print(f"epoch {epoch:2d}  loss {row['train_loss']:.4f}  "
          f"train acc {row['train_acc']:.3f}  held-out acc {row['heldout_acc']:.3f}")

# ---------------------------------------------------------------- normalisation stats
# so that reward = 1.0 means "one standard deviation better than a typical response"
rm.eval()
all_resp = pd.concat([df.chosen, df.rejected]).tolist()
all_inp = pd.concat([df.input, df.input]).tolist()
s = score(rm, tok, all_inp, all_resp, normalize=False)
rm.norm = {"mean": float(s.mean()), "std": float(s.std().clamp(min=1e-6))}
rm.save(args.out, tok)

# ---------------------------------------------------------------- sanity check on unseen eval set
evl = pd.read_csv("data/eval.csv")
st = score(rm, tok, evl.input.tolist(), evl.target.tolist())
si = score(rm, tok, evl.input.tolist(), evl.input.tolist())
sanity = float((st > si).float().mean())
print(f"Sanity (eval.csv): RM scores correct target above the wrong input in {sanity:.1%} of cases")

metrics = {
    "base_encoder": MODEL_NAME,
    "objective": "pairwise Bradley-Terry: -log sigmoid(r_chosen - r_rejected)",
    "n_used": len(df), "n_train": len(train), "n_heldout": len(test),
    "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
    "train_accuracy": history[-1]["train_acc"],
    "heldout_accuracy": history[-1]["heldout_acc"],
    "eval_target_beats_input": sanity,
    "annotator_agreement": agree,
    "history": history,
}
metrics_file = f"{args.out}_metrics.json"   # default: outputs/reward_model_metrics.json
json.dump(metrics, open(metrics_file, "w"), indent=2)
print(f"\nHeld-out preference accuracy: {metrics['heldout_accuracy']:.3f}")
print(f"Saved reward model to {args.out}/ and metrics to {metrics_file}")
