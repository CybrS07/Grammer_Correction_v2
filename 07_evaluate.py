"""Task 6 (automatic part): compare the baseline and the RLHF model on the held-out eval set.

Produces
  outputs/eval_outputs.csv        every eval sentence with both models' outputs + RM scores
  outputs/eval_results.json       all numbers for the report
  outputs/results_summary.md      the same numbers as ready-to-paste tables
  outputs/examples.md             improvements, regressions, failures, high-reward-but-wrong
  outputs/winrate_pairs.json      input for the blind human win-rate study (08)
  outputs/fig_*.png               charts for the report

Run:  uv run 07_evaluate.py
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import MODEL_NAME, generate, load_model, set_seed
from metrics import score
from reward_model import RewardModel, score as rm_score

ap = argparse.ArgumentParser()
ap.add_argument("--rlhf", default="outputs/rlhf_model")
ap.add_argument("--rm", default="outputs/reward_model")
args = ap.parse_args()
set_seed()

evl = pd.read_csv("data/eval.csv")
inputs = evl.input.tolist()

# ---------------------------------------------------------------- generate (greedy for both)
for col, path in [("baseline", MODEL_NAME), ("rlhf", args.rlhf)]:
    tok, model, device = load_model(path)
    evl[col] = generate(tok, model, device, inputs, do_sample=False, num_beams=1)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

# ---------------------------------------------------------------- reward model scores
rm, rm_tok = RewardModel.load(args.rm)
for col in ["input", "target", "baseline", "rlhf"]:
    evl[f"rm_{col}"] = rm_score(rm, rm_tok, inputs, evl[col].tolist()).tolist()
for col in ["baseline", "rlhf"]:
    evl[f"{col}_correct"] = (evl[col].str.strip() == evl.target.str.strip())
evl.to_csv("outputs/eval_outputs.csv", index=False)

# ---------------------------------------------------------------- metrics
res = {"n_eval": len(evl), "task_metrics": {}, "by_error_type": {}, "avg_reward": {}}
for col in ["baseline", "rlhf"]:
    res["task_metrics"][col] = score(evl[col], evl.target, evl.input)
    res["by_error_type"][col] = {
        et: score(g[col], g.target, g.input) for et, g in evl.groupby("error_type")}
res["task_metrics"]["copy_input"] = score(evl.input, evl.target, evl.input)
for col in ["input", "target", "baseline", "rlhf"]:
    res["avg_reward"][col] = float(evl[f"rm_{col}"].mean())
res["rm_target_beats_input"] = float((evl.rm_target > evl.rm_input).mean())

b, r = evl.baseline_correct, evl.rlhf_correct
res["changes"] = {"improved": int((~b & r).sum()), "regressed": int((b & ~r).sum()),
                  "both_correct": int((b & r).sum()), "both_wrong": int((~b & ~r).sum()),
                  "outputs_identical": int((evl.baseline == evl.rlhf).sum())}

# reward hacking / RM bias: wrong outputs that the RM still rates highly
thr = float(evl.loc[evl.baseline_correct | evl.rlhf_correct, "rm_target"].median()) \
    if (b | r).any() else float(evl.rm_target.median())
hack = evl[~evl.rlhf_correct & (evl.rm_rlhf >= thr)].sort_values("rm_rlhf", ascending=False)
res["high_reward_but_wrong"] = {"threshold": thr, "count": int(len(hack))}

# win-rate study input + any stored human win-rate result
pairs = [{"id": int(x.id), "input": x.input, "baseline": x.baseline, "rlhf": x.rlhf}
         for x in evl.itertuples()]
json.dump(pairs, open("outputs/winrate_pairs.json", "w", encoding="utf-8"), indent=2,
          ensure_ascii=False)
if os.path.exists("outputs/winrate_summary.json"):
    res["human_winrate"] = json.load(open("outputs/winrate_summary.json"))
if os.path.exists("outputs/reward_model_metrics.json"):
    rmm = json.load(open("outputs/reward_model_metrics.json"))
    res["reward_model"] = {k: rmm[k] for k in
                           ["n_train", "n_heldout", "train_accuracy", "heldout_accuracy",
                            "eval_target_beats_input", "annotator_agreement"]}
json.dump(res, open("outputs/eval_results.json", "w"), indent=2)

# ---------------------------------------------------------------- examples
def block(title, d, n=5):
    s = f"\n## {title} ({len(d)} total)\n\n"
    if d.empty:
        return s + "_none_\n"
    s += "| input | target | baseline | RLHF | RM(RLHF) |\n|---|---|---|---|---|\n"
    for x in d.head(n).itertuples():
        s += f"| {x.input} | {x.target} | {x.baseline} | {x.rlhf} | {x.rm_rlhf:+.2f} |\n"
    return s

ex = "# Example outputs (eval set)\n"
ex += block("Improvements: baseline wrong, RLHF correct", evl[~b & r])
ex += block("Regressions: baseline correct, RLHF wrong", evl[b & ~r])
ex += block("Both wrong (failures)", evl[~b & ~r & (evl.baseline != evl.rlhf)])
ex += block("High reward but wrong (possible reward hacking / RM bias)", hack)
open("outputs/examples.md", "w", encoding="utf-8").write(ex)

# ---------------------------------------------------------------- summary tables
tm = res["task_metrics"]
md = "# Results summary\n\n## Task-specific metrics (eval set, n=%d)\n\n" % len(evl)
md += "| model | exact match | token F1 | char sim | copy rate |\n|---|---|---|---|---|\n"
for k in ["copy_input", "baseline", "rlhf"]:
    m = tm[k]
    md += f"| {k} | {m['exact_match']:.3f} | {m['token_f1']:.3f} | {m['char_sim']:.3f} | {m['copy_rate']:.3f} |\n"
md += "\n## Exact match by error type\n\n| error type | baseline | RLHF |\n|---|---|---|\n"
for et in res["by_error_type"]["baseline"]:
    md += (f"| {et} | {res['by_error_type']['baseline'][et]['exact_match']:.3f} | "
           f"{res['by_error_type']['rlhf'][et]['exact_match']:.3f} |\n")
md += "\n## Average reward-model score (normalised)\n\n| text | avg RM score |\n|---|---|\n"
for k, v in res["avg_reward"].items():
    md += f"| {k} | {v:+.3f} |\n"
md += f"\nRM scores correct target above wrong input: {res['rm_target_beats_input']:.1%}\n"
md += f"\nChanges baseline -> RLHF: {res['changes']}\n"
md += f"\nHigh reward but wrong (RLHF): {res['high_reward_but_wrong']['count']}\n"
if "reward_model" in res:
    md += f"\nReward model held-out accuracy: {res['reward_model']['heldout_accuracy']:.3f} " \
          f"(n={res['reward_model']['n_heldout']})\n"
if "human_winrate" in res:
    md += f"\nHuman win rate: {res['human_winrate']}\n"
open("outputs/results_summary.md", "w", encoding="utf-8").write(md)

# ---------------------------------------------------------------- charts
ets = list(res["by_error_type"]["baseline"])
x = range(len(ets) + 1)
labels = ets + ["overall"]
bv = [res["by_error_type"]["baseline"][e]["exact_match"] for e in ets] + [tm["baseline"]["exact_match"]]
rv = [res["by_error_type"]["rlhf"][e]["exact_match"] for e in ets] + [tm["rlhf"]["exact_match"]]
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar([i - 0.2 for i in x], bv, 0.4, label="baseline", color="#888780")
ax.bar([i + 0.2 for i in x], rv, 0.4, label="RLHF", color="#1D9E75")
ax.set_xticks(list(x), labels); ax.set_ylabel("exact match"); ax.set_ylim(0, 1)
ax.set_title("Exact match on eval set"); ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("outputs/fig_exact_match.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.2))
keys = ["input", "baseline", "rlhf", "target"]
ax.bar(keys, [res["avg_reward"][k] for k in keys], color=["#D85A30", "#888780", "#1D9E75", "#534AB7"])
ax.axhline(0, color="#444441", lw=0.5); ax.set_ylabel("avg RM score (normalised)")
ax.set_title("Average reward-model score on eval set")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("outputs/fig_reward_scores.png", dpi=200); plt.close(fig)

if os.path.exists("outputs/ppo_log.csv"):
    lg = pd.read_csv("outputs/ppo_log.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for a, (c, t) in zip(axes, [("reward_model", "RM reward"), ("kl", "KL to reference"),
                                ("exact_match_monitor", "train exact match (monitor)")]):
        a.plot(lg.step, lg[c], color="#1D9E75", lw=1)
        a.plot(lg.step, lg[c].rolling(5, min_periods=1).mean(), color="#085041", lw=2)
        a.set_title(t); a.set_xlabel("PPO step"); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("outputs/fig_ppo_training.png", dpi=200); plt.close(fig)

if os.path.exists("outputs/reward_model_metrics.json"):
    h = pd.DataFrame(json.load(open("outputs/reward_model_metrics.json"))["history"])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(h.epoch, h.train_acc, label="train", color="#888780")
    ax.plot(h.epoch, h.heldout_acc, label="held-out", color="#1D9E75")
    ax.set_ylim(0, 1.05); ax.set_xlabel("epoch"); ax.set_ylabel("preference accuracy")
    ax.set_title("Reward model accuracy"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("outputs/fig_reward_model.png", dpi=200); plt.close(fig)

print(md)
print("Wrote outputs/eval_results.json, results_summary.md, examples.md, fig_*.png")
