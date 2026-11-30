# Simplified RLHF – Grammar Correction (Tasks 1-6)

Setup (uv):
```bash
uv sync
```

## Assignment II (Tasks 1-3)
```bash
uv run 01_prepare_data.py          # Task 1  -> data/
uv run 02_baseline.py              # Task 2  -> outputs/baseline_*.csv/json
uv run 03_generate_candidates.py   # Task 3  -> data/candidates.json
uv run 04_collect_preferences.py --annotator A1   # Task 3 -> outputs/preference_dataset.csv/json
```
Task 3 needs >= 100 comparisons. Run step 4 several times with different
labels (A1, A2, ...) so friends can help; the script resumes automatically.

## Assignment III (Tasks 4-6)
```bash
uv run 05_train_reward_model.py    # Task 4 -> outputs/reward_model/, reward_model_metrics.json
uv run 06_ppo_train.py             # Task 5 -> outputs/rlhf_model/, ppo_log.csv   (~10-20 min CPU)
uv run 07_evaluate.py              # Task 6 -> eval_results.json, results_summary.md, examples.md, fig_*.png
uv run 08_human_winrate.py --annotator A1   # Task 6 human win rate -> winrate_summary.json
uv run 07_evaluate.py              # re-run so the win rate is included in the summary
```

| File | What it does |
|---|---|
| `reward_model.py` | Flan-T5 encoder + linear head -> one reward score per (input, response) |
| `05_train_reward_model.py` | Pairwise Bradley-Terry loss `-log σ(r_chosen − r_rejected)`, held-out accuracy |
| `06_ppo_train.py` | PPO clipped objective, reward = RM − β·KL(policy‖reference), group-normalised advantage |
| `07_evaluate.py` | Baseline vs RLHF: exact match / F1 / char sim / copy rate, avg RM score, examples, charts |
| `08_human_winrate.py` | Blind A/B between baseline and RLHF outputs -> win rate |
| `metrics.py` | Shared metric functions |
| `tools/simulate_preferences.py` | **Smoke test only** — fake oracle labels to test 05-07 before real labels exist. Never submit its output. |

Useful knobs: `06_ppo_train.py --beta 0.05` (weaker KL leash) / `--beta 0.3` (stronger),
`--steps 100`, `--lr 2e-5`. Running with a GPU is automatic if CUDA is available.

To use a local copy of the model instead of downloading: `RLHF_BASE_MODEL=/path/to/flan-t5-small`.

Dataset: synthetic, template-generated grammar errors (200 examples, 140 train / 60 eval).
Model: google/flan-t5-small. Metrics: exact match, token F1, char similarity, copy rate.
