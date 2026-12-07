"""Task 2: baseline model outputs + metrics.

Model: google/flan-t5-small, greedy decoding, zero-shot prompt.
Metrics (reference-based, no extra deps):
  exact_match  - output == target
  token_f1     - word-level F1 vs target
  char_sim     - difflib similarity ratio vs target
"""
import json
import pandas as pd
from common import load_model, generate, set_seed
from metrics import score


if __name__ == "__main__":
    set_seed()
    tok, model, device = load_model()
    train = pd.read_csv("data/train.csv")
    evl = pd.read_csv("data/eval.csv")

    for df in (train, evl):
        df["baseline_output"] = generate(tok, model, device, df.input.tolist(),
                                         do_sample=False, num_beams=1)

    train.to_csv("outputs/baseline_train_outputs.csv", index=False)
    evl.to_csv("outputs/baseline_eval_outputs.csv", index=False)

    metrics = {
        "model": "google/flan-t5-small",
        "no_change_input_vs_target": score(evl.input, evl.target),
        "baseline_eval": score(evl.baseline_output, evl.target, evl.input),
    }
    json.dump(metrics, open("outputs/baseline_metrics.json", "w"), indent=2)
    print(json.dumps(metrics, indent=2))
