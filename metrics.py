"""Task-specific metrics shared by the evaluation scripts (same definitions as 02_baseline.py)."""
from collections import Counter
from difflib import SequenceMatcher


def token_f1(pred: str, ref: str) -> float:
    p, r = str(pred).lower().split(), str(ref).lower().split()
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def score(preds, refs, inputs=None) -> dict:
    preds, refs = [str(p).strip() for p in preds], [str(r).strip() for r in refs]
    n = len(preds)
    out = {
        "exact_match": sum(p == r for p, r in zip(preds, refs)) / n,
        "token_f1": sum(token_f1(p, r) for p, r in zip(preds, refs)) / n,
        "char_sim": sum(SequenceMatcher(None, p, r).ratio() for p, r in zip(preds, refs)) / n,
    }
    if inputs is not None:  # how often the model just copied the (wrong) input back
        out["copy_rate"] = sum(p == str(i).strip() for p, i in zip(preds, inputs)) / n
    return out
