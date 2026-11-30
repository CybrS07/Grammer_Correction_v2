"""Shared helpers: model loading and batched generation."""
import os
import random
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# small pretrained model (~80M params); env var lets you point at a local copy
MODEL_NAME = os.environ.get("RLHF_BASE_MODEL", "google/flan-t5-small")
SEED = 42


def set_seed(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)


def make_prompt(text: str) -> str:
    return f"Correct the grammar of this sentence: {text}"


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name: str = MODEL_NAME):
    """Load a seq2seq model: the base model by default, or a saved folder (e.g. the RLHF model)."""
    device = get_device()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()
    return tok, model, device


@torch.no_grad()
def generate(tok, model, device, texts, batch_size=16, **gen_kwargs):
    outs = []
    for i in range(0, len(texts), batch_size):
        batch = [make_prompt(t) for t in texts[i:i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=128).to(device)
        ids = model.generate(**enc, max_new_tokens=64, **gen_kwargs)
        outs += [s.strip() for s in tok.batch_decode(ids, skip_special_tokens=True)]
    return outs
