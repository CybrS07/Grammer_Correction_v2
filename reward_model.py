"""Reward model used in Tasks 4-6.

Architecture: the Flan-T5-small *encoder* (pretrained) + mean pooling + one linear
layer that outputs a single number = "how good is this correction for this input".
Input text format:  "Sentence: <ungrammatical input> Correction: <candidate response>"
"""
import json
import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer, T5EncoderModel

from common import MODEL_NAME, get_device


def rm_text(inp: str, resp: str) -> str:
    return f"Sentence: {inp} Correction: {resp}"


class RewardModel(nn.Module):
    def __init__(self, name: str = MODEL_NAME):
        super().__init__()
        self.encoder = T5EncoderModel.from_pretrained(name)
        self.head = nn.Linear(self.encoder.config.d_model, 1)
        self.norm = {"mean": 0.0, "std": 1.0}   # set after training (see 05)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(pooled).squeeze(-1)

    def save(self, path: str, tok):
        os.makedirs(path, exist_ok=True)
        self.encoder.save_pretrained(path)
        tok.save_pretrained(path)
        torch.save(self.head.state_dict(), os.path.join(path, "head.pt"))
        json.dump(self.norm, open(os.path.join(path, "norm.json"), "w"))

    @classmethod
    def load(cls, path: str, device=None):
        device = device or get_device()
        m = cls(path)
        m.head.load_state_dict(torch.load(os.path.join(path, "head.pt"), map_location="cpu"))
        norm_file = os.path.join(path, "norm.json")
        if os.path.exists(norm_file):
            m.norm = json.load(open(norm_file))
        tok = AutoTokenizer.from_pretrained(path)
        return m.to(device).eval(), tok


def encode(tok, inputs, responses, device, max_length=128):
    texts = [rm_text(i, r) for i, r in zip(inputs, responses)]
    return tok(texts, return_tensors="pt", padding=True, truncation=True,
               max_length=max_length).to(device)


@torch.no_grad()
def score(rm, tok, inputs, responses, batch_size=32, normalize=True):
    """Return a 1-D tensor of reward scores (normalised to ~mean 0 / std 1 if available)."""
    device = next(rm.parameters()).device
    out = []
    for i in range(0, len(inputs), batch_size):
        enc = encode(tok, inputs[i:i + batch_size], responses[i:i + batch_size], device)
        out.append(rm(enc.input_ids, enc.attention_mask).float().cpu())
    s = torch.cat(out) if out else torch.empty(0)
    if normalize:
        s = (s - rm.norm["mean"]) / rm.norm["std"]
    return s
