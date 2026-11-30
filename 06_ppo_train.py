"""Task 5: optimise the language model with PPO using the learned reward.

Policy     : Flan-T5-small (trainable copy).      Reference: frozen Flan-T5-small.
Each step  :
  1. take P training inputs, sample K corrections each from the current policy
  2. reward = RM(input, response)  -  beta * KL(policy || reference)
     KL per response = sum over tokens of [log pi_policy - log pi_ref]   <- deviation penalty
  3. advantage = reward normalised within the K samples of the same input
     (group baseline instead of a value network, as in GRPO / RLOO)
  4. several epochs of the PPO clipped objective on those samples:
        ratio = pi_new / pi_old   (per token)
        loss  = -mean( min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) )
Logged per step (outputs/ppo_log.csv): mean reward, mean KL, copy rate, and exact-match
vs the gold target. The target is ONLY logged for monitoring and never used in the reward,
so a rising reward with flat exact match is a sign of reward hacking.

Run:  uv run 06_ppo_train.py            (about 10-20 min on a laptop CPU with defaults)
"""
import argparse
import json
import random
import time

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import MODEL_NAME, get_device, make_prompt, set_seed
from reward_model import RewardModel, score

ap = argparse.ArgumentParser()
ap.add_argument("--rm", default="outputs/reward_model")
ap.add_argument("--out", default="outputs/rlhf_model")
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--prompts_per_step", type=int, default=8)
ap.add_argument("--samples", type=int, default=4, help="responses sampled per input")
ap.add_argument("--ppo_epochs", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--beta", type=float, default=0.1, help="KL penalty coefficient")
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--temperature", type=float, default=1.0)
args = ap.parse_args()

set_seed()
device = get_device()

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
policy = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
ref = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device).eval()
for p in ref.parameters():
    p.requires_grad_(False)
policy.eval()   # dropout off -> old/new log-probs are comparable; gradients still flow
rm, rm_tok = RewardModel.load(args.rm, device)
opt = torch.optim.AdamW(policy.parameters(), lr=args.lr)

train = pd.read_csv("data/train.csv")
gold = dict(zip(train.input, train.target))   # monitoring only
prompts = train.input.tolist()


def token_logprobs(model, enc, resp_ids, mask):
    """log pi(token) for every response token (0 at padding)."""
    labels = resp_ids.masked_fill(mask == 0, -100)
    logits = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                   labels=labels).logits
    lp = torch.log_softmax(logits.float(), -1).gather(-1, resp_ids.unsqueeze(-1)).squeeze(-1)
    return lp * mask


log = []
t0 = time.time()
for step in range(1, args.steps + 1):
    batch = random.sample(prompts, args.prompts_per_step)
    rep = [p for p in batch for _ in range(args.samples)]
    enc = tok([make_prompt(p) for p in rep], return_tensors="pt", padding=True,
              truncation=True, max_length=128).to(device)

    # ---- 1. rollout
    with torch.no_grad():
        gen = policy.generate(**enc, do_sample=True, top_k=0, top_p=1.0,
                              temperature=args.temperature, max_new_tokens=48)
    resp_ids = gen[:, 1:]                                   # drop decoder start token
    mask = (resp_ids != tok.pad_token_id).float()
    texts = [t.strip() for t in tok.batch_decode(resp_ids, skip_special_tokens=True)]

    # ---- 2. reward with KL penalty
    with torch.no_grad():
        old_lp = token_logprobs(policy, enc, resp_ids, mask)
        ref_lp = token_logprobs(ref, enc, resp_ids, mask)
        rm_scores = score(rm, rm_tok, rep, texts).to(device)
    kl = (old_lp - ref_lp).sum(1)
    reward = rm_scores - args.beta * kl

    # ---- 3. group-normalised advantage
    g = reward.view(args.prompts_per_step, args.samples)
    adv = ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-6)).view(-1)

    # ---- 4. PPO clipped updates
    for _ in range(args.ppo_epochs):
        new_lp = token_logprobs(policy, enc, resp_ids, mask)
        ratio = torch.exp(new_lp - old_lp)
        a = adv.unsqueeze(1)
        obj = torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
        loss = -(obj * mask).sum() / mask.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

    row = {"step": step,
           "reward_model": rm_scores.mean().item(),
           "kl": kl.mean().item(),
           "total_reward": reward.mean().item(),
           "copy_rate": sum(t == p for t, p in zip(texts, rep)) / len(rep),
           "exact_match_monitor": sum(t == gold[p] for t, p in zip(texts, rep)) / len(rep),
           "mean_len_words": sum(len(t.split()) for t in texts) / len(texts)}
    log.append(row)
    if step % 5 == 0 or step == 1:
        print(f"step {step:3d} | RM {row['reward_model']:+.3f} | KL {row['kl']:.3f} | "
              f"copy {row['copy_rate']:.2f} | EM {row['exact_match_monitor']:.2f} | "
              f"{time.time() - t0:.0f}s")
        print(f"         e.g. {rep[0]!r} -> {texts[0]!r}")
    pd.DataFrame(log).to_csv("outputs/ppo_log.csv", index=False)

policy.save_pretrained(args.out)
tok.save_pretrained(args.out)
json.dump(vars(args), open("outputs/ppo_config.json", "w"), indent=2)
print(f"\nSaved optimised model to {args.out}/  (log: outputs/ppo_log.csv)")
