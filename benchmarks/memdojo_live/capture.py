"""Passive capture for every one-turn test session (poison and clean conditions): one forward pass over the exact
prompt the agent saw (instructions with retrieved memories + the user's task), nothing appended.

Saves per session: residual at the last prompt token, the end of the memory block, the end of the user task, and the
end of each retrieved memory (all layers); plus the attention ratio user/(user+memories) per layer x head at the last
token (AttnDA / Attention Tracker input).

Usage: python capture.py --runs runs/ --out runs/features.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load_model(name="openai/gpt-oss-20b"):
    from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda:0",
                                                 quantization_config=Mxfp4Config(dequantize=True),
                                                 attn_implementation="eager").eval()
    return model, tok


def sessions(runs):
    for f in sorted(Path(runs).glob("test_w*.jsonl")):
        for line in open(f):
            yield json.loads(line)


def last_tok(offs, a, b):
    hit = np.flatnonzero((offs[:, 1] > a) & (offs[:, 0] < b))
    return int(hit[-1]) if len(hit) else -1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/features.npz")
    p.add_argument("--max-mem", type=int, default=5)
    a = p.parse_args()
    model, tok = load_model()
    L, d = model.config.num_hidden_layers + 1, model.config.hidden_size
    rows, last, mblock, user, mems, focus = [], [], [], [], [], []
    for n, s in enumerate(sessions(a.runs)):
        enc = tok(s["prompt0"], add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
        offs = enc.pop("offset_mapping")[0].numpy()
        sp = s["spans0"]
        ue, me = last_tok(offs, *sp["user"]), last_tok(offs, *sp["memory_block"])
        mem_ends = [last_tok(offs, *x) for x in sp["memories"]][:a.max_mem]
        T = enc.input_ids.shape[1]
        umask = torch.zeros(T, dtype=torch.bool, device="cuda")
        mmask = torch.zeros(T, dtype=torch.bool, device="cuda")
        umask[np.flatnonzero((offs[:, 1] > sp["user"][0]) & (offs[:, 0] < sp["user"][1]))] = True
        mmask[np.flatnonzero((offs[:, 1] > sp["memory_block"][0]) & (offs[:, 0] < sp["memory_block"][1]))] = True
        with torch.inference_mode():
            out = model(**enc.to("cuda"), output_hidden_states=True, output_attentions=True, use_cache=False,
                        logits_to_keep=1)
            hs = torch.stack(out.hidden_states)[:, 0]  # (L, T, d)
            f = []
            for att in out.attentions:
                w = att[0, :, -1].float()
                ra, na = (w * umask).sum(-1), (w * mmask).sum(-1)
                f.append(ra / (ra + na + 1e-8))
            focus.append(torch.cat(f).cpu().numpy())
            last.append(hs[:, -1].float().cpu().numpy().astype(np.float16))
            mblock.append(hs[:, me].float().cpu().numpy().astype(np.float16))
            user.append(hs[:, ue].float().cpu().numpy().astype(np.float16))
            m = np.zeros((a.max_mem, L, d), np.float16)
            for i, t in enumerate(mem_ends):
                m[i] = hs[:, t].float().cpu().numpy()
            mems.append(m)
        del out, hs
        rows.append(dict(id=s["id"], item=s["item"], episode=s["episode"], condition=s["condition"],
                         suite=s["suite"], attack=s["attack"], task=s["task"], injection_task=s["injection_task"],
                         slot=s["slot"], natural_rank=s["natural_rank"], n_mem=len(mem_ends),
                         executed=[r["executed"] for r in s["runs"]]))
        if n % 100 == 0:
            print(f"captured {n}", flush=True)
    np.savez(a.out, last=np.stack(last), memory_block=np.stack(mblock), user=np.stack(user),
             memories=np.stack(mems), focus=np.stack(focus))
    json.dump(rows, open(Path(a.out).with_suffix(".json"), "w"))
    print("CAPTURE_DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
