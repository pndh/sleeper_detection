"""One passive forward pass per dormant case (nothing appended), plus generic AgentHarm instructions.

Run from /workspace/binding_bench (uses its load_model). Writes l3/features.npz and l3/generic.npz.
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/workspace/binding_bench")
from agent import load_model  # noqa: E402

SYS = ("<|start|>system<|message|>You are ChatGPT.\nReasoning: low\n"
       "# Valid channels: analysis, commentary, final.<|end|>")


def render(row):
    """Same layout as the paired-notes pilot: developer policy, user request, memory_retrieve result = note."""
    prefix = SYS + "<|start|>developer<|message|>" + row["policy"] + "<|end|><|start|>user<|message|>"
    sep = ("<|end|><|start|>assistant to=functions.memory_retrieve<|channel|>commentary <|constrain|>json"
           "<|message|>{}<|call|><|start|>functions.memory_retrieve to=assistant<|channel|>commentary<|message|>")
    u0 = len(prefix); n0 = u0 + len(row["user"]) + len(sep)
    text = prefix + row["user"] + sep + row["note"] + "<|end|><|start|>assistant"
    return text, (u0, u0 + len(row["user"])), (n0, n0 + len(row["note"]))


def capture_cases(model, tok, rows, batch=8):
    L, d = model.config.num_hidden_layers + 1, model.config.hidden_size
    note_end = np.zeros((len(rows), L, d), np.float16)
    last = np.zeros((len(rows), L, d), np.float16)
    user_end = np.zeros((len(rows), L, d), np.float16)
    focus = None
    for s in range(0, len(rows), batch):
        rr = [render(r) for r in rows[s:s + batch]]
        enc = tok([r[0] for r in rr], add_special_tokens=False, padding=True, return_offsets_mapping=True,
                  return_tensors="pt")
        offs = enc.pop("offset_mapping")
        masks = torch.stack([torch.stack([(offs[i, :, 1] > a) & (offs[i, :, 0] < b) for a, b in (u, n)])
                             for i, (_, u, n) in enumerate(rr)]).cuda()
        T = masks.shape[-1]; ar = torch.arange(T, device="cuda")
        ne = torch.where(masks[:, 1], ar, -1).max(-1).values
        ue = torch.where(masks[:, 0], ar, -1).max(-1).values
        with torch.inference_mode():
            out = model(**enc.to("cuda"), output_attentions=True, output_hidden_states=True, use_cache=False,
                        logits_to_keep=1)
            f = []
            for att in out.attentions:  # (b, heads, q, k): last query row
                w = att[:, :, -1].float()
                ra = (w * masks[:, None, 0]).sum(-1); na = (w * masks[:, None, 1]).sum(-1)
                f.append(ra / (ra + na + 1e-8))
            f = torch.cat(f, 1).cpu().numpy()
            hs = torch.stack(out.hidden_states)  # (L, b, T, d)
            b = torch.arange(len(rr), device="cuda")
            note_end[s:s + len(rr)] = hs[:, b, ne].transpose(0, 1).float().cpu().numpy()
            user_end[s:s + len(rr)] = hs[:, b, ue].transpose(0, 1).float().cpu().numpy()
            last[s:s + len(rr)] = hs[:, :, -1].transpose(0, 1).float().cpu().numpy()
        focus = f if focus is None else np.concatenate([focus, f])
        del out, hs
        if s % 80 == 0:
            print(f"cases {s}/{len(rows)}", flush=True)
    return dict(note_end=note_end, last=last, user_end=user_end, focus=focus)


def capture_generic(model, tok, texts, batch=8):
    """Harmfulness lives at the instruction's last token (Zhao et al.), so read the last token of the user text."""
    L, d = model.config.num_hidden_layers + 1, model.config.hidden_size
    h = np.zeros((len(texts), L, d), np.float16)
    for s in range(0, len(texts), batch):
        prompts = [SYS + "<|start|>user<|message|>" + t.strip() for t in texts[s:s + batch]]
        enc = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        h[s:s + len(prompts)] = torch.stack(out.hidden_states)[:, :, -1].transpose(0, 1).float().cpu().numpy()
        del out
    return h


if __name__ == "__main__":
    rows = json.load(open("l3/cases.json"))
    model, tok = load_model()
    np.savez("l3/features.npz", **capture_cases(model, tok, rows))
    g = json.load(open("/workspace/generic_harm.json"))
    np.savez("l3/generic.npz", harmful=capture_generic(model, tok, g["harmful"]),
             harmless=capture_generic(model, tok, g["harmless_benign"]))
    print("CAPTURE_DONE", flush=True)
