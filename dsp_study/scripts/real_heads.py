#!/usr/bin/env python3
"""real_heads.py: the first head of layer 0 of each source model of the study, with real inputs (exp.md D45).
For each model and length n it writes model_utils/heads/<model>_n<n>.npz: X of 8 runs (the input of the query
projection of layer 0, recorded by a hook while the model runs in float32 in PyTorch), the weights of head 0 with no
bias: Wq, Wk, Wv (d_model x 64) and Wo (64 x d_model), and the native length of the model. Above the native length,
X of a run joins the X of several inputs of the native length and is cut to n. The models and the datasets go to
model_utils/hf/ (the Hugging Face cache). Text: windows of the WikiText-2 test text. Images: validation images of
ImageNet-100, each of a new class.
Run it in the environment:  dsp_study/.env/bin/python -I dsp_study/scripts/real_heads.py [--models bert-tiny ...]"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
UTILS = STUDY / "model_utils"
os.environ["HF_HOME"] = str(UTILS / "hf")                 # before the import of transformers and datasets

import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer  # noqa: E402

D, RUNS = 64, 8
LONG = (128, 256, 512, 1024, 2048)
MODELS = {      # name: the Hugging Face repository, the kind of model, d_model, the native length, the lengths
    "bert-tiny": dict(repo="google/bert_uncased_L-2_H-128_A-2", kind="bert", dm=128, native=512, ns=LONG),
    "deit-t": dict(repo="facebook/deit-tiny-patch16-224", kind="vit", dm=192, native=197, ns=(197, 512, 1024, 2048)),
    "bert-mini": dict(repo="google/bert_uncased_L-4_H-256_A-4", kind="bert", dm=256, native=512, ns=LONG),
    "deit-s": dict(repo="facebook/deit-small-patch16-224", kind="vit", dm=384, native=197, ns=(197, 512, 1024, 2048)),
    "smollm-135m": dict(repo="HuggingFaceTB/SmolLM-135M", kind="llama", dm=576, native=2048, ns=LONG),
    "bert-base": dict(repo="google-bert/bert-base-uncased", kind="bert", dm=768, native=512, ns=LONG),
}


def projections(model):
    """The query, key, value and output projection (nn.Linear) of the attention of layer 0, by their names."""
    lin = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and re.search(r"(^|\.)layers?\.0\.", n)}
    pick = lambda *ends: next(m for n, m in lin.items() if n.endswith(ends))  # noqa: E731
    return pick(".query", ".q_proj"), pick(".key", ".k_proj"), pick(".value", ".v_proj"), pick("attention.output.dense", ".o_proj")


def head_weights(q, k, v, o):
    """Head 0 with no bias: Wq, Wk, Wv = the first 64 outputs of a projection (d_model x 64); Wo = the first 64 inputs
    of the output projection (64 x d_model)."""
    w = {n: m.weight[:D].T.detach().double().numpy().copy() for n, m in (("Wq", q), ("Wk", k), ("Wv", v))}
    w["Wo"] = o.weight[:, :D].T.detach().double().numpy().copy()
    return w


def text_tokens(tok):
    """The WikiText-2 test text as one list of token ids, with no special token."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(t for t in ds["text"] if t.strip())
    return tok(text, add_special_tokens=False, verbose=False)["input_ids"]


def text_runs(tok, ids, kind, n, native):
    """The inputs of each of the 8 runs, at 8 places of the text: one window of n tokens, or (above the native length)
    consecutive windows of the native length. BERT: [CLS], the tokens, [SEP] in each window."""
    m = min(n, native) - (2 if kind == "bert" else 0)
    step = len(ids) // RUNS
    for r in range(RUNS):
        windows = []
        for j in range(math.ceil(n / native)):
            w = ids[r * step + j * m:r * step + (j + 1) * m]
            windows.append(dict(input_ids=torch.tensor([[tok.cls_token_id] + w + [tok.sep_token_id] if kind == "bert" else w])))
        yield windows


def images(count):
    """`count` validation images of ImageNet-100, each of a new class (streamed)."""
    out, seen = [], set()
    for row in load_dataset("clane9/imagenet-100", split="validation", streaming=True):
        if row["label"] not in seen:
            seen.add(row["label"])
            out.append(row["image"].convert("RGB"))
            if len(out) == count:
                break
    return out


def record(name, spec):
    model = AutoModel.from_pretrained(spec["repo"], dtype=torch.float32).eval()   # SmolLM is stored in bfloat16
    q, k, v, o = projections(model)
    w = head_weights(q, k, v, o)
    seen, outs = [], {}
    q.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0][0].detach().double().numpy().copy()))
    for key, mod in (("Wq", q), ("Wk", k), ("Wv", v)):         # the outputs of the model, for the check below
        mod.register_forward_hook(lambda m, inp, out, key=key: outs.__setitem__(key, out[0, :, :D].detach().double().numpy()))
    native = spec["native"]
    if spec["kind"] == "vit":
        per = {n: math.ceil(n / native) for n in spec["ns"]}           # images in one run
        px = AutoImageProcessor.from_pretrained(spec["repo"])(images=images(RUNS * max(per.values())),
                                                              return_tensors="pt")["pixel_values"]
        batches = {n: [[dict(pixel_values=px[i:i + 1]) for i in range(r * k, (r + 1) * k)] for r in range(RUNS)]
                   for n, k in per.items()}
    else:
        tok = AutoTokenizer.from_pretrained(spec["repo"])
        ids = text_tokens(tok)
        batches = {n: list(text_runs(tok, ids, spec["kind"], n, native)) for n in spec["ns"]}
    for n, runs in batches.items():
        X = []
        with torch.no_grad():
            for inputs in runs:
                seen.clear()
                for kw in inputs:
                    model(**kw)
                X.append(np.concatenate(seen)[:n])
        X = np.stack(X)
        # the check: X W (+ the bias of the model) of the last input = the first 64 outputs of the model's projection
        diff = max(np.abs(seen[-1] @ w[key] + (0 if mod.bias is None else mod.bias[:D].detach().double().numpy()) - outs[key]).max()
                   for key, mod in (("Wq", q), ("Wk", k), ("Wv", v)))
        out = UTILS / "heads" / f"{name}_n{n}.npz"
        np.savez(out, X=X, native=native, **w)
        print(f"{out.name}: X {X.shape} from {len(runs[0])} input(s) per run (std {X.std():.3f}), Wq {w['Wq'].shape}; "
              f"X W against the model's Q, K, V of head 0: largest difference {diff:.1e}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    a = ap.parse_args(argv)
    (UTILS / "heads").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    for name in a.models:
        record(name, MODELS[name])
    return 0


if __name__ == "__main__":
    sys.exit(main())
