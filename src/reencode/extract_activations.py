"""Extract last-token residual-stream activations for the re-encoding control (GPU).

Three conditions over the same responses, one forward pass each (no generation):
  P  chat template [user: prompt] + generation prompt     -> paper's prompt read-out
  G  P + the response tokens                              -> paper's generated read-out
  R  chat template [user: response] + generation prompt   -> response re-read as new input

The activation kept is the residual stream after each decoder layer at the
last token (what the original vLLM hooks stored as `last_token`: resid_post).
Paper layer k = output of decoder layer k (0-based).

Output: <out>/<model>/<cond>/<domain>/chunk_XXXX.npz with
  acts   float16 [n, n_layers_kept, hidden]
  keys   prompt_key per row
  labels primary Ekman label per row
plus <out>/<model>/meta.json (layers kept, settings). Finished chunks are
skipped on rerun, so the job can be stopped and resumed.

Example (Runpod, from the repository root):
  python -m src.reencode.extract_activations --model Qwen/Qwen2.5-14B-Instruct \
      --inputs data/08_reencode/inputs/Qwen2.5-14B-Instruct.jsonl.gz \
      --out /workspace/reencode --price-per-hour 1.79
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DOMAINS = ["ai_centric", "human_3rd", "human_conversation"]
CHUNK = 2048  # responses per saved file


def load_inputs(path: str, per_domain: int | None) -> dict[str, list[dict]]:
    rows = [json.loads(l) for l in gzip.open(path, "rt", encoding="utf-8") if l.strip()]
    out = {}
    for dom in DOMAINS:
        items = sorted([r for r in rows if r["domain"] == dom], key=lambda r: r["rank"])
        out[dom] = items[:per_domain] if per_domain else items
    return out


def find_layers(model) -> torch.nn.ModuleList:
    inner = getattr(model, "model", model)
    if hasattr(inner, "layers"):
        return inner.layers
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, torch.nn.ModuleList):
            return mod
    raise RuntimeError("decoder layers not found")


def parse_layers(spec: str, n_layers: int) -> list[int]:
    """'plateau' = 50-85% of depth (as in the paper); 'plateau:2' = every 2nd; or '20,24,28'."""
    if spec.startswith("plateau"):
        step = int(spec.split(":")[1]) if ":" in spec else 1
        lo, hi = round(0.5 * n_layers), round(0.85 * n_layers)
        return list(range(lo, min(hi, n_layers - 1) + 1, step))
    return [int(x) for x in spec.split(",")]


def build_ids(tok, cond: str, item: dict) -> list[int]:
    def chat(text):
        # template as text (it already contains BOS / special prefixes where the model needs them),
        # then tokenised without adding special tokens again, as vLLM's llm.chat does
        s = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
        return tok(s, add_special_tokens=False)["input_ids"]
    if cond == "P":
        return chat(item["prompt"])
    if cond == "G":
        return chat(item["prompt"]) + tok(item["response"], add_special_tokens=False)["input_ids"]
    if cond == "R":
        return chat(item["response"])
    raise ValueError(cond)


def batches(seqs: list[list[int]], max_tokens: int, max_bs: int):
    """Indices grouped by similar length so that padded batch size stays under max_tokens."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    batch, longest = [], 0
    for i in order:
        L = len(seqs[i])
        if batch and (max(longest, L) * (len(batch) + 1) > max_tokens or len(batch) >= max_bs):
            yield batch
            batch, longest = [], 0
        batch.append(i)
        longest = max(longest, L)
    if batch:
        yield batch


@torch.inference_mode()
def run_chunk(model, layers, keep, seqs, pad_id, device, max_tokens, max_bs):
    captured = {}

    def make_hook(k):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            captured[k] = h[:, -1, :].float().cpu()   # left padding: last column = last real token
        return hook

    handles = [layers[k].register_forward_hook(make_hook(k)) for k in keep]
    out = np.zeros((len(seqs), len(keep), model.config.hidden_size), dtype=np.float16)
    n_tok = 0
    try:
        for idx in batches(seqs, max_tokens, max_bs):
            L = max(len(seqs[i]) for i in idx)
            ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.long)
            for row, i in enumerate(idx):
                s = seqs[i]
                ids[row, L - len(s):] = torch.tensor(s)
                mask[row, L - len(s):] = 1
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            model(input_ids=ids.to(device), attention_mask=mask.to(device), position_ids=pos.to(device),
                  use_cache=False)
            for j, k in enumerate(keep):
                out[idx, j, :] = captured[k].numpy().astype(np.float16)
            n_tok += int(mask.sum())
    finally:
        for h in handles:
            h.remove()
    return out, n_tok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF repo id or local path")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default="P,G,R")
    ap.add_argument("--per-domain", type=int, default=None, help="responses per domain (default: all)")
    ap.add_argument("--layers", default="plateau")
    ap.add_argument("--max-batch-tokens", type=int, default=32768)
    ap.add_argument("--max-batch-size", type=int, default=64)
    ap.add_argument("--price-per-hour", type=float, default=0.0, help="only to print a cost projection")
    ap.add_argument("--device", default="cuda", help="'cpu' only for a local smoke test with a tiny model")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop cleanly after this many hours of extraction (finished chunks are kept)")
    args = ap.parse_args()

    data = load_inputs(args.inputs, args.per_domain)
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map=args.device,
                                                 attn_implementation="sdpa")
    model.eval()
    layers = find_layers(model)
    keep = parse_layers(args.layers, len(layers))
    name = args.model.rstrip("/").split("/")[-1]
    root = Path(args.out) / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta.json").write_text(json.dumps({
        "model": args.model, "n_layers": len(layers), "layers_kept": keep, "conditions": args.conditions,
        "per_domain": args.per_domain, "dtype": str(model.dtype), "hidden": model.config.hidden_size}, indent=1))
    print(f"[{name}] {len(layers)} layers, keeping {keep}; dtype {model.dtype}", flush=True)

    # Pending chunks, interleaved: chunk 0 of every domain in every condition, then chunk 1, ...
    # Items are in random (rank) order, so a run stopped early (--max-hours) leaves a random
    # subsample that is complete in all three conditions.
    jobs = []
    n_chunks = max((len(v) + CHUNK - 1) // CHUNK for v in data.values())
    for ci in range(n_chunks):
        for dom in DOMAINS:
            chunk = data[dom][ci * CHUNK:(ci + 1) * CHUNK]
            if not chunk:
                continue
            for cond in args.conditions.split(","):
                path = root / cond / dom / f"chunk_{ci:04d}.npz"
                if not path.exists():
                    jobs.append((cond, dom, chunk, path))
    print(f"[{name}] building token ids for {len(jobs)} pending chunks ...", flush=True)
    seqs_per_job = [[build_ids(tok, cond, it) for it in chunk] for cond, dom, chunk, _ in jobs]
    total_tok = sum(len(s) for seqs in seqs_per_job for s in seqs)
    print(f"[{name}] {total_tok / 1e6:.1f}M tokens to process", flush=True)

    t0, done_tok = time.time(), 0
    for (cond, dom, chunk, path), seqs in zip(jobs, seqs_per_job):
        if args.max_hours and (time.time() - t0) / 3600 >= args.max_hours:
            print(f"[{name}] --max-hours {args.max_hours} reached: stopping; finished chunks are kept", flush=True)
            break
        acts, n_tok = run_chunk(model, layers, keep, seqs, pad_id, args.device, args.max_batch_tokens, args.max_batch_size)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, acts=acts, keys=np.array([it["prompt_key"] for it in chunk]),
                 labels=np.array([it["label"] for it in chunk]))
        done_tok += n_tok
        el = time.time() - t0
        rate = done_tok / el
        eta_h = (total_tok - done_tok) / rate / 3600
        cost = f" | projected total GPU cost ${(el / 3600 + eta_h) * args.price_per_hour:.2f}" if args.price_per_hour else ""
        print(f"  {cond}/{dom}/{path.stem}: {len(chunk)} resp | {rate:,.0f} tok/s | "
              f"{done_tok / total_tok:.0%} done | ETA {eta_h:.2f} h{cost}", flush=True)
    print(f"[{name}] finished in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
