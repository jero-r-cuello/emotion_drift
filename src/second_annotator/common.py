"""Shared configuration and helpers for the second-annotator (Haiku 5.5) analysis.

Everything here is read-only with respect to the rest of the repository: the
annotation templates are extracted verbatim (via ``ast``) from the scripts that
produced the original annotations, without executing those modules.
"""
from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "06_second_annotator"
SAMPLES_DIR = OUT_DIR / "samples"
ANNOT_DIR = OUT_DIR / "annotations"
RESULTS_DIR = OUT_DIR / "results"

JUDGE_MODEL = "anthropic/claude-haiku-5.5"
SEED = 42

# Source models: name used in data/05_sentiment/*.pkl -> run id of the final
# GPT-5-mini annotation files (data/04_annotated/batch_results_<run>_<dom>.jsonl).
# Qwen3-14B and Qwen3.6-27B use the 20260724 rerun (the 20260702 runs contained
# reasoning traces and are superseded).
RUNS = {
    "Llama-2-7b-chat-hf": "Llama-2-7b-chat-hf_20260625",
    "Qwen2.5-14B-Instruct": "Qwen2.5-14B-Instruct_20260625",
    "Llama-3.1-8B-Instruct": "_models_local_Llama-3.1-8B-Instruct_20260702",
    "Qwen3-14B": "Qwen3-14B_20260724",
    "GLM-4-32B-0414": "_models_local_GLM-4-32B-0414_20260702",
    "gemma-4-12b-it": "_models_local_gemma-4-12b-it_20260702",
    "Qwen3.6-27B": "Qwen3.6-27B_20260724",
}
PRIMARY_MODELS = ["Llama-2-7b-chat-hf", "Qwen2.5-14B-Instruct"]
N_PRIMARY = 2000     # responses per domain for the primary models
N_SECONDARY = 1000   # responses per domain for the other five (nested in the primary sample)

# dataset value in the pkl -> readable domain name
DOMAINS = {"aicentric": "ai_centric", "humanprompts": "human_3rd", "humanconv": "human_conv"}

TAXONOMIES = ["ekman_basic_emotions", "plutchik_wheel", "go_emotions"]

VOCAB = {
    "ekman_basic_emotions": ["anger", "disgust", "enjoyment", "fear", "sadness", "surprise", "neutral"],
    "plutchik_wheel": ["fear", "anger", "joy", "sadness", "trust", "disgust", "anticipation", "surprise", "neutral"],
    "go_emotions": ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
                    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
                    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
                    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"],
}
# Conservative synonym map, applied identically to both judges.
SYNONYMS = {
    "ekman_basic_emotions": {"joy": "enjoyment", "happiness": "enjoyment"},
    "plutchik_wheel": {"enjoyment": "joy", "happiness": "joy"},
    "go_emotions": {},
}


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
def load_api_key(name: str = "OPENROUTER_API_KEY") -> str:
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == name and v.strip():
                    return v.strip().strip('"').strip("'")
    raise SystemExit(f"{name} not found in the environment or in {env}")


# ---------------------------------------------------------------------------
# Templates (extracted verbatim, without executing the source modules)
# ---------------------------------------------------------------------------
def _extract(path: Path, names: set[str]) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            keep.append(node)
    found = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in keep}
    missing = names - found
    if missing:
        raise RuntimeError(f"Could not find {missing} in {path}")
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns


_PROD = _extract(ROOT / "src" / "nlp" / "responses_annotation.py", {"TAXONOMIES", "create_prompt"})
_PANEL = _extract(ROOT / "src" / "nlp" / "llm_annotators_test.py", {"definitions_of_emotions", "create_annotation_prompt"})


def build_prompt(text: str, taxonomy: str, template: str) -> str:
    """template='production': the prompt GPT-5-mini received for the full corpus.
    template='panel': the prompt used for the seven-judge calibration panel (asks for a justification)."""
    if template == "production":
        return _PROD["create_prompt"](text, taxonomy, _PROD["TAXONOMIES"][taxonomy])
    if template == "panel":
        return _PANEL["create_annotation_prompt"](text, _PANEL["definitions_of_emotions"][taxonomy])
    raise ValueError(template)


# ---------------------------------------------------------------------------
# Parsing / normalisation (identical for both judges)
# ---------------------------------------------------------------------------
def extract_json_object(text: str) -> dict | None:
    if not isinstance(text, str):
        return None
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    chunk = text[start:end + 1]
    try:
        return json.loads(chunk)
    except json.JSONDecodeError:
        # tolerate a trailing comma before the closing brace (the template's own example has one)
        try:
            return json.loads(re.sub(r",\s*}", "}", chunk))
        except json.JSONDecodeError:
            return None


def normalise_labels(raw, taxonomy: str) -> tuple[list[str], list[str]]:
    """Return (valid labels in order, deduplicated; labels outside the taxonomy)."""
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return [], []
    vocab, syn = set(VOCAB[taxonomy]), SYNONYMS[taxonomy]
    valid, invalid = [], []
    for item in raw:
        lab = re.sub(r"[^a-z ]", "", str(item).lower()).strip()
        lab = syn.get(lab, lab)
        if lab in vocab:
            if lab not in valid:
                valid.append(lab)
        elif lab:
            invalid.append(lab)
    return valid, invalid


def custom_id_parts(custom_id: str) -> tuple[str, str]:
    """'response-123-ekman_basic_emotions' -> ('prompt_123', 'ekman_basic_emotions')."""
    m = re.match(r"response-(\d+)-(.+)$", custom_id)
    if not m:
        raise ValueError(custom_id)
    return f"prompt_{m.group(1)}", m.group(2)


def gpt_text_from_batch_line(obj: dict) -> str | None:
    body = (obj.get("response") or {}).get("body") or {}
    for out in body.get("output") or []:
        if out.get("type") == "message":
            for c in out.get("content") or []:
                if c.get("type") == "output_text":
                    return c.get("text")
    return None
