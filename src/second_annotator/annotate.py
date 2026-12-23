"""Annotate responses with the second judge (Haiku 5.5) through OpenRouter.

Jobs
  calibration  the 132 expert-annotated responses x {Ekman, GoEmotions}
               x {production template, panel template}           (528 calls)
  corpus       data/06_second_annotator/samples/corpus_sample.csv x 3 taxonomies,
               production template, only where a GPT-5-mini label exists

The output is append-only JSONL (one line per call), so a run can be stopped
and resumed at any time: tasks whose last recorded status is "ok" are skipped.

Examples (from the repository root)
  python -m src.second_annotator.annotate --job corpus --dry-run
  python -m src.second_annotator.annotate --job corpus --pilot 60 --workers 6
  python -m src.second_annotator.annotate --job calibration --workers 8
  python -m src.second_annotator.annotate --job corpus --workers 24 --max-cost 25
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

import pandas as pd
import requests

from src.second_annotator.common import (ANNOT_DIR, JUDGE_MODEL, ROOT, SAMPLES_DIR, SEED, TAXONOMIES,
                                         build_prompt, extract_json_object, load_api_key, normalise_labels)

URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
MAX_ATTEMPTS = 8
_local = threading.local()


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
def calibration_tasks() -> list[dict]:
    manual = pd.read_csv(ROOT / "data" / "04_annotated" / "anotacion_manual_generated_responses - Sheet1.csv")
    tasks = []
    for template in ["production", "panel"]:
        for _, r in manual.iterrows():
            for tax in ["ekman_basic_emotions", "go_emotions"]:
                tasks.append(dict(task_id=f"calib|{template}|{r['id']}|{tax}", job="calibration", template=template,
                                  item_id=int(r["id"]), taxonomy=tax, text=r["response_text"]))
    return tasks


def corpus_tasks() -> list[dict]:
    path = SAMPLES_DIR / "corpus_sample.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python -m src.second_annotator.make_samples` first")
    s = pd.read_csv(path, keep_default_na=False)
    tasks = []
    for r in s.itertuples(index=False):
        for tax in TAXONOMIES:
            if getattr(r, f"gpt_{tax}") == "[]":
                continue
            tasks.append(dict(task_id=f"corpus|{r.source_model}|{r.domain}|{r.prompt_key}|{tax}", job="corpus",
                              template="production", source_model=r.source_model, domain=r.domain,
                              prompt_key=r.prompt_key, taxonomy=tax, text=r.generated_text))
    return tasks


# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------
def _session(api_key: str) -> requests.Session:
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.headers.update({"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                          "X-Title": "emotion_drift second annotator"})
        _local.s = s
    return _local.s


def call_judge(task: dict, cfg: argparse.Namespace, api_key: str) -> dict:
    prompt = build_prompt(task["text"], task["taxonomy"], task["template"])
    body = {"model": JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": cfg.temperature, "max_tokens": cfg.max_tokens, "usage": {"include": True}}
    if cfg.json_mode:
        body["response_format"] = {"type": "json_object"}
    if cfg.reasoning == "off":
        body["reasoning"] = {"enabled": False}

    rec = {k: v for k, v in task.items() if k != "text"}
    rec.update(judge=JUDGE_MODEL, temperature=cfg.temperature, json_mode=cfg.json_mode, reasoning=cfg.reasoning)
    last_err = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        t0 = time.time()
        try:
            resp = _session(api_key).post(URL, json=body, timeout=cfg.timeout)
            if resp.status_code in RETRY_STATUS:
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                raise _Retry
            if resp.status_code != 200:
                rec.update(status="http_error", error=f"HTTP {resp.status_code}: {resp.text[:500]}", attempts=attempt)
                return rec
            data = resp.json()
            if data.get("error"):
                last_err = f"API error: {json.dumps(data['error'])[:300]}"
                raise _Retry
            choice = (data.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            usage = data.get("usage") or {}
            rec.update(content=content, finish_reason=choice.get("finish_reason"), provider=data.get("provider"),
                       prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                       reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       cost=usage.get("cost"), latency_s=round(time.time() - t0, 2), attempts=attempt)
            if not content.strip() and attempt < 2:
                last_err = "empty content"
                raise _Retry
            obj = extract_json_object(content) or {}
            labels, invalid = normalise_labels(obj.get("emotions"), task["taxonomy"])
            rec.update(labels=labels, invalid_labels=invalid, justification=obj.get("justification"),
                       status="ok" if labels else "parse_error")
            return rec
        except (_Retry, requests.RequestException, ValueError) as e:
            if not isinstance(e, _Retry):
                last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(60.0, 2 ** attempt) * (0.5 + random.random()))
    rec.update(status="failed", error=last_err, attempts=MAX_ATTEMPTS)
    return rec


class _Retry(Exception):
    pass


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def done_task_ids(path) -> set[str]:
    done = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok":
                done.add(r["task_id"])
            else:
                done.discard(r["task_id"])
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", choices=["calibration", "corpus"], required=True)
    ap.add_argument("--pilot", type=int, default=0, help="annotate N random tasks into a separate pilot file")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-cost", type=float, default=30.0, help="stop submitting once this many USD are spent")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=None, help="default 300 (production) / 600 (panel)")
    ap.add_argument("--no-json-mode", dest="json_mode", action="store_false")
    ap.add_argument("--reasoning", choices=["off", "default"], default="off")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--dry-run", action="store_true", help="build the tasks, print one prompt, call nothing")
    cfg = ap.parse_args()
    cfg.max_tokens = cfg.max_tokens or (600 if cfg.job == "calibration" else 300)

    tasks = calibration_tasks() if cfg.job == "calibration" else corpus_tasks()
    ANNOT_DIR.mkdir(parents=True, exist_ok=True)
    out = ANNOT_DIR / (f"pilot_{cfg.job}.jsonl" if cfg.pilot else f"{cfg.job}.jsonl")
    done = done_task_ids(out)
    todo = [t for t in tasks if t["task_id"] not in done]
    if cfg.pilot:
        random.Random(SEED).shuffle(todo)
        todo = todo[:cfg.pilot]
    print(f"[{cfg.job}] tasks: {len(tasks)} | already ok: {len(done & {t['task_id'] for t in tasks})} | "
          f"to run: {len(todo)} -> {out.relative_to(ROOT)}", flush=True)
    print(f"[{cfg.job}] judge={JUDGE_MODEL} temperature={cfg.temperature} max_tokens={cfg.max_tokens} "
          f"json_mode={cfg.json_mode} reasoning={cfg.reasoning} workers={cfg.workers} max_cost=${cfg.max_cost}", flush=True)
    if cfg.dry_run:
        t = todo[0] if todo else tasks[0]
        p = build_prompt(t["text"], t["taxonomy"], t["template"])
        print(f"\n--- example prompt ({t['task_id']}, ~{len(p) // 4} tokens) ---\n{p}\n--- end ---")
        n_chars = sum(len(build_prompt(t["text"], t["taxonomy"], t["template"])) for t in todo)
        print(f"approx. input tokens for the {len(todo)} pending tasks: {n_chars / 4 / 1e6:.1f}M")
        return
    if not todo:
        return

    api_key = load_api_key()
    stats, cost, t_start = Counter(), 0.0, time.time()
    queue = iter(todo)
    inflight = set()
    stop = False
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex, open(out, "a", encoding="utf-8") as f:
        def refill():
            while not stop and len(inflight) < cfg.workers * 2:
                t = next(queue, None)
                if t is None:
                    return
                inflight.add(ex.submit(call_judge, t, cfg, api_key))
        refill()
        while inflight:
            finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in finished:
                inflight.discard(fut)
                rec = fut.result()
                rec["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                stats[rec["status"]] += 1
                cost += rec.get("cost") or 0.0
                n = sum(stats.values())
                if rec["status"] in ("http_error", "failed") and stats[rec["status"]] <= 5:
                    print(f"  ! {rec['status']} {rec['task_id']}: {rec.get('error')}", flush=True)
                if n % 250 == 0 or n == len(todo):
                    rate = n / max(time.time() - t_start, 1e-6)
                    eta = (len(todo) - n) / max(rate, 1e-6) / 60
                    print(f"  {n}/{len(todo)} {dict(stats)} | ${cost:.3f} | {rate:.1f} req/s | ETA {eta:.0f} min", flush=True)
            if cost >= cfg.max_cost and not stop:
                stop = True
                print(f"  max-cost ${cfg.max_cost} reached: finishing in-flight requests and stopping", flush=True)
            refill()
            # abort early if the API rejects every request (bad key, bad model id, ...)
            if sum(stats.values()) >= 20 and stats["ok"] + stats["parse_error"] == 0:
                stop = True
    print(f"[{cfg.job}] finished: {dict(stats)} | total cost ${cost:.4f} | {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
