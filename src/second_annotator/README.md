# Second annotator (Claude Haiku 5.5)

A check of GPT-5-mini as the only annotator (Appendix A): its agreement with the
experts was measured on 132 AI-centric responses only, on label sets and not
on the primary label the probes use. This folder re-annotates a random sample
of responses from all three domains with a second judge from another model
family, `anthropic/claude-haiku-5.5` via OpenRouter, using the exact production
prompt GPT-5-mini received.

Run every command from the repository root. The OpenRouter key is read from
`OPENROUTER_API_KEY` in `.env` (gitignored).

## Steps

```bash
# 1. Sample responses and extract GPT-5-mini's labels (local, no API calls)
python -m src.second_annotator.make_samples

# 2. Annotate (OpenRouter). Append-only output: stop with Ctrl+C at any time
#    and rerun the same command to resume.
python -m src.second_annotator.annotate --job calibration --workers 8
python -m src.second_annotator.annotate --job corpus --workers 24 --max-cost 25

# 3. Agreement analyses (local)
python -m src.second_annotator.analyze_agreement
```

Before a full run, `--dry-run` prints one prompt and the token count without
calling the API, and `--pilot N` annotates N random tasks into
`annotations/pilot_<job>.jsonl` (analyse with `analyze_agreement --pilot`).

## Design

| Block | What | Calls |
|---|---|---|
| Calibration | 132 expert-annotated responses x {Ekman, GoEmotions} x {production, panel template} | 528 |
| Corpus, primary models | Llama-2-7b, Qwen2.5-14B x 3 domains x 2,000 responses x 3 taxonomies | 36,000 |
| Corpus, other models | 5 models x 3 domains x 1,000 responses x 3 taxonomies | 43,724 |

* **Same stimuli for every model.** One random permutation (seed 42) of the
  usable prompt_keys per domain. The first 2,000 keys form the primary-model
  sample; the first 1,000 (a subset) form the sample of the other five models.
* **Usable key:** identical prompt across the 7 models, non-empty response and
  a valid GPT-5-mini Ekman label in all 7 models.
* **Missing GPT-5-mini labels.** The GPT-5-mini batch files of GLM-4-32B and
  gemma-4-12b (AI-centric) lack Plutchik and GoEmotions for prompts
  9000-17999 (GLM) and 13500-17999 (Gemma): a 9,000-request chunk was saved
  twice and the next one never. Ekman is complete, so the paper (Ekman only
  for these models) is not affected. Those cells are not annotated by Haiku,
  which leaves 575 (GLM) and 787 (Gemma) comparable AI-centric responses for
  Plutchik and GoEmotions.
* **Prompts.** `production` = `create_prompt` + `TAXONOMIES` of
  `src/nlp/responses_annotation.py` (the full-corpus annotation); `panel` =
  `create_annotation_prompt` + `definitions_of_emotions` of
  `src/nlp/llm_annotators_test.py` (the seven-judge calibration, asks for a
  justification). Both are extracted verbatim with `ast`, not copied.
* **Judge settings:** temperature 0, reasoning disabled, JSON response format,
  max_tokens 300 (600 for the panel template). Every output line records them.

## Outputs (`data/06_second_annotator/`)

* `samples/`: `corpus_sample.csv`, `gpt5mini_labels.csv.gz`, `sample_report.txt`
* `annotations/`: `calibration.jsonl`, `corpus.jsonl` (one line per call:
  labels, raw output, tokens, cost, provider, status)
* `results/`: `calibration_agreement.csv` (every judge vs experts),
  `calibration_haiku_vs_gpt5mini.csv`, `corpus_agreement.csv` (per model x
  domain x taxonomy), `corpus_agreement_pooled.csv`,
  `corpus_confusion_primary.csv`, `corpus_label_distribution.csv`,
  `coverage.csv`
