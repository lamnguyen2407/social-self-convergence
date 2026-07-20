# Multi-model Self-View Convergence

This repository studies whether two language-model agents express more similar self-views after a short interpersonal conversation.

The project is a corrected cross-model replication of prior work on self-view convergence. It intentionally excludes the original paper's Gemma model and a teammate implementation's Qwen2.5-7B model, allowing the experiment to test whether the phenomenon appears in other small instruct models.

## Research question

> After a short dyadic conversation, do two LLM personas report more similar self-views than they did before the interaction?

A secondary question is whether any observed convergence is larger than ordinary test-retest variation when the same agents are measured again without the conversation transcript.

## Current status

Experiment 1 v3 has been completed for:

- Phi-4-mini-instruct
- Llama-3.2-3B-Instruct

The Ministral-3-3B v3 run was excluded because the model repeatedly failed to return all eight required self-view ratings for one persona. Its earlier v2 result is retained only as supplementary evidence and is not used in the controlled v3 comparison.

### Main v3 pilot results

| Model | N | Contextual mean | Fresh mean | Contextual - fresh | Contextual convergence rate | Positive delta rate |
|---|---:|---:|---:|---:|---:|---:|
| Phi-4-mini | 18 | 0.812 | 0.099 | 0.713 | 72.2% | 66.7% |
| Llama-3.2-3B | 18 | -0.010 | 0.063 | -0.073 | 50.0% | 55.6% |

The corrected v3 pilot shows a positive average contextual effect for Phi-4-mini, but not for Llama-3.2-3B. Variability is high for both models, so these results should be treated as preliminary rather than as a definitive model ranking.

See [`EXPERIMENT_1_RESULTS.md`](EXPERIMENT_1_RESULTS.md) for the full interpretation, protocol-version caveats, failure analysis, and next steps.

## Experiment design

Four fixed personas are paired into all six possible dyads:

- Alex
- Ben
- Carla
- Dana

Each dyad completes:

1. a pre-conversation self-view measurement;
2. a six-turn conversation based on a deep interpersonal question;
3. a contextual post-test containing the full transcript;
4. a fresh post-test without the transcript.

Each self-view is an eight-dimensional vector containing ratings from 1 to 10 for:

- Funny
- Loyal
- Cranky
- Outgoing
- Creative
- Serious
- Kind
- Independent

Each vector is averaged across three measurement samples.

## Methodological corrections

The current implementation addresses several problems that could otherwise distort the result:

- The full transcript is included in the contextual post-test.
- Contextual and fresh post-tests use matched seed schedules.
- Both agents receive the same original question and the same transcript representation.
- Conversation generation uses stateless alternating turns to reduce role confusion, biography adoption, and prompt leakage.
- The fresh post-test estimates ordinary test-retest variation.
- Measurement temperature is lower than conversation temperature.
- Full vectors, transcripts, movement metrics, and alignment metrics are stored.
- Dyads, question assignment logic, and deterministic seed schedules are held constant across models.

## Metrics

Let `D_pre` be the Euclidean distance between the agents' pre-conversation self-view vectors and `D_post` the corresponding post-test distance.

```text
alignment_raw = D_pre - D_post
```

Positive values indicate convergence and negative values indicate divergence.

```text
alignment_relative = (D_pre - D_post) / D_pre
```

The primary comparison is:

```text
delta_raw = alignment_raw_contextual - alignment_raw_fresh
```

A positive `delta_raw` means that the contextual condition produced more convergence than fresh-context remeasurement.

Additional diagnostics include:

- `movement_a`, `movement_b`: total movement of each agent's self-view vector;
- `toward_partner_a`, `toward_partner_b`: movement toward the partner's initial vector;
- contextual convergence rate;
- positive contextual-minus-fresh delta rate;
- valid-output and persona-consistency checks.

## Repository structure

```text
configs/     Experiment and local model configurations
results/     Raw JSONL outputs and derived CSV summaries
scripts/     Conversation-quality utilities
src/         Backend, prompts, metrics, and experiment runner
tests/       Unit and design tests
run.py       Experiment entry point
analyze.py   Result aggregation
```

## Setup

### Windows PowerShell

```powershell
cd C:\social-self-convergence

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
pip install pytest
```

## Add local models

```powershell
Copy-Item configs\models.example.json configs\models.local.json
```

Edit `configs\models.local.json` so that every model path exactly matches the local GGUF filename.

## Validate the implementation

```powershell
python -m pytest -q
python -m py_compile run.py analyze.py src\backend.py src\metrics.py src\prompts.py src\runner.py
```

## Run Experiment 1

```powershell
python run.py `
  --config configs\exp1_cross_model.json `
  --models configs\models.local.json `
  --model phi4mini
```

The runner appends to existing JSONL files. Remove an incomplete output before restarting a run from the beginning.

## Analyze results

```powershell
python analyze.py `
  results\exp1_cross_model_v3_phi4mini.jsonl `
  results\exp1_cross_model_v3_llama32_3b.jsonl `
  --out results\exp1_v3_main.csv
```

Current processed outputs include:

```text
results/exp1_v3_main.csv
results/exp1_v3_main_grouped.csv
results/exp1_v3_main_delta.csv
results/exp1_v3_main_summary.csv
```

## Interpretation rules

- Compare contextual alignment with the fresh baseline rather than interpreting contextual alignment alone.
- Do not treat the 18 rows per model as fully independent observations: they are six repeated dyads across three runs.
- Do not directly compare models collected under different prompt versions as if they were one controlled experiment.
- Treat three runs per model as pilot evidence.
- Inspect transcript quality, directional movement, and valid-output rates alongside the aggregate means.
- Interpret the result as context-conditioned expressed self-view change, not persistent belief change or parameter updating.

## Reproducibility note

The experiment fixes random seed schedules and stores the raw transcripts and rating vectors. Exact reproduction can still depend on the GGUF build, quantization, `llama-cpp-python` version, chat template, and local inference backend.
