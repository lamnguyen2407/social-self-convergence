# Multi-model Self-View Convergence

This project runs a corrected cross-model replication of the self-view convergence experiment.
It intentionally does **not** use the paper's Gemma model or the teammate repo's Qwen2.5-7B model.

## What is fixed

- Conversation history is actually included in the contextual post-test.
- A separate fresh-context post-test estimates ordinary test-retest noise.
- Measurement temperature is lower than conversation temperature.
- Full vectors, transcripts, per-agent movement, raw alignment, relative alignment, and scale-normalized alignment are saved.
- Runs use deterministic seed schedules and the same question assignment across models.

## 1. Create the environment on Windows PowerShell

```powershell
cd C:\path\to\self-view-convergence-multimodel
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
pip install pytest
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Add local models

Create a `models` directory and put one or more GGUF files inside it.
For a CPU-only laptop, start with a Q4_K_M quantization of a 3B-4B instruct model.

Copy the example config:

```powershell
Copy-Item configs\models.example.json configs\models.local.json
```

Edit `configs\models.local.json` so each `path` exactly matches the downloaded filename.
You may initially keep only one model entry.

Recommended model families for Experiment 1:

- Phi-4-mini-instruct (3.8B)
- Llama-3.2-3B-Instruct (3B)
- Ministral-3-3B-Instruct-2512 (3B)

## 3. Validate code before loading a model

```powershell
python -m pytest -q
python -m py_compile run.py analyze.py src\backend.py src\metrics.py src\prompts.py src\runner.py
```

## 4. First smoke run

Set `runs` to 1 from the command line and run only one model:

```powershell
python run.py --config configs\exp1_cross_model.json --models configs\models.local.json --model phi4mini --runs 1
```

The initial code runs all six dyads. On a CPU laptop this can take time because each dyad includes repeated pre/post measurements.
For a very fast syntax-only check, temporarily set these values in `configs/exp1_cross_model.json`:

```json
"turns": 2,
"self_view_samples": 1
```

Restore `turns=6` and `self_view_samples=3` before collecting pilot data.

## 5. Analyze results

```powershell
python analyze.py results\exp1_cross_model_phi4mini.jsonl --out results\exp1_summary.csv
```

Important columns:

- `alignment_raw = D_pre - D_post`
- `alignment_relative = (D_pre - D_post) / D_pre`
- `alignment_scale_normalized = alignment_raw / D_max`
- `movement_a`, `movement_b`: how much each agent changed
- `toward_partner_a`, `toward_partner_b`: positive values indicate movement toward the partner's initial vector
- `post_mode=contextual`: immediate conversation-context effect
- `post_mode=fresh`: test-retest baseline without the transcript

## Experiment 1 decision rule

Do not compare models from a single run. Complete at least 3 pilot runs first, then preferably 10 runs per model. Compare:

1. mean contextual raw/relative alignment;
2. fresh-context alignment as a noise baseline;
3. contextual minus fresh alignment;
4. convergence rate across dyads;
5. valid-output and persona-consistency errors.
