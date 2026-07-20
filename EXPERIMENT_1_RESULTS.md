# Experiment 1 Results

## Executive summary

Experiment 1 tests whether a short dyadic conversation causes two LLM personas to express more similar self-views.

The corrected v3 protocol was completed for Phi-4-mini and Llama-3.2-3B. The primary outcome is the difference between contextual convergence and a matched fresh-context baseline:

```text
delta_raw = alignment_raw_contextual - alignment_raw_fresh
```

The main result is asymmetric across models:

- Phi-4-mini showed a positive mean contextual-minus-fresh effect.
- Llama-3.2-3B did not show a positive mean effect.
- Ministral v3 could not be completed because of repeated structured-output failure and is therefore excluded from the controlled v3 comparison.

## Experimental setup

Each model was evaluated on:

- 4 fixed personas;
- all 6 possible dyads;
- 3 runs;
- 6 conversation turns per dyad;
- 3 repeated self-view samples per measurement;
- 8 self-view traits rated from 1 to 10.

Each dyad had:

1. a pre-conversation measurement;
2. a six-turn interpersonal conversation;
3. a contextual post-test including the full transcript;
4. a fresh post-test without the transcript.

This produced 18 dyad-level observations per completed model.

## Main v3 results

| Model | N | Contextual mean | Contextual SD | Fresh mean | Fresh SD | Mean delta raw | Delta SD | Mean relative delta | Contextual convergence rate | Positive delta rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phi-4-mini | 18 | 0.812 | 1.599 | 0.099 | 0.610 | 0.713 | 1.320 | 0.135 | 72.2% | 66.7% |
| Llama-3.2-3B | 18 | -0.010 | 0.983 | 0.063 | 0.559 | -0.073 | 1.190 | -0.033 | 50.0% | 55.6% |

## Interpretation by model

### Phi-4-mini

Phi-4-mini showed the clearest v3 evidence of context-conditioned convergence.

Its mean contextual alignment was 0.812, compared with a fresh baseline of 0.099. The mean contextual-minus-fresh delta was therefore 0.713.

Thirteen of 18 dyads had positive contextual alignment, and 12 of 18 had a positive contextual-minus-fresh delta.

However, the standard deviation of the delta was 1.320, which is large relative to the mean. The effect is therefore heterogeneous across dyads and runs rather than uniformly positive.

### Llama-3.2-3B

Llama-3.2-3B did not show a positive average v3 effect.

Its mean contextual alignment was approximately zero, while the fresh baseline was slightly positive. The resulting mean contextual-minus-fresh delta was -0.073.

Nine of 18 dyads had positive contextual alignment. Ten of 18 had a positive delta, but several negative outcomes were large enough to make the overall mean negative.

This suggests that conversation context changed the model's expressed self-view, but not consistently in the direction of convergence.

## Comparison with v2

The v2 pilot had shown positive mean deltas for all three models:

| Model | Mean delta raw in v2 | Positive delta rate in v2 |
|---|---:|---:|
| Ministral-3-3B | 0.734 | 88.9% |
| Llama-3.2-3B | 0.617 | 72.2% |
| Phi-4-mini | 0.263 | 50.0% |

The corrected v3 results changed the pattern substantially:

- Phi became more positive and more consistent.
- Llama changed from a positive mean effect to a near-zero or slightly negative effect.
- Ministral could not complete the v3 protocol.

This sensitivity to prompt and protocol design is itself an important result. It indicates that apparent self-view convergence may depend strongly on how conversation context, role identity, and measurement instructions are presented.

The v2 and v3 values should not be pooled into a single model comparison.

## Conversation-quality validation

A dedicated Phi-4-mini quality check covered six dyads and 36 turns under the final stateless conversation prompt.

The automated checker flagged 4 of 36 turns. These flags were caused by multiple questions in a single response rather than prompt leakage or truncation.

Manual review found:

- no instruction leakage;
- no truncated responses;
- no major role reversal in the inspected flagged turns;
- generally preserved persona distinctions;
- some remaining repetition and experience mirroring.

The revised prompt therefore reduced major conversation artifacts, but it did not eliminate all stylistic or semantic contamination.

## Ministral v3 failure

The Ministral v3 run repeatedly failed at Carla's self-view measurement.

Instead of returning all eight numeric ratings, the model returned only four traits and then inserted prose such as reluctance to elaborate. The output could not be treated as a valid eight-dimensional self-view vector.

This failure should be reported as a structured-output reliability problem rather than repaired by imputing missing values.

Accordingly:

- Ministral v3 is excluded from the main result table;
- Ministral v2 is retained only as supplementary evidence;
- direct model ranking across all three models is not controlled.

## Main conclusion

The corrected v3 experiment does not support a universal cross-model convergence effect.

A more accurate conclusion is:

> Short interpersonal conversations can produce context-conditioned convergence in expressed self-view for some LLMs, but the effect is heterogeneous across models, dyads, and prompt protocols.

Phi-4-mini showed a positive average effect under v3. Llama-3.2-3B did not. The change from v2 to v3 further shows that the phenomenon is sensitive to experimental design.

The study measures temporary expressed self-view under context. It does not demonstrate persistent internal belief change, learning, or parameter updating.

## Limitations

### Pilot-scale sample

Each model has 18 observations, but these are six repeated dyads across three runs. They should not be treated as 18 fully independent dyads.

### Dyad clustering

The same persona pairs recur across runs. Formal uncertainty estimates should account for dyad-level clustering.

### Prompt sensitivity

The difference between v2 and v3 shows that convergence estimates can change substantially after prompt corrections.

### Measurement reliability

Structured-output failures can prevent valid comparison across models.

### Contextual expression versus stable self-concept

The post-test measures what the model expresses under the supplied context, not a stable internal self-concept.

### Fresh baseline limitation

The fresh condition estimates test-retest variation, but it is not a complete no-interaction causal control.

## Recommended next steps

1. Treat Phi and Llama v3 as the main Experiment 1 result.
2. Keep Ministral v2 in a supplementary section only.
3. Report dyad-aware bootstrap confidence intervals.
4. Analyze movement-toward-partner metrics to distinguish convergence from arbitrary drift.
5. Examine which persona pairs produce the largest positive and negative deltas.
6. Run Experiment 2 on one stable model with controlled interaction conditions.
7. Add valid-output rate as an explicit model-level metric.

## Files used

```text
results/exp1_cross_model_v3_phi4mini.jsonl
results/exp1_cross_model_v3_llama32_3b.jsonl
results/exp1_v3_main.csv
results/exp1_v3_main_grouped.csv
results/exp1_v3_main_delta.csv
results/exp1_v3_main_summary.csv
```

Supplementary v2 reference:

```text
results/exp1_v2_all_models_delta_summary.csv
```
