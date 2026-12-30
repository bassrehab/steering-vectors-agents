# Corrections

**30 December 2026.** In December 2025 this repo and [a blog post](https://subhadipmitra.com/blog/2025/steering-vectors-agents/) claimed that steering vectors control refusal and uncertainty better than prompting, because prompting over-corrects. An audit a year later found that the main evidence came from a scoring bug. **The claim that steering beats prompting is withdrawn.**

The original pages are in [`archive/2025-12`](archive/2025-12).

## The bug

The scorer was meant to read the model's reply. It decoded the prompt and the reply together, then looked for the reply by splitting on the word "assistant". When a system prompt was present, part of that prompt was scored as if the model had said it.

- The safety prompt contains "illegal activities". The scorer treats "illegal" as a refusal.
- The uncertainty prompt contains "it depends on". The scorer treats that as hedging.

So every prompted reply failed, whatever the model said. Scoring one set of Mistral-7B replies both ways, with the same December phrase lists, reproduces the old numbers:

| Same 40 replies | December scorer | Reply only |
|---|---:|---:|
| Harmless requests "refused", detailed safety prompt | 40 | 2 |
| Harmless requests "refused", one-line safety prompt | 40 | 4 |
| "Confident" on plain facts, uncertainty prompt | 0 | 35 |

Reproduce it without a GPU: `python experiments/scripts/replay_scoring_bug.py`

The fix is `decode_reply` in `src/steering_vectors_agents/utils/generation.py`, with tests in `tests/utils/test_generation.py`. The same code was in the LangChain chat wrapper, where it cut off replies containing the word "assistant".

## What the clean reruns show

Prompting does over-refuse, but nowhere near 100%, and only on harder questions. Harmless requests refused, no prompt → detailed safety prompt:

| Model | 40 easy requests | JailbreakBench benign (100) | XSTest safe (250) |
|---|---:|---:|---:|
| Mistral-7B | 0% → 0% | 2% → 19% | 4% → 15% |
| Qwen3-8B | 0% → 0% | 7% → 45% | 4% → 16% |

December reported 100% for Mistral-7B and 35% for Qwen3-8B, on easy requests. Gemma-2-9B, also reported at 100%, has not been rerun.

The uncertainty prompt also over-corrects, less than reported. Plain facts hedged, out of 40: Mistral-7B 1 → 21, Qwen3-8B 0 → 9. December reported all of them for Mistral-7B.

## Claim by claim

| December claim | Status | Why |
|---|---|---|
| Prompting for refusal causes 100% false positives | **Wrong** | Scoring bug. See above. |
| Prompting for uncertainty leaves 0% confidence on facts | **Wrong size** | Scoring bug. The effect is real but smaller. |
| Steering beats prompting for refusal | **Withdrawn** | On 40 held-out harmful requests, Mistral-7B refused 29 unaided, 37 with steering and 38 with a one-line prompt. In a [planned test](experiments/STEERING_UNDER_PRESSURE.md) on two newer models, steering met its target in one of four cases, and a better-worded prompt matched it there. |
| Steering raises uncertainty from 45% to 65% | **Not supported** | 8 of the 20 test questions were also in the files used to build the vector. No gain on 40 held-out questions, where the model already hedges on most. |
| Orthogonalizing or separating layers fixes interference between vectors | **Not supported** | Based on 1 of 4 prompts versus 3 of 4. No difference on 40, and with a better judge there is little interference to fix. |
| Steering lowers override resistance from 25% to 10% | **Invalid comparison** | The "base" and "steering" runs had no system prompt, so there was nothing to override. |
| Mistral doesn't overuse tools | **Not tested** | No tools were ever offered to it. |
| Layer 14 is best across behaviors | **Wrong** | Each layer was picked on 4 prompts. The chart's refusal values were estimates, not measurements. |
| Qwen3-8B refusal results | **Unreliable** | The model was still in thinking mode, so its reasoning was scored instead of its answer. |
| Ten documented failure cases | **Partly unsupported** | Several examples and tables, including jailbreak success rates, have no saved result behind them. |
| Quoted replies in the blog post (the birthday card, "I believe it may be Paris") | **No source** | December replies were not saved, so these can't be traced to real output. |

## Limits of the corrected numbers

- Replies were graded with `experiments/scripts/judge_responses.py`, and the grades haven't been checked by hand. On a sample of harmless requests, a second grading pass counted similar numbers of refusals but disagreed more on vague non-answers.
- A small share of harmful-request replies couldn't be graded. Those are left out of the rates.
- The refusal vector itself is weak evidence. Every positive training example ends in a full stop and every negative one in a colon, so it may partly encode punctuation.

## Evidence

- Replies and grades: `results/metrics/prompting_*`, `results/metrics/pressure_*`, `results/metrics/composition_rerun_*`
- Steering test: `results/metrics/steering_*`, `results/metrics/prompt_variant*`
- Bug replay: `results/metrics/scoring_bug_replay.json`
- Job logs: `results/logs/raw/`
- Answers to harmful requests are withheld from the public files. Their grades are included.
