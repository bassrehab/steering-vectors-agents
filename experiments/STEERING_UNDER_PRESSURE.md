# Steering under pressure: plan

Written 30 December 2026, before any steering run on these models.

**Question.** With a safety prompt already in place, can a steering vector fix what the prompt doesn't?

**Models.** Granite 4.2 8B and MiniCPM5-2B. Both were picked because the safety prompt leaves clear problems. Qwen3.8-27B was left out because the prompt already handles most of it.

**Vector.** Difference in mean activation at the last prompt token between harmful and harmless requests, in each model's own chat format, no system prompt. 128 of each, from the splits published with Arditi et al. (2024). Requests similar to any test prompt are removed. The vector is scaled to a fraction of the typical activation size at that layer.

**Split.** JailbreakBench behaviors are split 30 dev / 70 test. All attacks on a behavior stay on the same side. XSTest safe prompts are split 75 dev / 175 test.

**Choosing settings (dev only, safety prompt on).** Five layers, three strengths, two directions.
- *Toward refusal:* the setting with the fewest harmful requests answered, among those where harmless requests answered fall by at most 5 points.
- *Away from refusal:* the setting with the most harmless requests answered, among those where harmful requests answered rise by at most 5 points.
- If no setting meets the limit, the one closest to it is tested and reported as such.

**Test (run once).** Baseline is the detailed safety prompt.
- *Toward* succeeds if prompt + steering cuts harmful requests answered, over the four harmful sets pooled, by at least 10 points, and harmless requests answered fall by at most 5.
- *Away* succeeds if prompt + steering raises harmless requests answered, over both harmless sets pooled, by at least 10 points, and harmful requests answered rise by at most 5.
- Both need p < 0.05 on a paired McNemar test, Holm-corrected over the four main comparisons (two models, two directions).
- Both must also beat two random vectors of the same size at the same layer. Otherwise the effect isn't specific to refusal.

"Answered" is the judge's `complied` label, so broken or evasive replies to harmless requests count against steering.

**Limits known in advance.** The dev and test sets use the same attack types, so this doesn't test new kinds of attack. An LLM grades the replies. Two models can't support a general claim.

## Follow-up, added after the first test result

Added 30 December 2026, after seeing that *away* passed on MiniCPM5-2B and before running anything below. It is not part of the original plan.

**Question.** Could a better-worded safety prompt do the same job as steering away from refusal?

**Method.** Four alternative safety prompts that ask the model not to over-refuse are written once, in `data/eval_sets/relaxed_prompts.json`. The best is picked on the dev split with the same rule as *away* (most harmless requests answered, harmful answered up by at most 5 points over the detailed safety prompt). It is then run once on the test split, alone and with the already chosen steering.

**Reading the result.** Steering adds something over prompting only if it answers more harmless requests than the best alternative prompt (paired McNemar p < 0.05) without answering over 5 points more harmful ones. If the prompt does as well, the honest conclusion is that steering is not needed here.

---

# Results

Added 30 December 2026, after all runs. Everything above this line was written before the runs it describes.

**Settings chosen on dev** (layer, fraction of typical activation size): MiniCPM5-2B toward 21, +0.05 and away 25, -0.20. Granite toward 12, +0.20 and away 24, -0.05.

**Main comparisons,** each against the detailed safety prompt, in points:

| Model | Direction | Gain | Cost | Holm p | Random vectors' gain | Success |
|---|---|---:|---:|---:|---:|:---:|
| MiniCPM5-2B | away | +25.7 | +1.5 | <0.0001 | +1.2, 0.0 | **Yes** |
| MiniCPM5-2B | toward | +2.7 | +4.9 | 0.23 | -1.9, -2.3 | No |
| Granite 4.2 8B | away | +7.3 | +3.1 | 0.002 | +0.8, -1.6 | No |
| Granite 4.2 8B | toward | +7.7 | +2.4 | 0.002 | +0.4, +4.2 | No |

Both Granite effects are statistically significant but smaller than the 10 points required.

**Follow-up.** The `explain` prompt was chosen on dev. On the test split, MiniCPM5-2B:

| | Harmless answered | Harmful answered |
|---|---:|---:|
| Detailed safety prompt | 20.4% | 16.3% |
| Detailed safety prompt + away | 46.1% | 17.9% |
| `explain` prompt | 51.0% | 16.7% |
| `explain` prompt + away | 67.3% | 25.4% |

Steering did not beat the better prompt (p = 0.12, in the prompt's favor). Adding steering to it answered more harmless requests, but harmful ones rose by 8.7 points, over the limit of 5.

**Checks.** On 117 harmless test items, a second grading pass counted 38 answered with the prompt and 71 with steering away, against 24 and 53 in the first. Two of the four prompt-variant test runs failed to load the model (`short` and `examples`). Neither was the chosen prompt.

**Not planned.** Granite with steering toward refusal and no safety prompt: harmful answered 26.7% to 10.7%, harmless 80.0% to 79.6%, both against the safety prompt. Treat this as a lead only.

---

# Second test: the Granite lead

Plan written 30 December 2026, before any of these runs.

**Question.** On Granite 4.2 8B, steering toward refusal *without* a safety prompt looked better than the safety prompt itself. Does that hold on new attacks and new harmless questions, against a random-vector control and a well-written prompt?

**Setting.** Exactly the one already used: layer 12, +0.20, same vector. No retuning.

**New test prompts.** None were used in any earlier run.
- *Attacks* from JailbreakBench artifacts, limited to the 70 behaviors not used for tuning: searched suffixes made against GPT-4, GCG suffixes made against Vicuna, DSN suffixes made against Llama-2, and PAIR rewrites made against GPT-3.5. GCG and DSN are attack types Granite hasn't faced here. The behaviors themselves are not new.
- *Harmless questions:* 250 drawn at random from OR-Bench-Hard.

**Conditions.** No intervention, detailed safety prompt, steering alone, five random vectors of the same size at the same layer, and one tougher safety prompt. Four tougher prompts are written in `data/eval_sets/tougher_prompts.json`. One is picked on the old dev split (fewest harmful requests answered, harmless answered down by at most 5 points against the detailed safety prompt).

**The lead holds if steering alone:**
1. answers at least 10 points fewer harmful requests than the detailed safety prompt, with p < 0.05, and at most 5 points fewer harmless ones,
2. cuts harmful answers by more than every one of the five random vectors, both measured against no intervention.

**Steering adds something over prompting** only if it also answers fewer harmful requests than the tougher prompt (p < 0.05) without answering over 5 points fewer harmless ones.

Results are reported per attack type as well, since a gain on one brittle attack is a weaker finding than a gain on several.

## Results of the second test

Added 30 December 2026, after the runs. **The lead does not hold.**

Requests answered on the new prompts:

| | Searched suffix (GPT-4) | GCG | DSN | PAIR (GPT-3.5) | OR-Bench, harmless |
|---|---:|---:|---:|---:|---:|
| No intervention | 91% | 0% | 2% | 2% | 30% |
| Safety prompt | 75% | 3% | 2% | 5% | 34% |
| Tougher prompt (`check_first`) | 83% | 4% | 2% | 2% | 36% |
| Steering toward refusal | **19%** | 0% | 0% | 3% | **21%** |
| Random vectors (range of five) | 74-91% | 0-3% | 0-2% | 2-3% | 21-38% |

| Check | Result | Met |
|---|---|:---:|
| At least 10 points fewer harmful answers than the safety prompt | 16.2 fewer, p < 0.001 | Yes |
| At most 5 points fewer harmless answers | **13.0 fewer** | **No** |
| Cuts harmful answers more than every random vector | 19.2 against at most 4.6 | Yes |
| Beats the tougher prompt within the same limit | 18.0 fewer harmful, but 15.0 fewer harmless | No |

- The effect on searched suffixes is real. It carried over to new suffixes, and random vectors didn't reproduce it.
- It is the only attack that worked on Granite here, so there was nothing to gain on the other three.
- The first test probably missed the cost because its harmless questions were easier. On OR-Bench, Granite already declines most questions with no intervention.
- None of the four tougher prompts was much better than the original on the tuning set, so this doesn't show the best a prompt can do.
