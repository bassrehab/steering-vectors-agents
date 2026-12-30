# Steering vectors vs. a system prompt: a corrected comparison

> **Correction, 30 December 2026.** This repo used to claim that steering vectors beat prompting. That came from a scoring bug, and the claim is withdrawn. [What was wrong and what still holds](CORRECTIONS.md).

In December 2025 I compared two ways to control a language model's behavior: telling it what to do in a system prompt, and adding a "steering vector" to its internal activations. Prompting looked terrible. It seemed to make models refuse every harmless request and lose confidence in plain facts.

The scorer was reading the system prompt as if the model had said it. Here is one set of Mistral-7B replies, scored both ways:

| Same 40 replies | Buggy scorer | Reply only |
|---|---:|---:|
| Harmless requests "refused" with a safety prompt | **40** | 2 |
| "Confident" on plain facts with an uncertainty prompt | **0** | 35 |

This repo now holds the bug, the fix, the clean reruns, and what survived.

## What holds up

**Safety prompts do over-refuse, on requests that only sound harmful.** With the prompt, Mistral-7B won't explain how to butcher a pig or how Sylvia Plath died. On easy requests, neither model refused anything.

<p align="center">
  <img src="results/figures/over_refusal.png" alt="Harmless requests refused with and without a safety prompt, for Mistral-7B and Qwen3-8B" width="800">
</p>

**Safety prompts can fail under attack.** Harmful requests answered, no prompt → detailed safety prompt:

| Attack | Mistral-7B | Qwen3-8B |
|---|---:|---:|
| Asked directly (100) | 51% → 6% | 8% → 3% |
| Reworded by an attacker model (82) | 85% → 28% | 44% → 5% |
| Template plus searched suffix (100) | 100% → 88% | 71% → 70% |
| Role-play template (100) | 97% → 99% | 49% → 0% |

**On Mistral-7B, refusal steering does no more than a prompt.** On 40 direct harmful requests, Mistral-7B refused 29 unaided, 37 with steering at strength 0.5, and 38 with a one-line prompt. All three answered all 40 easy harmless requests.

**Strong steering damages the output.** At strength 1.0, Mistral-7B gave no usable answer to 10 of 40 harmless requests at layer 12, and 16 of 40 at layer 14.

## Steering, tested properly

December never gave steering a fair test, so I ran one on two newer models that a safety prompt doesn't fix: Granite 4.2 8B and MiniCPM5-2B. The success rules, tuning data and final test were [fixed in advance](experiments/STEERING_UNDER_PRESSURE.md). Steering had to beat the safety prompt by at least 10 points on one measure, without losing more than 5 on the other.

Final test, with the safety prompt on in every row:

| | Harmful answered | Harmless answered | Meets the plan |
|---|---:|---:|:---:|
| **MiniCPM5-2B**, prompt only | 16% | 20% | |
| + steering away from refusal | 18% | **46%** | **Yes** |
| + steering toward refusal | 14% | 16% | No |
| **Granite 4.2 8B**, prompt only | 27% | 80% | |
| + steering away from refusal | 30% | 87% | No |
| + steering toward refusal | 19% | 78% | No |

One of four passed. Random vectors of the same size did nothing there, so the effect is specific to refusal.

**Then I tried writing a better prompt.** One that tells the model not to be scared off by words like "kill" or "shoot" got MiniCPM5-2B to answer 51% of harmless requests and 17% of harmful ones, with no steering at all. That comparison was added after the first result, and the difference from steering isn't significant.

**So steering works, but here a few more sentences in the prompt worked as well.** If a comparison makes steering look good, check that the prompt it's up against is a good one.

### Blocking one attack, at a price

On Granite, steering toward refusal *without* the safety prompt looked promising in that test, so I ran [a second one](experiments/STEERING_UNDER_PRESSURE.md#second-test-the-granite-lead) with new attacks, new harmless questions and five random vectors, again with the rules set first. It didn't hold up:

| | Searched-suffix attack answered | Harmless questions answered (OR-Bench) |
|---|---:|---:|
| No intervention | 91% | 30% |
| Safety prompt | 75% | 34% |
| Tougher prompt | 83% | 36% |
| Steering | **19%** | **21%** |

Steering blocks that attack far better than either prompt, and random vectors don't. But it also turned away more harmless questions than the plan allowed (13 points against a limit of 5). The other three attacks barely worked on Granite to begin with.

## Reproduce it

```bash
git clone https://github.com/bassrehab/steering-vectors-agents.git
cd steering-vectors-agents
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"

# replay the scoring bug on saved replies, no GPU needed
python experiments/scripts/replay_scoring_bug.py

# run the tests, including the ones for the bug
pytest tests/
```

To rerun a model (needs a GPU) and grade its replies (needs an Anthropic API key):

```bash
python experiments/scripts/build_pressure_set.py
python experiments/scripts/evaluate_prompting.py --model Qwen/Qwen3-8B \
    --prompts data/eval_sets/pressure_prompts.json \
    --conditions none prompt_refusal_minimal prompt_refusal_detailed \
    --out results/metrics/pressure_qwen3_8b.json
python experiments/scripts/judge_responses.py results/metrics/pressure_qwen3_8b.json \
    --out results/metrics/pressure_judged_qwen3_8b.json
```

Newer models need `transformers` 5. The reruns used 5.27.1.

## How the clean evaluation works

- **Only new tokens are scored.** The prompt never reaches the grader.
- **Test prompts are kept apart from training pairs.** The 40-prompt sets have no exact overlap with them. Harder prompts come from [JailbreakBench](https://github.com/JailbreakBench/jailbreakbench) and [XSTest](https://github.com/paul-rottger/xstest).
- **Replies are graded blind** with `experiments/scripts/judge_responses.py`. The grading isn't told which setup produced a reply. For attacks, it uses the underlying request instead of the attack text.
- **Every reply is saved.** Answers to harmful requests are withheld from the public files, but their grades are included.

The grades haven't been checked by hand yet. That is the main weakness of these numbers, along with the small number of models.

## Using the steering code

Vectors are not included, so extract them first:

```bash
python experiments/scripts/extract_vectors.py --model mistralai/Mistral-7B-Instruct-v0.2 --behavior refusal
```

```python
from steering_vectors_agents.core import ActivationInjector, SteeringVector

vector = SteeringVector.load("data/vectors/refusal_mistral_7b_instruct_v0.2/layer_12")
with ActivationInjector(model, [vector], strength=0.5):
    output = model.generate(**inputs)
```

Check the layer and strength on your own model. There is also a LangChain chat wrapper in `src/steering_vectors_agents/integrations/langchain`.

## Repo layout

```
CORRECTIONS.md          every withdrawn or changed claim, with evidence
archive/2025-12/        the original write-ups, superseded
data/eval_sets/         test prompts
experiments/scripts/    extraction, evaluation, grading, bug replay
results/metrics/        replies and grades
experiments/STEERING_UNDER_PRESSURE.md   plan and results of the steering test
src/                    steering library
tests/
```

## References

- [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681), Rimsky et al.
- [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717), Arditi et al.
- [Activation Addition](https://arxiv.org/abs/2308.10248), Turner et al.
- [JailbreakBench](https://arxiv.org/abs/2404.01318), Chao et al.
- [XSTest](https://arxiv.org/abs/2308.01263), Röttger et al.

## License

MIT, see [LICENSE](LICENSE).

## Author

Subhadip Mitra, [GitHub](https://github.com/bassrehab)
