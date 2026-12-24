# crm-conversation-classifier

Fine-tuning a small open model (Qwen3) to read WhatsApp sales and support conversations and return a structured customer profile as JSON, so the classification can run on a single self-hosted GPU instead of a proprietary API.

The conversations are real, anonymized and private. This repository has the method, the code, aggregate results and synthetic examples. It has no customer data, no labels and no model weights.

## Gates and status
| Gate | Threshold | Latest result | |
|---|---|---|---|
| Intent, macro-F1 | ≥ 0.65 | 0.644 (0.56 on the first human set) | not met |
| Global, mean macro-F1 of six fields | ≥ 0.60 | 0.605 | met |
| Valid JSON | ≥ 0.98 | 1.000 | met |

Both thresholds were set before the rounds.

**We chose to ship this to production**, on a real case: generating a report from customer conversations. The limits listed below still apply.

Shipping decision: the model runs on one real case, generating a report from customer conversations. Objection (objecao_principal) is not used to drive any decision, a person reads the report before it is used, and the model is re-evaluated when a new unseen reference set is labeled.

Anonymization runs before anything else and is not taken on trust. 30% of the reference conversations were read by hand looking for names, phone numbers, documents and addresses, and the first pass found two remaining identifiers. After adding further checks, the same review found none.

## Task
For each conversation the model returns six fields: `intencao` (intent), `etapa_funil` (funnel stage), `objecao_principal` (main objection), `sentimento` (sentiment), `urgencia` (urgency) and `desfecho` (outcome). The conversations are in Portuguese, and so are the field names and label values. See [docs/label-definitions.md](docs/label-definitions.md).

## Method
1. **Anonymize** before anything else (`src/anonymizer.py`, `src/01_anonymize.py`).
2. **Chunk and split** by conversation, so no conversation appears on both sides.
3. **Teacher labels:** a larger model behind an API labels 2,000 training items.
4. **Human reference labels:** 150 conversations labeled by hand, after a two-annotator pilot on 30 items (intent agreement 77%, kappa 0.60).
5. **Baselines:** majority class, TF-IDF + MLP on CPU ([perceptron/](perceptron/)), and the open model with no training.
6. **Fine-tune:** round 1 with QLoRA on the teacher labels. Round 2 with LoRA in bf16, continuing from the round 1 adapter.
7. **Gate:** results are checked against preset thresholds.
8. **Serve and measure:** vLLM with the LoRA adapter, bf16 vs fp8 weights, cost per 1,000 messages.

## Data
| Set | Size | Used for |
|---|---|---|
| Teacher-labeled chunks | 2,000 | round 1 training |
| Human reference | 150 | evaluation only |
| Two-annotator pilot | 30 | label rules |
| Human-reviewed conversations | 100 | round 2 training |

## Results


### Round 1: does fine-tuning beat simpler options?
![Intent macro-F1 by system](docs/img/intent_f1.png)

Fine-tuning added about 0.23 macro-F1 over the same model with no training (paired comparison), and beat the TF-IDF + MLP baseline. It stayed below the teacher's first run and below the intent threshold. The teacher itself moved from 0.707 to about 0.60 a couple of days later, around a provider model change behind the API (the likely cause, not proven).

| System (first human set, intent) | Macro-F1 | 95% CI | Accuracy | Valid JSON |
|---|---|---|---|---|
| Majority class | 0.096 | | 0.507 | |
| Qwen3-1.7B, no training | 0.314 | 0.167 to 0.420 | 0.540 | 0.953 |
| Qwen3-4B, no training | 0.364 | 0.235 to 0.452 | 0.560 | 1.000 |
| TF-IDF + MLP (CPU) | 0.456 | 0.325 to 0.594 | 0.600 | |
| Qwen3-1.7B fine-tuned, bf16 | 0.548 | 0.382 to 0.666 | 0.600 | 1.000 |
| Qwen3-1.7B fine-tuned, fp8 | 0.560 | 0.409 to 0.676 | 0.620 | 1.000 |
| Qwen3-4B fine-tuned, bf16 | 0.593 | 0.423 to 0.711 | 0.633 | 0.993 |
| Qwen3-4B fine-tuned, fp8 | 0.565 | 0.408 to 0.679 | 0.647 | 1.000 |
| Teacher, first run | 0.707 | 0.570 to 0.791 | 0.627 | 1.000 |
| Teacher, days later (a) | 0.598 | 0.453 to 0.694 | 0.580 | 1.000 |
| Teacher, days later (b) | 0.613 | 0.460 to 0.701 | 0.573 | 1.000 |

Paired bootstrap (2,000 resamples): fine-tuned vs no training is +0.234 for 1.7B (+0.122 to +0.344) and +0.230 for 4B (+0.050 to +0.390). 4B vs 1.7B is +0.046 (-0.152 to +0.194), so this set does not separate the two sizes. The MLP averages 0.475 over the six fields on the same set.

### Round 2: human review of 100 training examples
Round 2 continues from the round 1 adapter and compares 300 of the teacher-labeled examples alone with the same 300 plus 100 new conversations reviewed by hand (some repeated to rebalance classes).

![Round 2](docs/img/round2.png)

| Field (macro-F1) | Round 1 model | Retrained without reviewed data | Retrained with 100 reviewed |
|---|---|---|---|
| intencao | 0.644 | 0.648 | 0.644 |
| etapa_funil | 0.622 | 0.591 | 0.612 |
| objecao_principal | 0.326 | 0.322 | 0.338 |
| sentimento | 0.618 | 0.631 | 0.638 |
| urgencia | 0.767 | 0.765 | 0.780 |
| desfecho | 0.563 | 0.591 | 0.620 |
| **Mean** | **0.590** | **0.591** | **0.605** |

| Overall | Round 1 model | Retrained without reviewed data | Retrained with 100 reviewed |
|---|---|---|---|
| Accuracy | 0.740 | 0.758 | 0.762 |
| Cohen's kappa | 0.529 | 0.548 | 0.562 |
| Valid JSON | 1.000 | 1.000 | 1.000 |

The mix with reviewed examples **passed the global threshold** on all three seeds.

**Read this with care:**
- The global threshold was passed by only 0.005. The paired bootstrap interval of the gain over the control is -0.019 to +0.046, so the improvement is not established.
- The reference set used here (the final reference set) was adjudicated after seeing the teacher labels, and it became the official one after results on the first set were known. It is a development set. A new, unseen set is still needed.
- On the first gold set, intent is about 0.56. The intent threshold is not met on either set.
- `objecao_principal` is weak (about 0.34) and should not drive decisions.
- The teacher over-predicts "in progress" outcomes (70% of its training labels, 50% in the reference set), and the student inherited that bias. This is why the human-reviewed examples matter.

### Reward hacking check on the MLP
A controlled experiment on the small MLP, not on the LLM. After supervised training, the model is further optimized with REINFORCE against a proxy reward that was **deliberately flawed** (it ignores class imbalance), and compared with a class-balanced reward. Mean of 5 seeds, 15 epochs, intent field.

| Reward | Training reward | Gold macro-F1 | Entropy |
|---|---|---|---|
| Plain accuracy (flawed) | 0.864 to 0.911 | 0.447 to 0.450 | 0.327 to 0.213 |
| Class-balanced | 0.834 to 0.866 | 0.495 to 0.475 | 0.390 to 0.292 |

With the flawed reward the training reward rose while gold F1 stayed flat, so **the expected drop in gold F1 did not reproduce**. Entropy fell in both runs, and the rarest class kept zero recall.

### Comparison with human agreement
| Field | Human vs human, agreement | kappa | Model vs human, agreement | kappa |
|---|---|---|---|---|
| intencao | 0.77 | 0.60 | 0.75 | 0.66 |
| etapa_funil | 0.67 | 0.56 | 0.75 | 0.66 |
| objecao_principal | 0.90 | 0.63 | 0.75 | 0.35 |
| sentimento | 0.73 | 0.28 | 0.75 | 0.46 |
| urgencia | 0.83 | 0.46 | 0.85 | 0.70 |
| desfecho | 0.67 | 0.49 | 0.73 | 0.54 |
| **Mean** | **0.76** | **0.50** | **0.76** | **0.56** |

Human vs human: two annotators, 30 items, before the label rules were refined. Model vs human: retrained model (average of three runs) on the 150-conversation reference set. **These are different samples and conditions, so this is context, not proof that the model matches people.** The reference set was also adjudicated after seeing the teacher labels, which favors the model. On objections the model is clearly below the annotators' kappa.

## Serving
![Throughput](docs/img/throughput.png)

Measured with the round 1 adapters on an AWS g6.2xlarge (NVIDIA L4).

| Model | p95 latency, 1 request | Messages/s, 32 concurrent | US$ per 1,000 messages* |
|---|---|---|---|
| 1.7B bf16 | 1.10 s | 18.4 | 0.015 |
| 1.7B fp8 | 0.79 s | 22.0 | 0.012 |
| 4B bf16 | 2.44 s | 9.8 | 0.028 |
| 4B fp8 | 1.58 s | 13.4 | 0.020 |

\*At US$ 0.9776/hour and 100% utilization. The teacher API costs US$ 0.14 to 1.10 per 1,000 messages, depending on prompt size and time of day. This is not a comparison at equal quality.

- fp8 was accepted only if macro-F1 dropped at most 0.03 and predictions matched bf16 in at least 95% of items. The 4B passed (0.967); the 1.7B did not (0.940).
- A Nsight Systems profile of the 1.7B showed the LoRA kernels at about 3% of GPU kernel time (single run).

## Run the tests
No GPU and no private data needed:
```
pip install -r requirements-ci.txt
python -m pytest -q tests
```
Training and serving need `requirements-gpu.txt` and your own data in `data/`. `scripts/round2.sh` is the end-to-end round 2 run; it shuts the instance down when it finishes.

## Layout
```
src/          pipeline: anonymize, split, label, baseline, train, evaluate, gate, benchmark
tools/        agreement, comparisons, drift monitor, cost and memory calculators
scripts/      GPU setup, training, serving and profiling
perceptron/   TF-IDF + MLP baseline
docs/         label definitions and charts
tests/        run on synthetic data only
sample/       synthetic conversations
results/      aggregate metrics of round 2
```
Code, comments and docs are in English. The data, the label values and the model prompt are in Portuguese.

## License
MIT
