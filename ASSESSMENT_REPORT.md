# BTA Technical Assessment — Data Scientist

## Project: MedScribe OCR

## 1. Executive Summary

MedScribe OCR explores handwritten medicine-name recognition using open-weight OCR models and an offline reinforcement-learning-based decision system.

The project includes dataset analysis, an 80:20 training-validation split, TrOCR fine-tuning, image preprocessing experiments, lexicon correction experiments, prediction generation, quantitative evaluation, and an RL reward-design demonstration.

The fine-tuned TrOCR model achieved 67.6040% exact-match accuracy and 9.0835% Character Error Rate on the local validation run.

## 2. Task 1 — OCR Model Development and Evaluation

### 2.1 Dataset preparation

The provided training dataset contained 4,445 labelled images.

The dataset was divided into:
- Training partition: 3,556 samples.
- Validation partition: 889 samples.

A random seed of 42 was used for reproducibility.

A lexicon containing 1,154 unique terms was generated from the training partition.

The provided test labels were kept separate from model training and validation.

### 2.2 Model selection

The selected open-weight model was:

`microsoft/trocr-base-handwritten`

The model was fine-tuned on the training partition using a Tesla T4 GPU in Kaggle.

### 2.3 Training configuration

| Parameter | Value |
|---|---|
| Epochs | 3 |
| Batch size | 4 |
| Gradient accumulation | 4 |
| Learning rate | 3e-5 |
| Maximum target length | 32 |
| Precision | FP16 |
| Training samples | 3,556 |
| Validation samples | 889 |

### 2.4 Fine-tuning results

| Epoch | Training loss | Exact accuracy | Case-insensitive accuracy | CER | WER |
|---|---:|---:|---:|---:|---:|
| 1 | 1.2918 | 55.01% | 71.88% | 12.85% | 44.60% |
| 2 | 0.3254 | 59.62% | 75.59% | 10.89% | 39.54% |
| 3 | 0.1260 | 65.92% | 78.74% | 9.77% | 33.20% |

The validation metrics improved across the three training epochs.

### 2.5 Preprocessing experiments

The following approaches were compared:

| Approach | Exact accuracy | CER | WER |
|---|---:|---:|---:|
| Original images | 4.16% | 68.65% | 176.12% |
| Contrast enhancement | 3.49% | 70.73% | 181.67% |
| Threshold-based cropping | 3.04% | 66.36% | 172.35% |

The original image approach achieved the best exact-match accuracy. Cropping slightly improved CER and WER but did not improve exact-match accuracy.

### 2.6 Lexicon correction experiments

A similarity-based lexicon correction approach was evaluated using different similarity thresholds.

For the original-image prediction configuration, correction at threshold 0.75 achieved:
- Exact accuracy: 27.00%.
- Case-insensitive accuracy: 40.50%.
- CER: 51.58%.
- WER: 122.80%.

The experiments showed that lexicon correction could improve certain predictions but also introduce incorrect substitutions. Therefore, the final inference pipeline retains raw model predictions rather than applying automatic lexicon correction.

### 2.7 Final local validation evaluation

The final fine-tuned checkpoint was evaluated locally through the required prediction CLI.

| Metric | Local result |
|---|---:|
| Validation samples | 889 |
| Exact Match Accuracy | 67.6040% |
| Case-insensitive Accuracy | 80.2025% |
| CER | 9.0835% |
| WER | 31.6155% |
| Missing predictions | 0 |

The prediction CSV contained the required `filename` and `prediction` columns.

**Model comparison scope:** The experiments compared one OCR architecture across fine-tuning and multiple preprocessing configurations. A comparison across multiple distinct OCR model architectures remains future work and is not claimed as completed.

## 3. Task 2 — Reinforcement Learning and Reward Design

### 3.1 Objective

The objective was to create a decision environment that selects an appropriate action for each OCR prediction:
- Accept the model output.
- Apply lexicon correction.
- Request review.

### 3.2 Environment and state

The environment uses three state features:
1. Lexical similarity bucket.
2. Prediction length bucket.
3. Whether the best lexicon candidate differs from the OCR prediction.

The action space consists of `accept`, `lexicon`, and `review`.

### 3.3 Reward function

| Action outcome | Reward |
|---|---:|
| Correct acceptance | +1.0 |
| Incorrect acceptance | -1.0 |
| Correct lexicon correction | +1.0 |
| Incorrect lexicon correction | -1.25 |
| Review | +0.25 |

The review action has a cost of 0.75. The environment simulates a perfect reviewer by returning the reference label.

### 3.4 Policy

A tabular Q-learning policy was implemented with:
- Learning rate: 0.1.
- Discount factor: 0.0.
- Initial exploration rate: 1.0.
- Exploration decay: 0.90.
- Minimum exploration rate: 0.05.
- Training episodes: 20.

With a zero discount factor, the policy learns action values from immediate rewards. This is appropriately described as a contextual-bandit-style Q-learning experiment rather than a long-horizon sequential control task.

### 3.5 Strategy comparison

| Strategy | Total reward | Accuracy | Review rate |
|---|---:|---:|---:|
| Always accept | 313.00 | 67.60% | 0% |
| Always lexicon | 36.25 | 57.37% | 0% |
| Always review | 222.25 | 100% | 100% |
| Learned policy | 297.25 | 95.95% | 77.95% |

The learned policy achieved 95.95% simulated accuracy while requesting review for approximately 77.95% of samples.

Its total reward was lower than the always-accept baseline. Therefore, the experiment does not demonstrate that the learned policy outperforms every baseline on the selected reward function.

### 3.6 Reward-hacking analysis

The review action illustrates a potential reward-design problem.

If review returns the exact ground-truth label without an adequate cost, an agent can learn to select review for every sample. This can produce perfect simulated accuracy without improving OCR recognition.

The review cost was introduced to make review a trade-off rather than a universally preferred action.

The always-review strategy achieved 100% simulated accuracy but received a total reward of only 222.25, compared with 313.00 for always accepting.

This demonstrates why reward functions must account for operational costs and why reward maximization should not be evaluated using accuracy alone.

### 3.7 Generated artifacts

The experiment generated:
- `training_history.csv`
- `strategy_comparison.csv`
- `learned_policy_predictions.csv`
- `q_table.json`

### 3.8 Limitations

The review action is an oracle simulation, not a real human-review integration.

The same 889 validation samples were used for policy training and evaluation. Consequently, the learned-policy accuracy must not be interpreted as independent generalization performance.

A stronger follow-up experiment would train the policy on one subset and evaluate it on a separate held-out subset, with actual human review or a separately modelled review process.

## 4. Task 3 — Proposed Evaluation Task

### Title: Confidence-Aware Handwritten Medicine Recognition and Review Prioritization

### Objective

Design an evaluation task to measure whether an OCR system can identify uncertain handwritten medicine-name predictions and prioritize them for human verification.

### Proposed evaluation workflow

1. Provide a held-out collection of handwritten medicine-name images with independently verified labels.
2. Generate OCR predictions and confidence-related features.
3. Measure exact-match accuracy, case-insensitive accuracy, CER, and WER.
4. Group predictions into confidence or uncertainty bands.
5. Measure error rates within each band.
6. Simulate or conduct human review for selected uncertain predictions.
7. Compare overall accuracy, review workload, and error reduction under different review thresholds.

### Evaluation metrics

| Metric | Purpose |
|---|---|
| Exact Match Accuracy | Measures complete medicine-name recognition |
| Case-insensitive Accuracy | Measures recognition independent of letter case |
| CER | Measures character-level errors |
| WER | Measures word-level errors |
| Review Rate | Measures the percentage of samples sent for review |
| Error Rate Among Accepted Predictions | Measures residual risk after review prioritization |
| Review Efficiency | Measures errors detected or corrected per reviewed sample |

### Success criteria

The evaluation should determine whether uncertainty-based review can reduce the number of unverified incorrect predictions while keeping review workload manageable.

The system should not be considered clinically safe based solely on OCR metrics. All medication-related predictions require qualified human verification.

### Expected outcome

This task would provide a more realistic evaluation of an OCR-assisted workflow by measuring not only recognition quality but also the efficiency of human verification.

## 5. Testing

The RL environment tests were executed using pytest.

```text
tests/test_rl_environment.py::test_environment_actions PASSED
tests/test_rl_environment.py::test_review_has_cost PASSED

2 passed in 0.80s
```

## 6. Final Limitations and Future Work

1. Evaluate additional open-weight OCR architectures under identical conditions.
2. Use a separate policy-training and policy-evaluation split.
3. Integrate actual human review rather than an oracle simulation.
4. Improve confidence calibration and uncertainty estimation.
5. Evaluate on a larger independent dataset.
6. Perform detailed error analysis for visually similar medicine names.

## 7. Responsible Use

Handwritten medicine-name recognition is a high-stakes application. An incorrect prediction can cause harm.

This project is an experimental assessment implementation. Its predictions must be verified by a qualified human and must not be used as the sole basis for prescribing, dispensing, or administering medication.