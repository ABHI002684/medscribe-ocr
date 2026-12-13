# MedScribe OCR

Handwritten prescription medicine-name recognition using open-weight OCR models, lexicon-assisted correction experiments, and reinforcement-learning-based review decisions.

## Project Overview

MedScribe OCR is a handwritten medicine-name recognition project developed as part of the BTA Data Scientist Technical Assessment.

The project explores:
- Handwritten prescription image recognition using TrOCR.
- Fine-tuning an open-weight OCR model on the provided training dataset.
- Image preprocessing experiments.
- Lexicon-based post-processing experiments.
- OCR evaluation using Exact Match Accuracy, Character Error Rate (CER), and Word Error Rate (WER).
- A reinforcement-learning-based decision environment for accepting predictions, applying lexicon correction, or requesting review.

## Model

**Base model:** `microsoft/trocr-base-handwritten`

The model was fine-tuned using the provided training partition.

**Fine-tuning configuration:**
- Training samples: 3,556
- Validation samples: 889
- Epochs: 3
- Batch size: 4
- Gradient accumulation steps: 4
- Learning rate: 3e-5
- Maximum target length: 32
- Mixed precision: FP16

The best checkpoint is stored locally at:

`models/checkpoints/best_model/`

Model weights are intentionally excluded from source control.

## Dataset

The dataset was divided into training and validation partitions using an 80:20 split with random seed 42.

| Partition | Samples |
|---|---:|
| Training | 3,556 |
| Validation | 889 |
| Test | 486 |

The test labels were reserved for final evaluation and were not used for model selection or tuning.

The lexicon contains 1,154 unique terms derived from the training partition.

**Confidentiality:** The assessment dataset and its labels must not be committed to GitHub or distributed publicly.

## Project Structure

```text
medscribe-ocr/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── experiments/
│   ├── model_comparison/
│   └── rl_experiments/
├── models/
│   └── checkpoints/
│       └── best_model/
├── outputs/
│   ├── inspection/
│   ├── predictions/
│   └── validation_images/
├── scripts/
│   ├── analyze_dataset.py
│   ├── analyze_labels.py
│   ├── inspect_samples.py
│   ├── prepare_kaggle_data.py
│   ├── prepare_training_data.py
│   └── run_rl_experiment.py
├── src/
│   └── medscribe/
│       ├── data/
│       ├── correction/
│       ├── evaluation/
│       ├── ocr/
│       ├── pipeline/
│       ├── rl/
│       │   ├── environment.py
│       │   └── policy.py
│       └── utils/
├── tests/
│   └── test_rl_environment.py
├── predict.py
├── requirements.txt
├── README.md
└── ASSESSMENT_REPORT.md
```

## Installation

Use Python 3.11 or a compatible Python version supported by the installed PyTorch and Transformers packages.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with the available CUDA