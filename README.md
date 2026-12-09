# SemEval-2027 Task 2: DiCo-NLI — Track 1

## Project overview

This repository is a small Track 1 (English) reproduction project with three
entry points:

- `baselines/run_baseline.py`: CPU-only majority and TF-IDF pair baselines.
- `models/train_deberta.py`: DeBERTa fine-tuning with three methods:
  - **A**: one direction per reverse pair, no consistency term.
  - **B**: both directions per reverse pair, no consistency term.
  - **C**: both directions per reverse pair, with the paired consistency term.
- `notebooks/DiCoNLI_DeBERTa_Colab.ipynb`: Colab notebook for DeBERTa
  prototyping, per-epoch history, plots, and official scorer diagnostics.

The official scorer in `evaluation_functions/`, the data in `final_data/` and
`trial_data/`, and the starter kit in `starter_kit/` are read-only inputs.

## Environment setup (local, PowerShell)

Create and activate a virtual environment, then install the pinned packages:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install PyTorch separately with the build that matches your machine. For a
CUDA 12.1 machine:

```powershell
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only DeBERTa smoke tests, use the default PyPI CPU wheel instead:

```powershell
python -m pip install torch==2.4.1
```

`mDeBERTa-v3` also needs `sentencepiece`:

```powershell
python -m pip install sentencepiece==0.2.0
```

## Reproducing the baseline (local)

Run from the repository root:

```powershell
python -m baselines.run_baseline --seed 42
```

This writes:

- `experiments/baselines/majority_seed42/dev_predictions.csv` + `scores/`
- `experiments/baselines/tfidf_pair_lr_seed42/dev_predictions.csv` + `scores/`

Expected Track 1 dev results (seed 42):

| System | Weighted F1 | SoftCons | HardCons | Macro F1 | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `majority` | 0.1287 | 0.0000 | 0.0000 | 0.1118 | 0.2879 |
| `tfidf_pair_lr` | 0.5495 | 0.8339 | 0.5776 | 0.5260 | 0.5545 |

## Google Colab notebook (recommended for prototyping)

Open `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` in Google Colab. It mounts Drive,
installs the Colab-only dependencies from `requirements-colab.txt`, trains
method A, B, or C on Track 1, and writes per-epoch history, training curves,
a confusion matrix, per-label metrics, consistency diagnostics, and official
scores.

1. Set the runtime to a T4 GPU.
2. Put the repository at `MyDrive/SemEval-2027-Task-2-DiCo-NLI` or upload it to
   `/content/SemEval-2027-Task-2-DiCo-NLI`.
3. Run the cells top to bottom.
4. Edit only the Configuration cell to change method, lambda, seed, learning
   rate, batch size, epochs, or sequence length.

The notebook does not execute automatically. It intentionally keeps fp32 and
uses dev only for model selection. For a quick smoke test, switch the data paths
in the Configuration cell to `trial_data/dico_nli_trial_track1_hidden_gold.csv`.

Run outputs go to `experiments/deberta_<method>_track1_seed<seed>[_lam<lam>]/`:

| File | Content |
| :--- | :--- |
| `history.csv` | Per-epoch train loss, dev loss, and dev metrics |
| `dev_predictions.csv` | Official `instance_id,label` dev predictions |
| `scores/scores.json` | Full official scorer report |
| `scores/scores.txt` | Compact official score output |
| `best_model.pt` | Best dev-HardCons checkpoint |
| `notebook_config.json` | Exact configuration used for the run |
| `run_summary.md` | Human-readable result summary |
| `training_curves.png` | Loss and metric plots |
| `confusion_matrix.png` | Dev confusion matrix |

## Manual Colab CLI (alternative)

The notebook above is the recommended path. These commands are the headless
alternative. Use a Colab runtime with a T4 GPU and paste these cells one by one.

### Cell 1: mount Drive and check the data

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/SemEval-2027-Task-2-DiCo-NLI
import os
assert os.path.isdir('evaluation_functions'), 'evaluation_functions/ not found'
assert os.path.isdir('final_data'), 'final_data/ not found'
```

### Cell 2: check the GPU

```python
import torch
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))
```

### Cell 3: install dependencies (do not reinstall torch)

```python
!pip install -q -r requirements-colab.txt
```

### Cell 4: run methods A, B, and C for seed 42

```python
!python -m models.train_deberta --method A --seed 42 --train final_data/train/dico_nli_train_track1_reference.csv --dev final_data/dev/dico_nli_dev_track1_reference.csv --out_dir experiments/deberta_A_track1_seed42
!python -m models.train_deberta --method B --seed 42 --train final_data/train/dico_nli_train_track1_reference.csv --dev final_data/dev/dico_nli_dev_track1_reference.csv --out_dir experiments/deberta_B_track1_seed42
!python -m models.train_deberta --method C --lam 1.0 --seed 42 --train final_data/train/dico_nli_train_track1_reference.csv --dev final_data/dev/dico_nli_dev_track1_reference.csv --out_dir experiments/deberta_C_lam1.0_track1_seed42
```

### Cell 5: loop over seeds 43 and 44 for A, B, and C

```python
import subprocess, sys

TRAIN = 'final_data/train/dico_nli_train_track1_reference.csv'
DEV = 'final_data/dev/dico_nli_dev_track1_reference.csv'

for seed in (43, 44):
    for method in ('A', 'B', 'C'):
        if method == 'C':
            out_dir = f'experiments/deberta_C_lam1.0_track1_seed{seed}'
        else:
            out_dir = f'experiments/deberta_{method}_track1_seed{seed}'
        command = [
            sys.executable, '-m', 'models.train_deberta',
            '--method', method,
            '--seed', str(seed),
            '--train', TRAIN,
            '--dev', DEV,
            '--out_dir', out_dir,
        ]
        if method == 'C':
            command += ['--lam', '1.0']
        print('Running:', ' '.join(command))
        subprocess.run(command, check=True)
```

### Cell 6: print the experiment log

```python
import pandas as pd
pd.set_option('display.max_columns', None)
display(pd.read_csv('experiments/experiment_log.csv'))
```

## Expected outputs and file locations

| Entry point | Output |
| :--- | :--- |
| `baselines/run_baseline.py` | `experiments/baselines/<system>_seed<seed>/dev_predictions.csv`, `scores/` |
| `models/train_deberta.py` | `--out_dir/config.json`, `dev_predictions.csv`, `scores/` |
| `notebooks/DiCoNLI_DeBERTa_Colab.ipynb` | `experiments/deberta_<method>_track1_seed<seed>[_lam<lam>]/` with `history.csv`, `dev_predictions.csv`, `scores/`, plots, `best_model.pt` |
| `--save_model` | `--out_dir/model.pt` (best dev HardCons epoch) |
| Both scripts and the notebook | one row appended to `experiments/experiment_log.csv` |

`dev_predictions.csv` always has exactly `instance_id,label`, with no duplicate
ids.

## Individual contributions

| Name | Contribution |
| :--- | :--- |
| TODO | TODO |

## AI tool use declaration

The code, tests, and documentation in this repository were rewritten with the
help of an AI coding assistant (opencode). The team is responsible for
reviewing the code and verifying all reported results.
