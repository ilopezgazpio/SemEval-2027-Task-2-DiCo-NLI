# Neural Results & Ablations

> [!NOTE]
> Neural `dev_probs.npy` arrays have not yet been generated/downloaded from Colab into `experiments/`. Neural rows below are marked `TODO (pending Colab run)` until [colab_runner.ipynb](file:///c:/Users/ahmed/Desktop/study/Semster%207/nlp/final%20project/SemEval-2027-Task-2-DiCo-NLI/colab_runner.ipynb) is executed and `models/symmetrize_and_ensemble.py` is run on the saved probability arrays.

## 1. Track 1 Ablation Comparison

| System | Track | Method / Notes | Dev Weighted F1 | Dev Soft Cons | Dev Hard Cons | Dev Macro F1 | Dev Accuracy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `tfidf_concat_lr` | 1 | Char n-gram TF-IDF (`text1 [SEP] text2`) + LR | 0.3798 | 0.3502 | 0.1805 | 0.3748 | 0.3894 |
| `tfidf_pair_lr` | 1 | Separate TF-IDF + `\|v1 - v2\|` + LR | 0.5495 | 0.8339 | 0.5776 | 0.5260 | 0.5545 |
| `DeBERTa-v3-base` (CE only) | 1 | `configs/deberta_v3_base_track1.json` (`lam=0.0`) | TODO | TODO | TODO | TODO | TODO |
| `DeBERTa-v3-base + Paired KL` | 1 | `configs/deberta_v3_base_kl_track1.json` (`lam=1.0`) | TODO | TODO | TODO | TODO | TODO |
| `DeBERTa-v3-large + Paired KL + Symmetrization` | 1 | `configs/deberta_v3_large_kl_track1.json` + `symmetrize_and_ensemble.py` | TODO | TODO | TODO | TODO | TODO |

## 2. Track 4 Multilingual Cross-Track Results

| Model | Trained On | Eval Track | Dev Weighted F1 | Dev Soft Cons | Dev Hard Cons | Dev Macro F1 | Dev Accuracy |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mDeBERTa-v3-base + Paired KL` | Track 4 | 1 | TODO | TODO | TODO | TODO | TODO |
| `mDeBERTa-v3-base + Paired KL` | Track 4 | 2 | TODO | TODO | TODO | TODO | TODO |
| `mDeBERTa-v3-base + Paired KL` | Track 4 | 3 | TODO | TODO | TODO | TODO | TODO |
| `mDeBERTa-v3-base + Paired KL` | Track 4 | 4 | TODO | TODO | TODO | TODO | TODO |
| `XLM-RoBERTa-large + Paired KL` | Track 4 | 1 | TODO | TODO | TODO | TODO | TODO |
| `XLM-RoBERTa-large + Paired KL` | Track 4 | 2 | TODO | TODO | TODO | TODO | TODO |
| `XLM-RoBERTa-large + Paired KL` | Track 4 | 3 | TODO | TODO | TODO | TODO | TODO |
| `XLM-RoBERTa-large + Paired KL` | Track 4 | 4 | TODO | TODO | TODO | TODO | TODO |

## 3. Error-Recovery Case Studies (`pair_errors` on Track 1 Dev)

From `experiments/baselines/tfidf_concat_lr_track1_seed42/scores/scores.json` vs. `experiments/baselines/tfidf_pair_lr_track1_seed42/scores/scores.json`:

1. **`dico_phrasis_0000002`** (`en-en`)
   - **Pair**: `text1 = "'s war shrine visit"`, `text2 = "'s shrine visit"` (Gold: `FORWARD_ENTAILMENT` / reverse: `BACKWARD_ENTAILMENT`)
   - **`tfidf_concat_lr`**: Predicted `EQUIVALENCE` on both directions (`soft_consistent=true`, `hard_correct=false`). Because concatenation loses directional asymmetry, the model collapsed the modifier `"war"` into equivalence.
   - **`tfidf_pair_lr` (Recovered)**: Predicted `FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT` accurately.

2. **`dico_phrasis_0000008`** (`en-en`)
   - **Pair**: `text1 = "Iran nuclear experts and also world powers"`, `text2 = "World powers and Iran"` (Gold: `FORWARD_ENTAILMENT` / reverse: `BACKWARD_ENTAILMENT`)
   - **`tfidf_concat_lr`**: Predicted `BACKWARD_ENTAILMENT` on both directions (`soft_consistent=false`, `hard_correct=false`).
   - **`tfidf_pair_lr` (Recovered)**: Predicted `FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT` accurately.

3. **`dico_phrasis_0000010`** (`en-en`)
   - **Pair**: `text1 = "Nine children"`, `text2 = "Five children"` (Gold: `FORWARD_ENTAILMENT` / reverse: `BACKWARD_ENTAILMENT`)
   - **`tfidf_concat_lr`**: Predicted `BACKWARD_ENTAILMENT` on both directions (`soft_consistent=false`, `hard_correct=false`).
   - **`tfidf_pair_lr` (Recovered)**: Predicted `FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT` accurately.

4. **`dico_phrasis_0000030`** (`en-en`)
   - **Pair**: `text1 = "Wikileaks soldier Bradley Manning"`, `text2 = "Bradley Manning"` (Gold: `FORWARD_ENTAILMENT` / reverse: `BACKWARD_ENTAILMENT`)
   - **`tfidf_concat_lr`**: Predicted `BACKWARD_ENTAILMENT` on both directions (`soft_consistent=false`, `hard_correct=false`).
   - **`tfidf_pair_lr` (Recovered)**: Predicted `FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT` accurately.

