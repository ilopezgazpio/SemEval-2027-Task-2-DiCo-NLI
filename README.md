# SemEval-2027 Task 2: DiCo-NLI

## Project overview
TODO

## Environment setup
TODO

## Data
TODO

## Reproducing baselines

Run baselines for any track with:
```powershell
.\starter_kit\dicoNLI\Scripts\python.exe -m baselines.run_baselines --track 1 --seed 42
```

| Track | Method | Seed | Dev Weighted F1 | Dev Soft Cons | Dev Hard Cons | Dev Macro F1 | Dev Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `majority` | 42 | 0.1287 | 0.0000 | 0.0000 | 0.1118 | 0.2879 |
| 1 | `tfidf_concat_lr` | 42 | 0.3798 | 0.3502 | 0.1805 | 0.3748 | 0.3894 |
| 1 | `tfidf_pair_lr` | 42 | 0.5495 | 0.8339 | 0.5776 | 0.5260 | 0.5545 |
| 2 | `majority` | 42 | 0.1287 | 0.0000 | 0.0000 | 0.1118 | 0.2879 |
| 2 | `tfidf_concat_lr` | 42 | 0.2979 | 0.3321 | 0.1661 | 0.2973 | 0.3697 |
| 2 | `tfidf_pair_lr` | 42 | 0.5489 | 0.8412 | 0.6065 | 0.5159 | 0.5621 |
| 3 | `majority` | 42 | 0.1287 | 0.0000 | 0.0000 | 0.1118 | 0.2879 |
| 3 | `tfidf_concat_lr` | 42 | 0.2948 | 0.3069 | 0.1552 | 0.2940 | 0.3636 |
| 3 | `tfidf_pair_lr` | 42 | 0.5764 | 0.8412 | 0.6173 | 0.5451 | 0.5833 |
| 4 | `majority` | 42 | 0.1287 | 0.0000 | 0.0000 | 0.1118 | 0.2879 |
| 4 | `tfidf_concat_lr` | 42 | 0.3560 | 0.3026 | 0.1498 | 0.3531 | 0.3591 |
| 4 | `tfidf_pair_lr` | 42 | 0.5144 | 0.8045 | 0.5361 | 0.4867 | 0.5169 |

### Key Differences Across Tracks
- **`majority` is identical across all 4 tracks** (`weighted_f1 = 0.1287`, `accuracy = 0.2879`, `soft_cons = 0.0000`, `hard_cons = 0.0000`) because all tracks share the same label distribution.
- **`tfidf_pair_lr` strongly outperforms `tfidf_concat_lr` on every track**, especially on consistency: `soft_cons` jumps from `0.30–0.35` to `0.80–0.84` and `hard_cons` jumps from `0.15–0.18` to `0.54–0.62`, because separate `text1`/`text2` features plus `|v1 - v2|` preserve directional and symmetric structure.
- **`tfidf_concat_lr` drops on Tracks 2 and 3** (`weighted_f1` `0.2979` and `0.2948` vs. `0.3798` on Track 1), whereas **`tfidf_pair_lr` holds up on Tracks 1–3** and peaks on Track 3 (`weighted_f1 = 0.5764`, `hard_cons = 0.6173`).
- **Track 4 is the hardest for `tfidf_pair_lr`** (`weighted_f1 = 0.5144`, `soft_cons = 0.8045`, `hard_cons = 0.5361`), reflecting the larger, cross-lingual/multi-pair mix (3,960 dev instances vs. 660 in Tracks 1–3).

## Reproducing main system

Train cross-encoder models on Colab via `colab_runner.ipynb` (or locally with CUDA), then ensemble and symmetrize saved probability arrays:
```powershell
.\starter_kit\dicoNLI\Scripts\python.exe -m models.symmetrize_and_ensemble `
  --probs_files <path_to_dev_probs.npy> `
  --input_csv final_data/dev/dico_nli_dev_track1_reference.csv `
  --output_csv experiments/ensemble_track1_dev_predictions.csv `
  --gold_csv final_data/dev/dico_nli_dev_track1_reference.csv
```

## Ablations

See [analysis/neural_results.md](analysis/neural_results.md) for the full Track 1 ablation table (`tfidf_concat_lr`, `tfidf_pair_lr`, `DeBERTa-v3-base` CE, `DeBERTa-v3-base + Paired KL`, `DeBERTa-v3-large + Paired KL + Symmetrization`) and Track 4 multilingual cross-track results (`mDeBERTa-v3-base` and `XLM-RoBERTa-large`). Neural rows are currently `TODO` pending Colab execution.

## Error analysis

See [analysis/neural_results.md](analysis/neural_results.md) for concrete `dico_phrasis_*` `pair_errors` case studies comparing `tfidf_concat_lr` against `tfidf_pair_lr`.

## Individual contributions
TODO

## AI tool use declaration
TODO
