# Baseline Results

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

## Key Findings

- **Why `tfidf_pair_lr` achieves 0.80–0.84 Soft Cons vs. 0.30–0.35 for `tfidf_concat_lr`**: `tfidf_concat_lr` merges `text1` and `text2` into a single bag of character n-grams, destroying positional asymmetry so swapping `(text1, text2)` produces nearly identical features and thus the same directional prediction (breaking `FORWARD_ENTAILMENT` ↔ `BACKWARD_ENTAILMENT` reciprocity). In contrast, `tfidf_pair_lr` places `v1` and `v2` in separate feature blocks alongside `|v1 - v2|`, allowing the linear classifier to learn opposing weights on `v1` vs. `v2` for directional classes while using `|v1 - v2|` for symmetric `EQUIVALENCE`.
- **The 22–27 point gap between Soft Cons and Hard Cons**: Soft Cons only checks whether the two predictions in a reversible pair are mutually consistent (e.g., predicting `EQUIVALENCE` for both directions, or `FORWARD` and `BACKWARD`), even if both are wrong; Hard Cons requires both predictions to be simultaneously consistent *and* correct. Because `tfidf_pair_lr` achieves ~0.52–0.58 accuracy, many consistent pairs (especially symmetric `EQUIVALENCE` predictions on non-equivalent pairs) fail Hard Cons.
- **Why Track 4 drops to 0.5361 Hard Cons**: Track 4 combines all language pairs (3,960 dev instances, including cross-lingual pairs), where shared surface character n-grams between `text1` and `text2` are much weaker across scripts/languages. This reduces `|v1 - v2|`'s ability to signal equivalence and lowers overall accuracy (0.5169 vs. 0.5545–0.5833 on Tracks 1–3), compounding into fewer pairs where both directions are simultaneously correct.
