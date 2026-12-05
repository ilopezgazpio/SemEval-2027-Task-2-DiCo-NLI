# DiCo-NLI Data Inspection Report

## 1. Dataset Overview (`final_data/train`, `final_data/dev`, `trial_data`)

### `final_data/train`
| File | Rows | Header | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | EQUIVALENCE | NEGATIVE_OTHER |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `dico_nli_train_track1_participant_labeled.csv` | 3042 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 881 | 881 | 802 | 478 |
| `dico_nli_train_track1_reference.csv` | 3042 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 881 | 881 | 802 | 478 |
| `dico_nli_train_track1_submission_template.csv` | 3042 | `instance_id, label` | - | - | - | - |
| `dico_nli_train_track2_participant_labeled.csv` | 3042 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 881 | 881 | 802 | 478 |
| `dico_nli_train_track2_reference.csv` | 3042 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 881 | 881 | 802 | 478 |
| `dico_nli_train_track2_submission_template.csv` | 3042 | `instance_id, label` | - | - | - | - |
| `dico_nli_train_track3_participant_labeled.csv` | 3042 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 881 | 881 | 802 | 478 |
| `dico_nli_train_track3_reference.csv` | 3042 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 881 | 881 | 802 | 478 |
| `dico_nli_train_track3_submission_template.csv` | 3042 | `instance_id, label` | - | - | - | - |
| `dico_nli_train_track4_participant_labeled.csv` | 18252 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 5286 | 5286 | 4812 | 2868 |
| `dico_nli_train_track4_reference.csv` | 18252 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 5286 | 5286 | 4812 | 2868 |
| `dico_nli_train_track4_submission_template.csv` | 18252 | `instance_id, label` | - | - | - | - |

### `final_data/dev`
| File | Rows | Header | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | EQUIVALENCE | NEGATIVE_OTHER |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `dico_nli_dev_track1_participant_labeled.csv` | 660 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 190 | 190 | 174 | 106 |
| `dico_nli_dev_track1_reference.csv` | 660 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 190 | 190 | 174 | 106 |
| `dico_nli_dev_track1_submission_template.csv` | 660 | `instance_id, label` | - | - | - | - |
| `dico_nli_dev_track2_participant_labeled.csv` | 660 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 190 | 190 | 174 | 106 |
| `dico_nli_dev_track2_reference.csv` | 660 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 190 | 190 | 174 | 106 |
| `dico_nli_dev_track2_submission_template.csv` | 660 | `instance_id, label` | - | - | - | - |
| `dico_nli_dev_track3_participant_labeled.csv` | 660 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 190 | 190 | 174 | 106 |
| `dico_nli_dev_track3_reference.csv` | 660 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 190 | 190 | 174 | 106 |
| `dico_nli_dev_track3_submission_template.csv` | 660 | `instance_id, label` | - | - | - | - |
| `dico_nli_dev_track4_participant_labeled.csv` | 3960 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 1140 | 1140 | 1044 | 636 |
| `dico_nli_dev_track4_reference.csv` | 3960 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 1140 | 1140 | 1044 | 636 |
| `dico_nli_dev_track4_submission_template.csv` | 3960 | `instance_id, label` | - | - | - | - |

### `trial_data`
| File | Rows | Header | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | EQUIVALENCE | NEGATIVE_OTHER |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `dico_nli_trial_track1_hidden_gold.csv` | 797 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 250 | 250 | 172 | 125 |
| `dico_nli_trial_track1_participant_labeled.csv` | 797 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 250 | 250 | 172 | 125 |
| `dico_nli_trial_track1_participant_unlabeled.csv` | 797 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2` | - | - | - | - |
| `dico_nli_trial_track1_submission_template.csv` | 797 | `instance_id, label` | - | - | - | - |
| `dico_nli_trial_track2_hidden_gold.csv` | 797 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 250 | 250 | 172 | 125 |
| `dico_nli_trial_track2_participant_labeled.csv` | 797 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 250 | 250 | 172 | 125 |
| `dico_nli_trial_track2_participant_unlabeled.csv` | 797 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2` | - | - | - | - |
| `dico_nli_trial_track2_submission_template.csv` | 797 | `instance_id, label` | - | - | - | - |
| `dico_nli_trial_track3_hidden_gold.csv` | 797 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 250 | 250 | 172 | 125 |
| `dico_nli_trial_track3_participant_labeled.csv` | 797 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 250 | 250 | 172 | 125 |
| `dico_nli_trial_track3_participant_unlabeled.csv` | 797 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2` | - | - | - | - |
| `dico_nli_trial_track3_submission_template.csv` | 797 | `instance_id, label` | - | - | - | - |
| `dico_nli_trial_track4_hidden_gold.csv` | 4782 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, reverse_pair_id, label` | 1500 | 1500 | 1032 | 750 |
| `dico_nli_trial_track4_participant_labeled.csv` | 4782 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label` | 1500 | 1500 | 1032 | 750 |
| `dico_nli_trial_track4_participant_unlabeled.csv` | 4782 | `instance_id, pair_id, text1_lang, text2_lang, text1, text2` | - | - | - | - |
| `dico_nli_trial_track4_submission_template.csv` | 4782 | `instance_id, label` | - | - | - | - |

## 2. Reference File Integrity Checks

| Reference File | Required Columns Present | Reciprocity Violations | Label Reversal Violations | `NEGATIVE_OTHER` Non-empty `reverse_pair_id` | Empty `text1` or `text2` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `final_data/dev/dico_nli_dev_track1_reference.csv` | Yes | 0 | 0 | 0 | 0 |
| `final_data/dev/dico_nli_dev_track2_reference.csv` | Yes | 0 | 0 | 0 | 0 |
| `final_data/dev/dico_nli_dev_track3_reference.csv` | Yes | 0 | 0 | 0 | 0 |
| `final_data/dev/dico_nli_dev_track4_reference.csv` | Yes | 0 | 0 | 0 | 0 |
| `final_data/train/dico_nli_train_track1_reference.csv` | Yes | 0 | 0 | 0 | 0 |
| `final_data/train/dico_nli_train_track2_reference.csv` | Yes | 0 | 0 | 0 | 0 |
| `final_data/train/dico_nli_train_track3_reference.csv` | Yes | 0 | 0 | 0 | 0 |
| `final_data/train/dico_nli_train_track4_reference.csv` | Yes | 0 | 0 | 0 | 0 |

## 3. `reverse_pair_id` Presence in `*_participant_labeled.csv`

| File | Contains `reverse_pair_id` |
| :--- | :--- |
| `final_data/train/dico_nli_train_track1_participant_labeled.csv` | No |
| `final_data/train/dico_nli_train_track2_participant_labeled.csv` | No |
| `final_data/train/dico_nli_train_track3_participant_labeled.csv` | No |
| `final_data/train/dico_nli_train_track4_participant_labeled.csv` | No |
| `final_data/dev/dico_nli_dev_track1_participant_labeled.csv` | No |
| `final_data/dev/dico_nli_dev_track2_participant_labeled.csv` | No |
| `final_data/dev/dico_nli_dev_track3_participant_labeled.csv` | No |
| `final_data/dev/dico_nli_dev_track4_participant_labeled.csv` | No |
| `trial_data/dico_nli_trial_track1_participant_labeled.csv` | No |
| `trial_data/dico_nli_trial_track2_participant_labeled.csv` | No |
| `trial_data/dico_nli_trial_track3_participant_labeled.csv` | No |
| `trial_data/dico_nli_trial_track4_participant_labeled.csv` | No |

