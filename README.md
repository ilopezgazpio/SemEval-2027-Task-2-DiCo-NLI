<p align="center">
  <img align="center" src="static/figures/logo.png" style="width: 100%; height: auto;" />
</p>

# SemEval 2027 Task 2: Directional-Consistent Fine-Grained Natural Language Inference (DiCo-NLI)

DiCo-NLI is a multilingual shared task on **directional consistency** in fine-grained natural language inference. Given an ordered pair of phrases, systems predict equivalence, forward entailment, backward entailment, or another semantic relation. Each reversible source pair is evaluated in both directions, enabling joint measurement of classification performance and compatibility with the deterministic label-reversal mapping. The benchmark covers English, Spanish, Basque, and mixed-language settings, with source-pair-level splits that prevent directional and cross-lingual leakage. Official evaluation reports three main scores: Weighted F1, SoftCons, and HardCons.

It aims to evaluate whether NLI systems make **consistent direction-sensitive decisions** over paired phrase instances. Following the spirit of [Berglund et al.'s Reversal Curse work](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5178b2f2d7c44aa390c0777dc77b3f0c-Abstract-Conference.html), the task treats reversal as a controlled stress test for semantic generalization: a system should not only identify the correct relation for an ordered phrase pair, but also produce the compatible relation when the same pair is presented in the opposite direction. The task is inspired by reversal-based evaluation, but it is not a direct test of Berglund-style parametric factual reversal.

**If you use our data, starter kit, or evaluation scripts please cite** the pilot study below. The task overview paper will be added here once it is published.

```bibtex
@inproceedings{apaolaza2026assessing,
  title     = {Assessing Logical Coherence of {LLM}s via Fine-Grained {NLI}},
  author    = {Apaolaza Larraya, Jon Felix and Altuna, Begoña and Soroa, Aitor and Lopez-Gazpio, Inigo},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference (LREC 2026)},
  pages     = {5431--5444},
  year      = {2026},
  address   = {Palma, Mallorca, Spain},
  publisher = {European Language Resources Association},
  doi       = {10.63317/4prei82n6ev9}
}
```

- **Competition website:** [CodaBench competition](https://www.codabench.org/competitions/18038/).
- **Questions or issues:** open a [GitHub issue](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/issues) or email `inigo.lopez@ehu.eus`.
- **Trial data:** [`trial_data/`](trial_data/).
- **Training/development data:** [`final_data/`](final_data/).
- **Evaluation scripts:** [`evaluation_functions/`](evaluation_functions/).
- **Starter kit:** [`starter_kit/`](starter_kit/).
- **Data release:** training/development data are available in this repository; the final Zenodo archive will be added after the official evaluation phase.
- **Task status:** accepted for SemEval 2027.

# News

- **2026-07-15:** Sample data ready.
- **2026-07-28:** Starter kit code ready and smoke-tested on the trial data format.
- **2026-09-08:** Training and development data ready.
- **2026-09-08:** Task accepted for SemEval 2027.
- **2026-09-08:** CodaBench development phase opened for experimental submissions and format testing.
- **2026-12-31:** Final evaluation moved to 25–31 January 2027 (UTC); the development phase stays open until 24 January. The rules for the final phase are in [Competition Rules and Terms](#competition-rules-and-terms).

# Task Description

Standard NLI benchmarks usually evaluate whether a model predicts the correct label for a single ordered pair. DiCo-NLI adds a paired requirement: if a model predicts a relation for `(premise, hypothesis)`, its prediction for `(hypothesis, premise)` should be compatible with the logical reversal of that relation.

The task uses short phrase pairs derived from PhrasIS, a fine-grained phrase inference and similarity benchmark built from naturally occurring image captions and news headlines. PhrasIS follows the Interpretable STS annotation lineage: sentence-level STS examples are decomposed into aligned chunks, including noun phrases, verb chains, prepositional phrases, adverbial expressions, and other phrase-level units. DiCo-NLI is therefore phrase-level and compositional in this specific sense: it evaluates inference over semantic units built from smaller lexical and syntactic material, not isolated words and not full sentence pairs.

DiCo-NLI focuses on the reversible subset of PhrasIS:

| Label | Reversed label |
|-------|----------------|
| `EQUIVALENCE` | `EQUIVALENCE` |
| `FORWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` |
| `BACKWARD_ENTAILMENT` | `FORWARD_ENTAILMENT` |

The data also include negative/noise samples from PhrasIS. Any original PhrasIS label outside the reversible set above is mapped to a single `NEGATIVE_OTHER` label. These items make the classification problem less dependent on a closed reversible-label subset and help test whether systems can separate directional entailment from weaker or unrelated semantic relations.

Example:

| Premise | Hypothesis | Label |
|---------|------------|-------|
| `Everyone is hungry` | `Someone is hungry` | `FORWARD_ENTAILMENT` |
| `Someone is hungry` | `Everyone is hungry` | `BACKWARD_ENTAILMENT` |

This design probes whether models rely on shallow similarity cues or maintain direction-aware semantic structure. A model may be correct on isolated items but inconsistent under reversal; it may also be internally consistent but wrong. DiCo-NLI reports both behaviors explicitly.

The reversible English source subset used in the pilot contains 1,946 source phrase pairs and is close to balanced:

| Gold label | Source pairs | Percentage |
|------------|-------------:|-----------:|
| `EQUIVALENCE` | 686 | 35.3 |
| `FORWARD_ENTAILMENT` | 624 | 32.1 |
| `BACKWARD_ENTAILMENT` | 636 | 32.6 |
| **Total** | **1,946** | **100.0** |

After adding the reversed counterpart for each source pair, the distribution remains balanced at the ordered-instance level: `EQUIVALENCE` maps to itself, while `FORWARD_ENTAILMENT` and `BACKWARD_ENTAILMENT` swap under the reversal operator.

## Data Construction

The repository provides sample/trial data and the public training/development
release under documented data folders:

```text
trial_data/
  README.md
  ...
final_data/
  README.md
  train/
  dev/
  final_data_train.zip
  final_data_dev.zip
```

The public `final_data/` release contains organizer-provided train and
development files for each track. The zipped files are convenience packages with
the same contents as the corresponding folders. Participants may use either the
folders directly or unpack the zip files.

When browsing the task website, use the GitHub repository view to access the
released files directly: [final_data on GitHub](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/tree/main/final_data).
Convenience downloads are also available as
[train zip](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/raw/main/final_data/final_data_train.zip)
and
[dev zip](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/raw/main/final_data/final_data_dev.zip).

Each public train/dev split contains three files per track:

```text
dico_nli_<split>_<track>_participant_labeled.csv
dico_nli_<split>_<track>_submission_template.csv
dico_nli_<split>_<track>_reference.csv
```

The `participant_labeled.csv` files contain the phrase pairs and labels for
training, development, and local experiments. The `submission_template.csv`
files show the required prediction format: `instance_id,label`. The
`reference.csv` files are the gold reference files for the official scorer; they
include `reverse_pair_id`, which is required to compute `SoftCons` and
`HardCons`. The `pair_id` and `reverse_pair_id` fields exist for scoring; they
are not system inputs (see rule 1 in
[Competition Rules and Terms](#competition-rules-and-terms)).

The official test data and test gold labels are not included in this release.
The unlabeled test files will be published in this repository when the
evaluation opens on 25 January 2027. Test gold labels will remain hidden during
the competition and released only after the evaluation phase.

The test files will differ from the train/dev files in three ways:

- **Opaque identifiers.** Test identifiers carry no information and are unrelated from one track to another.
- **No pairing column.** Test files contain `instance_id`, `text1_lang`, `text2_lang`, `text1` and `text2` only. There is no `pair_id`.
- **Some instances are not scored.** They are not marked. Systems must predict every instance in the file: a submission that leaves any instance out is rejected.

Current public train/dev instance counts are:

| Split | Track 1 English | Track 2 Spanish | Track 3 Basque | Track 4 Mixed multilingual |
|-------|----------------:|----------------:|---------------:|---------------------------:|
| Train | 3042 | 3042 | 3042 | 18252 |
| Dev | 660 | 660 | 660 | 3960 |

Current label counts are:

| Split | Track(s) | `BACKWARD_ENTAILMENT` | `EQUIVALENCE` | `FORWARD_ENTAILMENT` | `NEGATIVE_OTHER` | Total |
|-------|----------|----------------------:|--------------:|---------------------:|-----------------:|------:|
| Train | 1/2/3 | 881 | 802 | 881 | 478 | 3042 |
| Train | 4 | 5286 | 4812 | 5286 | 2868 | 18252 |
| Dev | 1/2/3 | 190 | 174 | 190 | 106 | 660 |
| Dev | 4 | 1140 | 1044 | 1140 | 636 | 3960 |

The official splits are grouped by underlying source phrase pair. For every source pair `(A, B)`, all derived instances are assigned to the same split: the original ordered item `(A, B)`, the reversed item `(B, A)`, Spanish and Basque translations, and mixed-language variants. This prevents leakage where one direction, language, or variant of a source pair appears in training while another appears in the official evaluation split.

The final evaluation labels will be hidden during the competition and released only after the evaluation phase. We will also document provenance and audit exact or near-exact overlap with examples that appear in papers or public documentation. This does not make the benchmark contamination-free, but it makes the construction protocol explicit and reduces avoidable leakage.

# Tracks

DiCo-NLI has four tracks.

| Track | Name | Description |
|-------|------|-------------|
| 1 | English | Monolingual English phrase-pair NLI. |
| 2 | Spanish | Monolingual Spanish phrase-pair NLI. |
| 3 | Basque | Monolingual Basque phrase-pair NLI. |
| 4 | Mixed multilingual | Premise and hypothesis may appear in any EN/ES/EU language combination. This track targets cross-lingual directional consistency. |

The English, Spanish, and Basque tracks are independent monolingual tracks. Cross-lingual transfer is evaluated explicitly in the Mixed multilingual track. Participants may submit to any subset of tracks. Results will be reported per track. We will also report a monolingual macro-average over English, Spanish, and Basque, and an all-track macro-average over English, Spanish, Basque, and Mixed multilingual.

The Spanish and Basque data will be produced from the English source items through translation plus bilingual expert verification. Candidate translations will be generated with multiple translation systems, including neural machine translation systems and selected translation-capable LLMs when licensing, cost, and reproducibility constraints permit. Automatic audits will flag exact source/target collapse, duplicated translated pairs, and relation-risk cases before human validation. Verification will check not only translation fidelity, but also whether the directional entailment relation is preserved after translation. Items whose relation is unstable after translation, or whose available translations collapse into trivial same-text pairs, will be corrected or removed from the official split. This filtering also helps make the final benchmark more challenging by removing pairs that become too easy after translation.

# Evaluation

Systems must predict one label for every ordered phrase pair:

```text
EQUIVALENCE
FORWARD_ENTAILMENT
BACKWARD_ENTAILMENT
NEGATIVE_OTHER
```

The official scorer reports three main evaluation scores:

| Metric | What it measures |
|--------|------------------|
| `Weighted F1` | Standard item-level label-prediction quality, computed as weighted F1 over all labels. |
| `SoftCons` | Directional self-consistency under the reversal operator, independent of gold correctness. |
| `HardCons` | Paired directional correctness under reversal: both directions must be predicted correctly. Because the reversed gold label is deterministic, this is a strict paired-accuracy measure over reversible pairs. |

`NEGATIVE_OTHER` items are included in the standard label-prediction evaluation. They are not included in `SoftCons` or `HardCons`, which are defined only over reversible pairs with `EQUIVALENCE`, `FORWARD_ENTAILMENT`, and `BACKWARD_ENTAILMENT` labels.

## Consistency Metrics

`SoftCons` evaluates whether a system is internally consistent under reversal. It ignores the gold label and only checks whether the two predictions made by the same system are compatible with each other.

For example, if a system predicts:

| Premise | Hypothesis | Prediction |
|---------|------------|------------|
| `Everyone is hungry` | `Someone is hungry` | `FORWARD_ENTAILMENT` |
| `Someone is hungry` | `Everyone is hungry` | `BACKWARD_ENTAILMENT` |

then the pair is soft-consistent. The same would be true if the system predicted `EQUIVALENCE` in both directions. In contrast, predicting `FORWARD_ENTAILMENT` in both directions is not soft-consistent, because the reversed counterpart of `FORWARD_ENTAILMENT` is `BACKWARD_ENTAILMENT`.

This metric is useful because a model can be self-consistent even when it is wrong. It separates directional stability from correctness.

For an item `x` and its reversed counterpart `x_rev`, with system prediction function `f` and deterministic label-reversal operator `Rev`:

```text
SoftCons(x) = 1 iff f(x) = Rev(f(x_rev))
```

`HardCons` is stricter. It requires both predictions to match the gold labels. In practice, because the gold label of the reversed item is produced by a deterministic reversal operator, `HardCons` measures whether the system gets both members of the reversible pair correct. It changes the unit of evaluation from isolated ordered instances to complete reversible phrase-pair units.

For example:

| Premise | Hypothesis | Gold label | Prediction |
|---------|------------|------------|------------|
| `Everyone is hungry` | `Someone is hungry` | `FORWARD_ENTAILMENT` | `FORWARD_ENTAILMENT` |
| `Someone is hungry` | `Everyone is hungry` | `BACKWARD_ENTAILMENT` | `BACKWARD_ENTAILMENT` |

This pair receives `HardCons = 1`. If either direction is wrong, or if the two predictions are directionally incompatible, it receives `HardCons = 0`.

The official result for each track will be reported as a three-score profile: `Weighted F1`, `SoftCons`, and `HardCons`. We will not treat one of these as the sole main metric; the task analysis will interpret systems by their joint accuracy, directional self-consistency, and paired-correctness behavior. The CodaBench table is ordered by the four-track average of Weighted F1 (the `ALL-4 F1` column). This ordering is a display choice and does not replace the three official scores.

In addition to per-track scores, the task overview will report two secondary aggregate profiles: a monolingual macro-average over English, Spanish, and Basque, and an all-track macro-average over English, Spanish, Basque, and Mixed multilingual. Each aggregate will average the three official scores separately with equal weight per selected track. These aggregates are summaries for analysis and do not replace the per-track official results.

The scorer also returns diagnostic information such as macro-F1, accuracy, per-label precision/recall/F1, confusion matrices, reversible-pair counts, and a bounded list of pair-level errors.

## Local Scoring

Train and development `reference.csv` files are public so participants can run
the official scorer locally before the evaluation phase. From a Python 3.10+
environment, run:

```bash
python3 -m evaluation_functions \
  --gold final_data/dev/dico_nli_dev_track1_reference.csv \
  --predictions results/my_dev_track1_predictions.csv \
  --output-dir results/dev_track1_scores
```

The prediction file must contain one row per `instance_id` and exactly two
columns: `instance_id,label`. Test reference files will not be released during
the competition.

Scores will be reported per track. We also plan to report model metadata in the task analysis, including:

| Metadata | Values |
|----------|--------|
| Access regime | open-weight, commercial/API-based, private/closed, hybrid/ensemble |
| Architecture family | encoder-only, decoder-only, encoder-decoder, other |
| External data use | none, public data, private data |

## Pilot Results

The LREC pilot paper is available at https://lrec.elra.info/lrec2026-main-423. The pilot evaluated encoder-only, decoder-only, and encoder-decoder systems on the English reversal-aware benchmark. Representative results on the positive combined track show that the task is feasible but not saturated:

| Architecture family | Representative model | Weighted F1 | SoftCons | HardCons |
|---------------------|----------------------|----------:|---------:|---------:|
| Encoder-only | DeBERTa v3-base | 0.75 | 0.84 | 0.79 |
| Decoder-only | OPT-125M | 0.61 | 0.65 | 0.58 |
| Encoder-decoder | BART-large | 0.68 | 0.80 | 0.72 |

Family-level means show the same pattern:

| Architecture family | Weighted F1 | SoftCons | HardCons |
|---------------------|----------:|---------:|---------:|
| Encoder-only | 0.713 +/- 0.031 | 0.770 +/- 0.049 | 0.721 +/- 0.048 |
| Decoder-only | 0.583 +/- 0.038 | 0.568 +/- 0.060 | 0.498 +/- 0.070 |
| Encoder-decoder | 0.655 +/- 0.024 | 0.768 +/- 0.025 | 0.693 +/- 0.019 |

# Important Dates and Task Phases

These dates follow the [SemEval-2027 timetable](https://semeval.github.io/SemEval2027/).

| Task | Date |
|------|------|
| ~~Sample data ready~~ | ~~15 July 2026~~ |
| ~~Final task acceptance notification~~ | ~~8 September 2026~~ |
| ~~Final/training data ready~~ | ~~8 September 2026~~ |
| Development phase ends | 24 January 2027 (23:59 UTC) |
| Evaluation start | 25 January 2027 (00:00 UTC) |
| Evaluation end | 31 January 2027 (23:59 UTC) |
| Paper submission due | February 2027 (tentative) |
| Notification to authors | March 2027 (tentative) |
| Camera ready due | April 2027 (tentative) |
| SemEval workshop | Summer 2027, co-located with ACL 2027 in Kyoto, Japan |

# How to Participate

1. Register on the [CodaBench competition](https://www.codabench.org/competitions/18038/). The development phase is open, so you can test the submission format before the official evaluation phase.
2. Choose one or more tracks: English, Spanish, Basque, or Mixed multilingual.
3. Download the trial and training/development data from this repository. The unlabeled test files will be added when the evaluation opens.
4. Build a system that outputs one label per ordered phrase pair.
5. Validate your submission format with the official scorer/validator in [`evaluation_functions/`](evaluation_functions/).
6. Submit predictions, together with a short `description.txt`, through CodaBench during the evaluation window (25–31 January 2027).
7. Submit a system description paper if you want your run to appear in the official SemEval results.

The public repository already includes a lightweight starter kit:

```text
starter_kit/
  README.md
  requirements.txt
  main.py
  SLURM/
  src/
```

The starter kit provides a minimal Hugging Face fine-tuning pipeline, prediction CSV writer, optional official-scorer integration, pinned dependency file, environment setup instructions, and SLURM templates. It is intended to help participants validate the task format and run small local experiments, not to prescribe a required modeling approach.

The official scorer and the starter kit's scorer integration require Python 3.10 or newer.

The trial data bundle currently includes scored random and majority baselines. The starter kit also documents smoke-test commands for representative small neural model families:

| Family | Smoke-test model | Purpose |
|--------|------------------|---------|
| Encoder-only | `distilbert-base-multilingual-cased` | Validate supervised encoder fine-tuning and scoring. |
| Decoder-only | `EleutherAI/pythia-160m` | Validate decoder-only sequence-classification compatibility. |
| Encoder-decoder | `google/mt5-small` | Validate encoder-decoder sequence-classification compatibility. |

These neural commands are smoke tests only. They reuse trial data for technical validation and should not be interpreted as official baselines or model-quality claims.

# Competition Rules and Terms

By registering for and submitting to the DiCo-NLI competition, participants agree to the following rules. The same rules appear on the Terms page of the CodaBench competition.

<details markdown="1">
  <summary>1. Systems must not depend on how the evaluation is built</summary>

DiCo-NLI measures whether a system labels a phrase pair correctly and consistently when the pair is reversed. This is only meaningful if the system does not know how it is being evaluated. A prediction for an instance must therefore depend on that instance alone: its two phrases and their languages.

Systems must not use:

- instance or pair identifiers, row order, or any other property of the files;
- the link between an instance and its reversed counterpart, whether taken from the files or recovered by matching texts;
- predictions or texts from one track to label another track;
- manual inspection or manual labelling of the test data.

Consistency must come from the model, not from a step that copies or mirrors one prediction onto another. The development files include `pair_id` and labels so that participants can compute the metrics locally; they are not system inputs.
</details>

<details markdown="1">
  <summary>2. Data and external resources</summary>

- **Allowed:** external models, data and other resources, including open-weight, API-based, fine-tuned and prompted systems, provided they are documented.
- **Not allowed:** PhrasIS and any other copy of the source data from which DiCo-NLI is derived. Teams that already hold such data must not use it for system development and must report the exposure in their paper.
- **Test labels** are hidden and must not be used in any form. They will be released after the evaluation phase.
</details>

<details markdown="1">
  <summary>3. System description</summary>

Every submission to the Final evaluation phase must include a plain-text file named `description.txt` at the root of the ZIP, next to the prediction files. A few lines are enough:

- team name and a contact email;
- type of system (fine-tuned model, prompted LLM, API model, ensemble, other);
- models, external data and other resources used;
- whether each instance is predicted independently of the others.

The organizers use it to categorize systems, and may discard any run submitted without a description. In the Development phase the description is not needed, and the ZIP must contain only prediction files.
</details>

<details markdown="1">
  <summary>4. Verification and code sharing</summary>

The organizers may ask teams with top-performing systems to share their code and models, so that the predictions can be reproduced. Runs that cannot be reproduced, or that do not follow rule 1, may be excluded from the official results.
</details>

<details markdown="1">
  <summary>5. Submissions</summary>

- **Official run.** Each team selects one CodaBench submission as its official run. It may contain one or more tracks.
- **Limits.** Final evaluation phase: one submission per day and three in total, per team. One CodaBench account per team; runs sent from several accounts of the same team are counted together and may be discarded. Failed submissions do not count.
- **Invalid submissions.** The organizers may withhold scores for incomplete, malformed, deceptive, duplicate or rule-violating submissions.
</details>

<details markdown="1">
  <summary>6. Official results</summary>

- **System paper.** To appear in the official results, a team must submit a system description paper following the SemEval-2027 rules and deadlines published on the [SemEval-2027 website](https://semeval.github.io/SemEval2027/).
- **Per-track tables.** The official results report `Weighted F1`, `SoftCons` and `HardCons` for every track a team entered. Entering only some tracks does not lower a team's standing in the tracks it entered.
- **Aggregates are secondary.** The four-track averages are computed only for submissions with all four tracks, and do not replace the per-track results.
- **The CodaBench leaderboard is a live display**, not the official result table.
</details>

<details markdown="1">
  <summary>7. Release of scores</summary>

By submitting to the Final evaluation phase, teams consent to the release of their scores on the competition platform, in the task overview paper, and in SemEval workshop materials.
</details>

<details markdown="1">
  <summary>8. Dataset disclaimer</summary>

The dataset is provided for scientific research and shared-task evaluation. The organizers and affiliated institutions provide no warranty concerning dataset completeness or error-free annotation.
</details>

# FAQs

<details markdown="1">
  <summary>Is DiCo-NLI the same as the original Reversal Curse benchmark?</summary>

No. The original Reversal Curse work tests parametric knowledge reversal: a model trained on `A is B` may fail to retrieve `B is A`. DiCo-NLI is inspired by that problem, but evaluates directional consistency in an NLI setting where both phrases are provided to the system.
</details>

<details markdown="1">
  <summary>Do I need to participate in all tracks?</summary>

No. Teams may participate in one or more tracks.
</details>

<details markdown="1">
  <summary>Can I use LLMs?</summary>

Yes. Open-weight, API-based, fine-tuned, prompted, and hybrid systems are allowed. The setup must be documented in `description.txt` and in the system description paper. As for any system, each prediction must depend only on the two phrases of that instance (rule 1).
</details>

<details markdown="1">
  <summary>Can I train on PhrasIS?</summary>

No. DiCo-NLI is derived from PhrasIS, so the original PhrasIS data contains the source phrase pairs behind the official evaluation split together with their labels. Training on it would contaminate the evaluation: a system could score well by having seen the test pairs rather than by generalizing to held-out ones.

To minimize this risk, access to the PhrasIS data in the related GitHub repositories has been temporarily removed since the acceptance of the task. Please use the training and development data released in [`final_data/`](final_data/) instead. These splits are grouped by source phrase pair, so they contain no direction, language, or variant of an evaluation pair.

Teams that already hold a copy of PhrasIS or of related public datasets must not use it for system development, and must report any exposure to such data in their system description paper.
</details>

<details markdown="1">
  <summary>Can my system look at both directions of a pair to keep its predictions consistent?</summary>

Not at prediction time. Each instance must be predicted from its two phrases alone (rule 1 in [Competition Rules and Terms](#competition-rules-and-terms)). A system must not look up the reversed counterpart of an instance, find it by matching texts, or copy or mirror one prediction onto the other. Using both directions during training is allowed, for example as data augmentation or with a consistency objective.
</details>

<details markdown="1">
  <summary>Is this a compositionality benchmark?</summary>

Only in a specific phrase-level sense. DiCo-NLI evaluates inference over composed phrase meanings inherited from the iSTS/PhrasIS chunk-alignment framework. It is not a controlled benchmark of arbitrary compositional generalization over generated syntactic templates.
</details>

<details markdown="1">
  <summary>How will the multilingual data be validated?</summary>

Spanish and Basque items will be checked by bilingual annotators. The validation will include a relation-preservation audit: translated pairs must preserve the intended reversible label relation, not only literal translation quality.
</details>

<details markdown="1">
  <summary>Will final gold labels be released?</summary>

Yes. Final gold labels are expected to be released after the official evaluation phase.
</details>

# Resources

- SemEval-2027 call for task proposals: https://semeval.github.io/SemEval2027/cft
- SemEval FAQ: https://semeval.github.io/faq.html
- Trial data: [`trial_data/`](trial_data/)
- Training/development data: [`final_data/`](final_data/)
- Evaluation scripts: [`evaluation_functions/`](evaluation_functions/)
- Starter kit: [`starter_kit/`](starter_kit/)
- Assessing Logical Coherence of LLMs via Fine-Grained NLI, LREC 2026 pilot paper: https://lrec.elra.info/lrec2026-main-423
- PhrasIS: Phrase Inference and Similarity benchmark: https://doi.org/10.1093/jigpal/jzae037
- The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A": https://proceedings.iclr.cc/paper_files/paper/2024/hash/5178b2f2d7c44aa390c0777dc77b3f0c-Abstract-Conference.html

# Organizers

| Name | Role | Affiliation | Contact |
|------|------|-------------|---------|
| Inigo Lopez-Gazpio | Lead Organizer | HiTZ Basque Center for Language Technology - Ixa NLP Group, University of the Basque Country UPV/EHU | `inigo.lopez@ehu.eus` |
| Jon F. Apaolaza | Co-Organizer | HiTZ Basque Center for Language Technology - Ixa NLP Group, University of the Basque Country UPV/EHU | `jonfelix.apaolaza@ehu.eus` |
| Aitor Soroa | Advisory Organizer | HiTZ Basque Center for Language Technology - Ixa NLP Group, University of the Basque Country UPV/EHU | `a.soroa@ehu.eus` |
| Rodrigo Agerri | Advisory Organizer | HiTZ Basque Center for Language Technology - Ixa NLP Group, University of the Basque Country UPV/EHU | `rodrigo.agerri@ehu.eus` |
