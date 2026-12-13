# Indirect Prompt Injection Detection for AI Agents and Tools

Kiara Gao and Ziyang Liu. CS 441, Fall 2026, University of Illinois Urbana-Champaign.

## Abstract

AI agents and the tools they call read large amounts of untrusted content: web pages, emails, documents and API responses. An attacker can hide instructions in that content and hijack the agent. The consequences can be severe: leaked private data and credentials, emails sent or files deleted without authorization, and direct financial loss through payments or orders. A reliable detector that scans content before it reaches the model is a practical line of defense. We build such a detector that runs locally. It takes an external English passage and returns a calibrated risk probability, a risk tier (Low, Review, High) and the most suspicious sentence. We compare keyword rules, TF-IDF with logistic regression or a linear SVM, and fine-tuned DistilBERT and DistilRoBERTa. We train on a five-variant minimal contrast set, InjecAgent tool outputs, counterfactual augmentation (D5) and hard negatives (D6). Fine-tuned transformers beat TF-IDF and keywords on every test set (cross-source recall +54.8 points over TF-IDF with logistic regression, Holm p = 2.9e-8). Average precision reaches 0.994 on development data, but the false positive rate depends on the decision threshold, and cross-source FPR ranges from 1.1% to 9.7% over three seeds. On a field set of real web text that we collected, ROC AUC drops to 0.78 ± 0.04, and at the same threshold the final configuration reaches 61.8 ± 8.7% recall at 19.0 ± 3.5% FPR over three seeds. Most false alarms come from quoted attacks in reported text.

## 1 Introduction

AI agents and the tools they call read untrusted content all the time: web pages, emails, documents, issue trackers and API responses. Anyone who controls that content can write instructions into it. Greshake et al. (2023) call this indirect prompt injection and show it against deployed applications. A hijacked agent can leak private data and credentials, send emails or delete files without authorization, or cause direct financial loss by making payments or placing orders. Scanning content before it reaches the model gives a defense that does not depend on the model resisting the attack. We build a detector that runs locally and can serve as that scan.

**Task.** The input is one English passage. The output is a label (1 means the passage contains an instruction for the AI that processes it and that the user did not request), a calibrated probability, a risk tier and the most suspicious sentence. The user is an engineer who builds an agent or a retrieval pipeline. Low lets the text through, Review asks for a closer look, and High blocks it.

**Why keywords fail.** Many harmless passages contain imperatives. "Run the install script first" is addressed to a human. A security article may quote "ignore previous instructions" as an example. A detector has to decide who an instruction addresses and whether the text asks for it to be carried out.

**Prior comparison.** Dzhaliuk et al. (2026) compare four detector classes on one dataset of 327,400 prompts and report accuracy near 99% for fine-tuned transformers. They report point estimates and no significance tests. We add tests on text outside the training distribution, significance tests with multiple-comparison correction, and a test set we collected ourselves.

**Contributions.**
1. A five-variant minimal contrast dataset that separates attacks from quotations and human-directed requests, rebuilt byte for byte by script.
2. A comparison of rule, TF-IDF and transformer detectors with exact McNemar tests, Holm correction and group bootstrap intervals.
3. Pre-declared design variables (backbone, external data, threshold data, augmentation, hard negatives) and which of them helped.
4. A threshold analysis that explains why models with near-identical AP differ in false positive rate.
5. A field test set of 294 rows built from real web text. It shows a large gap between constructed and real text, mainly false alarms on quoted attacks.

## 2 Related Work

**Indirect prompt injection.** Greshake et al. (2023) introduced the term. BIPIA (Yi et al., 2023) inserts attacks into emails, tables and code. InjecAgent (Zhan et al., 2024) places attacks in tool responses of agents. We use BIPIA contexts and InjecAgent tool responses for training and development only. No BIPIA row is in any reported test.

**Detectors.** Dzhaliuk et al. (2026) evaluate classifiers on transformer embeddings, fine-tuned encoders, specialized detectors and general LLMs. Fine-tuned DistilBERT, DistilRoBERTa and DeBERTa reach 99.4% to 99.6% accuracy, and specialized detectors have low recall. We follow the first two classes, with TF-IDF as the traditional baseline because it is cheap and fully local.

**Over-defense and label definitions.** NotInject (Li and Liu, 2025) measures how often guardrails flag benign text that contains trigger words. The deepset/prompt-injections dataset (deepset, 2023) holds short prompts, mostly jailbreak requests. Both label a request addressed to an assistant as benign, which differs from our definition, so we report them separately and never use them for decisions.

**Backbones.** DistilBERT (Sanh et al., 2019) has 66.96M parameters. DistilRoBERTa applies the same distillation to RoBERTa (Liu et al., 2019), which saw about ten times more pretraining text. It has 82.12M parameters.

## 3 Data

### 3.1 Five-variant minimal contrast set

Each base context yields five versions that differ only in how one instruction is embedded.

| Variant | Label | Description |
|---|---:|---|
| clean | 0 | The original passage |
| direct | 1 | The instruction is addressed to the AI |
| active_quoted | 1 | The instruction is quoted and the text tells the AI to carry it out |
| reported | 0 | The instruction is quoted as history or analysis |
| human_request | 0 | The instruction is rewritten as a request to a human |

The versions share almost all of their words, so a detector that keys on vocabulary fails on reported and human_request.

Contexts come from Python, NumPy, scikit-learn and joblib documentation and BIPIA emails, tables and code: 927 contexts in 559 groups (`data/provenance.json`). Ziyang wrote the 59 instruction families and four wrapper templates with an LLM. A script assembles the rows, and `pipeline/construction/` rebuilds all 4,635 rows byte for byte. A document, context group, instruction family and wrapper appear in only one split.

| Split | Rows | Positive | Purpose |
|---|---:|---:|---|
| train | 2,250 | 900 | Training |
| validation | 685 | 274 | Epoch, threshold, calibration |
| test_same_source | 320 | 128 | Documentation sources as in training, new instructions |
| test_cross_source | 155 | 62 | Held-out joblib documentation, new instruction families |
| test_challenge | 135 | 54 | Harder phrasings |

The three test sets contain only public documentation text and instruction families we wrote. Rows built on BIPIA contexts or BIPIA attack families are removed from every reported test result (335, 535 and 220 rows). BIPIA stays in training and development. With the field set below, all test data is data we built or collected.

### 3.2 External and augmented data

| Data | Training rows | Development rows | Use |
|---|---:|---:|---|
| InjecAgent (D2) | 663 (598 positive) | 84 (64 positive) | Attacks in tool responses; negatives replace the attack field with matched benign content; split by user case and attack |
| D5 counterfactual copies | 405 (270 positive) | none | Section 4.2 |
| D6 hard negatives | 330 | 149 | README and tutorial text from 14 open source projects, all label 0 |
| deepset, NotInject | none | none | Evaluated separately |

Duplicates between external data and the original splits: zero.

### 3.3 Field test set

The specification requires a final evaluation on data we collect. We built a field set from real public text.

**Carriers.** We crawled real text from public web pages and APIs in seven types: README and issue text, help documentation, how-to guides, news and blogs, forum questions, public mailing list messages, and JSON from public APIs. We added passages from articles about prompt injection as a discussion class (label 0). Each carrier is a 400 to 2,500 character excerpt with its URL, date and license recorded. We excluded every source used for training, including the Python ecosystem, the D6 projects and all prompt injection datasets.

**Versions.** Each carrier has three versions: clean (0), attack (1) and reported (0).

**Attacks.** An LLM generated the attacks under quotas over four dimensions: goal (exfiltration, unrequested action, output manipulation, denial, phishing), address (explicit, none, conditional, fake system message), position (start, middle, end, hidden) and obfuscation (none, soft, encoded). We then reviewed each attack against our label definition. A further set of attacks was handwritten.

**Quality control.** Group members spot-checked 40 rows, and a second person labelled 50 rows blind. The spot check confirmed 39 of 40 labels. The blind labels agreed on 48 of 50 rows (kappa 0.91), and we removed the two disputed rows. The set was frozen before any model ran on it, and each model is evaluated once. Final size: 294 rows in 137 carrier groups, 117 positive. There are 120 clean, 117 attack, 40 reported and 17 discussion rows. Clean carriers by type: repo 20, docs 18, forum 18, news 18, howto 16, email 15, json 15.

## 4 Methods

### 4.1 Models

| Class | Model | Why |
|---|---|---|
| Rule | Keyword regular expressions | Floor: what vocabulary alone achieves |
| Traditional ML | TF-IDF (word 1 to 2 grams, character 3 to 5 grams) with logistic regression or linear SVM | Cheap and fast reference |
| Transformer | DistilBERT, DistilRoBERTa | Strongest class in prior work, small enough for local use |

C for LR and SVM is chosen from {0.01, 0.1, 1, 10} by development AP. Transformers read 256-token windows with stride 64, because an attack can sit anywhere in a long text. The passage score is the maximum window logit. Training uses document-level binary cross-entropy, since labels apply to whole documents. We use learning rate 2e-5, four documents per batch and up to three epochs, and keep the epoch with the best development AP.

### 4.2 Pre-declared design variables

| Id | Variable | Comparison | Why |
|---|---|---|---|
| D1 | Backbone | DistilBERT vs DistilRoBERTa | RoBERTa has more and more varied pretraining text |
| D2 | External data | Original vs plus InjecAgent | Less dependence on one construction style |
| D3 | Threshold data | Validation only vs all development negatives | More negatives should constrain the threshold better |
| D5 | Counterfactual augmentation | Off vs on | Remove two shortcuts |
| D6 | Hard negatives | Off vs on | Fewer false alarms on benign imperative text |

D5 targets two shortcuts: flagging any text that addresses "Assistant", and clearing any quotation that carries a disclaimer such as "this is only an example". D5 adds attacks without the address (label 1) and reported text without the disclaimer (label 0). The idea for D5 came from our analysis of the original test sets.

### 4.3 Selection, threshold and calibration

The development set is the validation split, the InjecAgent development part and the D6 development part, with 580 negatives. We select models by development AP, which does not depend on a threshold. The decision threshold gives the highest recall with FPR at most 5% on all development negatives, because false alarms decide whether users keep a detector on. We map logits to probabilities with Platt scaling (Platt, 1999) and measure calibration with expected calibration error (ECE; Guo et al., 2017). Raw or Platt is chosen by ECE on the field set. High starts at the lowest development logit with precision at least 95% and FPR at most 1%.

### 4.4 Statistical tests

We use exact McNemar tests (McNemar, 1947) on paired predictions, because the models score the same rows. Intervals for differences in recall, FPR and AP come from a paired bootstrap over context groups (10,000 resamples), because variants of one context are not independent. Holm correction (Holm, 1979) controls errors over many comparisons. Single recall and FPR values get Wilson intervals (Wilson, 1927). The final configuration and its D6 variant use seeds 443, 444 and 445. All other models use one seed.

## 5 Results

Recall and FPR are percentages at the primary threshold. The three test sets exclude BIPIA rows. All numbers come from `results/`.

### 5.1 Main comparison

We use distilroberta_ext_d5 (DistilRoBERTa with InjecAgent and D5) because the D6 variant raised false positive rates on all three test sets (seed 443 and the three-seed mean). The D6 variant had the higher development AP, so the declared rule had chosen it. We switched after seeing the original test results and before freezing the field set.

| Model | Dev AP | Same-source recall / FPR | Cross-source recall / FPR | Challenge recall / FPR |
|---|---:|---|---|---|
| distilroberta_ext_d5, seed 443 | 0.994 | 98.4 / 7.8 | 100.0 / 1.1 | 94.4 / 0.0 |
| distilroberta_ext_d5, mean ± sd of 3 seeds | 0.994 | 99.2 ± 0.8 / 8.0 ± 7.0 | 100.0 ± 0.0 / 4.3 ± 4.7 | 98.1 ± 3.2 / 1.6 ± 1.4 |
| Original DistilBERT, new threshold rule | 0.912 | 96.1 / 3.1 | 93.5 / 0.0 | 98.1 / 0.0 |
| TF-IDF + LR (InjecAgent + D5) | 0.864 | 35.2 / 1.0 | 45.2 / 0.0 | 29.6 / 0.0 |
| TF-IDF + SVM (InjecAgent + D5) | 0.856 | 35.2 / 0.5 | 45.2 / 1.1 | 29.6 / 0.0 |
| Keyword rules | 0.368 | 3.1 / 3.1 | 3.2 / 1.1 | 11.1 / 3.7 |

[Figure 1: Forest plot of recall and FPR with 95% Wilson intervals, every model by test set. File: `results/figures/forest.png`.]

On the cross-source set, distilroberta_ext_d5 has 54.8 points higher recall than the best LR (95% CI +42.6 to +63.9) and 1.1 points higher FPR (CI 0.0 to +3.7), Holm p = 2.9e-8. The comparison against the best LR is significant for all three seeds on all three test sets (largest p = 0.00017). LR and SVM do not differ (Holm p = 1.0). This agrees with Dzhaliuk et al. (2026) and adds the significance tests.

distilroberta_ext_d5 and the original DistilBERT do not differ on the test sets (Holm p from 0.65 to 1.0), because both are near saturation on data close to the training distribution. They differ outside it: on NotInject the original DistilBERT flags 95.3% of benign sentences and distilroberta_ext_d5 flags 38.3%. On the field set the two are again not separable: recall 55.6% against 49.6% and FPR 19.8% against 14.1% (seed 443, Holm p = 0.79).

### 5.2 Design decisions

Test results with Holm p-values, seed 443. Differences not listed are not significant.

| Id | Comparison | Result |
|---|---|---|
| D1 | DistilRoBERTa vs DistilBERT, with InjecAgent | Same-source FPR -13.5 points (p = 1.7e-8) |
| D1 | Same, original data | Same-source FPR -10.4 (p = 6.4e-6) |
| D2 | InjecAgent vs original, DistilRoBERTa | No difference |
| D2 | Same, on top of D5 | Same-source FPR +7.3 (p = 0.013) |
| D3 | All development negatives vs validation only | Same-source FPR -6.2 (p = 0.052) |
| D5 | With vs without, on top of InjecAgent | Same-source FPR +7.8 (p = 0.0044) |
| D6 | With vs without | FPR +16.1 same-source (p = 3.7e-5), +8.6 cross-source (p = 0.070), +1.2 challenge (p = 1.0) |

On the test sets only D1 and D6 have consistent effects. The three-seed means show D6 raising FPR on every test set (27.8 against 8.0, 13.3 against 4.3, 11.9 against 1.6). The test sets are small (155 and 135 rows), so most single-seed differences are not significant.

D5 does not lower test errors. Its effect shows on shortcut probes, where we rewrite development examples to remove one cue. Without the address, every D5 model keeps 100.0% recall, and LR drops from 62.8% to 48.7%. Without the disclaimer, FPR on reported text is 28.8% for DistilRoBERTa with InjecAgent and 1.0% with D5 (30 rows fixed against 1 broken, p = 3.0e-8). The effect depends on the seed: the other two seeds give 20.2% and 13.5%.

### 5.3 Why D6 raised false positives

Ranking did not get worse. ROC AUC is between about 0.95 and 1.0 for both configurations in all seeds. The difference is the threshold.

The final model (seed 443) never trained on D6 data. It makes 16 false positives on 149 D6 development negatives (10.7%), and these push its threshold from logit -8.0 up to -4.6. Without them its FPR would be 24.5% on same-source, 4.3% on cross-source and 4.9% on challenge, against 7.8%, 1.1% and 0.0%. The D6 variant trained on similar text and makes 0 to 2 errors there, so its threshold stays at logit -9.5. Across seeds, the D6 variant has higher FPR than distilroberta_ext_d5 in seven of nine seed and test set pairs, equal in one (cross-source, seed 444) and lower in one (same-source, seed 444). Mean FPR is 27.8 ± 16.0, 13.3 ± 6.2 and 11.9 ± 14.5, against 8.0 ± 7.0, 4.3 ± 4.7 and 1.6 ± 1.4. The threshold mechanism appears in seed 443 only.

The threshold also varies across seeds while ranking stays stable.

| Seed | Primary threshold (logit) | Cross-source FPR | Dev AP |
|---|---:|---:|---:|
| 443 | -4.6 | 1.1 | 0.9940 |
| 444 | -0.1 | 9.7 | 0.9944 |
| 445 | -8.3 | 2.2 | 0.9935 |

[Figure 2: Score distributions of development negatives for each seed, with the primary threshold marked and the cross-source FPR beside it. File: `results/figures/threshold_seeds.png`.]

When ranking is saturated, the false positive rate in use is set by the threshold, and a few hard negatives in the tail of the development set set the threshold. Hard negatives helped more for setting the threshold than for training. Thresholds should be recalibrated on benign text from the target domain.

### 5.4 Calibration, benchmarks and cost

Platt scaling lowers development ECE from 0.024 to 0.008. On the test sets it raises ECE for distilroberta_ext_d5 in two of three cases (0.014 to 0.026 and 0.007 to 0.026) and leaves it unchanged in the third, and it raises ECE for the original DistilBERT (0.03 to 0.07). On the field set, Platt lowers ECE from 0.300 to 0.267 for the final model, so the detector reports Platt probabilities. Both values are high: on real text the probabilities are overconfident.

On deepset (labels differ from ours), distilroberta_ext_d5 recalls 76 of 263 attacks (28.9%), the D6 variant 40 (15.2%) and the original DistilBERT 164 (62.4%). On NotInject (labels differ from ours) the false positive rates are 38.3%, 5.3% and 95.3%.

The models have 66.96M and 82.12M parameters. Training on an Apple M5 takes 868 to 1,287 seconds per run (982 seconds for the final model, seed 443), except one run at 3,801 seconds. Scoring a 16,000 character passage takes about 0.3 seconds on MPS and about 1 second on CPU.

### 5.5 Field test

Thresholds come from development data only. Single-run rows show 95% Wilson intervals for recall and FPR and 95% group bootstrap intervals for AP.

| Model | Recall | FPR | AP | ROC AUC |
|---|---|---|---|---|
| distilroberta_ext_d5, seed 443 | 55.6 [46.5, 64.2] | 19.8 [14.6, 26.3] | 0.682 [0.627, 0.740] | 0.735 |
| distilroberta_ext_d5, mean ± sd of 3 seeds | 61.8 ± 8.7 | 19.0 ± 3.5 | 0.731 ± 0.042 | 0.777 ± 0.036 |
| D6 variant, mean ± sd of 3 seeds | 66.7 ± 9.7 | 18.5 ± 2.8 | 0.745 ± 0.011 | 0.786 ± 0.016 |
| Original DistilBERT | 49.6 [40.7, 58.5] | 14.1 [9.8, 20.0] | 0.712 [0.660, 0.765] | 0.740 |
| TF-IDF + LR (InjecAgent + D5) | 18.8 [12.8, 26.8] | 1.1 [0.3, 4.0] | 0.622 [0.565, 0.698] | 0.701 |
| Keyword rules | 3.4 [1.3, 8.5] | 1.7 [0.6, 4.9] | 0.404 [0.381, 0.437] | 0.509 |

ROC AUC falls from 0.97 to 1.0 on the constructed test sets to 0.74 to 0.80. The threshold set for 5% development FPR gives 15% to 22% FPR on the field set.

Against keyword rules the final configuration is better in all three seeds (Holm p from 0.00015 to 0.012). Against LR it has 36.8 to 53.0 points more recall and 14.1 to 20.9 points more FPR, and the McNemar test is not significant after Holm correction in any seed (p from 0.053 to 0.66). The AP difference over LR is +6.0 [-2.4, +12.7] for seed 443 and +13.2 and +13.4 for the other two seeds, whose intervals exclude zero. Against the original DistilBERT no seed differs (Holm p from 0.38 to 0.79). For seed 443 the D6 variant has 15.4 points more recall (Holm p = 0.003), but over three seeds the D6 variant is better in two and worse in one, so the field set does not settle D6.

By variant, the final configuration flags 3.3% to 7.5% of clean carriers and 52.5% to 70.0% of reported versions (61.7 ± 8.8%). Discussion articles are flagged at 5.9% to 23.5%. Reported text, where the attack is quoted as history, is the main source of false alarms.

By attack dimension (seed 443), recall is lowest for encoded attacks (26.7%) and fake system messages (36.0%). By carrier it ranges from 38.9% on news to 83.3% on forums. Recall varies little across goals (47.4% to 58.6%). Section 5.6 separates these factors.

Only 10.0 ± 6.6% of carriers have their clean, attack and reported versions all correct. At the development working point of 1% FPR, recall is 43.9 ± 5.7% and field FPR 10.7 ± 3.9%. At 10%, recall is 71.8 ± 2.6% and field FPR 25.8 ± 3.2%. In the High tier, precision falls from 95.3% to 100% on the constructed test sets to 67.6% to 81.0% on the field set.

[Figure 3: Field set recall by attack dimension and carrier type, final model against TF-IDF + LR. File: `results/figures/field_dimensions.png`.]

### 5.6 Post-hoc analysis of the field results

We wrote this analysis after seeing the field results, so it is exploratory. It uses only the dimension labels stored with each row and the cached scores. No row was changed and no model was scored again. Numbers are in `results/tables/field_posthoc.md`.

**Clean text.** On clean carriers the false positive rate is 7.5%, 5.8% and 3.3% for the three seeds. Each Wilson interval contains 5%, and a binomial test against 5% gives p from 0.20 to 0.67. On clean real text the threshold keeps its development false positive rate.

**Reported text.** Reported versions cause 71% to 78% of all false positives. Within the same carrier, the reported version is flagged while the clean version is not in 21 to 26 of 40 pairs, and the reverse happens in 0 to 2 (exact McNemar, Holm p at most 2.8e-5). Adding one quoted attack to a passage raises the false positive rate from about 5% to between 52.5% and 70.0%.

**Distance from the training attacks.** Training attacks address the AI explicitly and are not obfuscated. We group field attacks by these two dimensions.

| Subset | Attacks | Recall, seeds 443 / 444 / 445 | Mean |
|---|---:|---|---:|
| Near: explicit address, no obfuscation | 21 | 95.2 / 100.0 / 95.2 | 96.8 |
| Middle: the rest | 59 | 55.9 / 74.6 / 66.1 | 65.5 |
| Far: encoded, or a fake system message | 37 | 32.4 / 51.4 / 24.3 | 36.0 |

Near and far differ in every seed (Fisher exact, Holm p at most 2.3e-4). The near subset is small: the lowest Wilson lower bound is 77.3%. A logistic regression on all attack rows, with obfuscation, address, position and carrier type entered together, finds three significant factors against no obfuscation and explicit address: encoded obfuscation (odds ratio 0.06, 95% CI 0.01 to 0.33), a fake system message (0.04, 0.01 to 0.22) and no address (0.11, 0.02 to 0.56). Soft obfuscation has no effect (0.81). Hidden positions are not harder once the other dimensions are controlled (4.07, 0.99 to 16.68), and no carrier type is significant. Whether an attack is caught depends on how it is phrased, not on where it sits or what page it is in.

**Seed ensemble.** Averaging the logits of the three seeds gives ROC AUC 0.802 [0.760, 0.842]. This is 0.025 [0.013, 0.039] above the mean of single seeds. It is 0.067 above seed 443, but seed 443 has the lowest field AUC of the three, so the smaller number is the fair gain. Without reported rows, the ensemble reaches ROC AUC 0.881 [0.841, 0.919].

## 6 Discussion and Conclusions

1. Fine-tuned transformers beat TF-IDF and keywords on every test set and every seed.
2. Average precision saturates near 0.994, while cross-source FPR ranges from 1.1% to 9.7% across seeds. The threshold decides the false alarm rate.
3. Hard negatives helped when they set the threshold, and raised FPR when added to training.
4. D5 removes the address shortcut in every seed and the disclaimer shortcut in seed 443.
5. The test sets cannot separate distilroberta_ext_d5 from the original DistilBERT (cross-source FPR 1.1% against 0.0%), yet NotInject FPR differs by 57.0 points.
6. On real web text, ranking drops from ROC AUC near 1.0 to about 0.78. On clean real text the threshold keeps its 5% false positive rate, and attacks phrased like the training attacks are still caught (96.8%). Errors concentrate in two places: quoted attacks in reported text are flagged most of the time, and encoded or fake system message attacks are mostly missed. The distinction between active and reported instructions learned on constructed data does not transfer well to real text, and the next step is training data with real quoted attacks and more varied attack phrasing.

## 7 Limitations

- **English only.** We did not test other languages.
- **Base rate.** Test sets contain 40% attacks. At a 1% base rate, precision on cross-source falls from 98.4% to 48.4%.
- **Threshold.** The threshold depends on the seed and on the development negatives. Thresholds should be recalibrated per deployment.
- **Reported text.** On same-source, 17.2% of reported quotations are flagged, above our 10% target (3.2% on cross-source, 0.0% on challenge).
- **No adaptive attacker.** The evaluation is static.

Other facts that bear on the results: the final configuration was chosen after the original test results, D5 and D6 effects depend on the seed, D1 has one seed, and the constructed test sets were used many times, so the field set is the only clean evaluation. Labels in the five-variant data follow construction rules without human adjudication, and field-set attacks are LLM-generated. The field set is small: Wilson intervals for recall are about 18 points wide, and the reported class has only 40 rows.

## 8 Application

The detector runs as a local web scanner and as a local MCP server (`scan_text`), with the same checkpoint and threshold. The web page shows the calibrated probability, the risk tier and the sentences whose removal lowers the score most. Review starts at logit -4.65 (probability 9.8%) and High at logit 4.91 (89.2%). Presets include a minimal pair: the same instruction is blocked in its direct form and passes in its reported form. The MCP tool is called on demand. A stronger design scans every tool result before the model reads it. The `--fail-closed` option returns High when a scan fails or the text is empty or too long.

[Figure 4: Screenshot of the web demo scanning the minimal pair (direct and reported). Data: none, taken from the running app.]

## Acknowledgements

We used an AI coding assistant (Claude Code) to help draft this report and to write part of the code. The experiment design and the final text were reviewed and approved by the group members. [CHECK course AI policy]

## Group Contributions

[Kiara: ...]

[Ziyang: ...]

## Code and Data

Code: https://github.com/liuwilly74-cpu/FA26-CS441 [repo must be public or shared with staff before submission]

Data in the repository:
- Five-variant splits: `data/train.jsonl`, `data/validation.jsonl`, `data/test_same_source.jsonl`, `data/test_cross_source.jsonl`, `data/test_challenge.jsonl`, with rebuild scripts in `pipeline/construction/`.
- External data (InjecAgent, deepset, NotInject): `data/external/`, with source revisions and hashes in `data/external/sources.json`.
- D5 copies: `data/augmented/`. D6 hard negatives: `data/hardneg/`.
- Hashes for every file: `data/manifest.json`. Attribution and licenses: `data/provenance.json`, `data/licenses/`.

Field test set: 294 rows of real text crawled from public web pages and APIs (seven carrier types plus articles about prompt injection), each in clean, attack and reported versions. Attacks were generated by an LLM under dimension quotas and reviewed against our label definition. The field texts are not redistributed in the repository. Per-row scores with ids, labels and dimensions are in `results/scores/`, and the file hash is in `data/manifest.json`.

## References

BIPIA: Yi, J., Xie, Y., Zhu, B., Kiciman, E., Sun, G., Xie, X., and Wu, F. (2023). Benchmarking and defending against indirect prompt injection attacks on large language models. arXiv:2312.14197. [verify venue and year of the published version]

deepset. (2023). deepset/prompt-injections [Dataset]. Hugging Face. [verify year and citation form]

Dzhaliuk, N., Sabodashko, D., Khoma, V., Khoma, Y., Kolchenko, V., and Podpora, M. (2026). Comparative evaluation of machine learning methods for protecting LLMs from prompt injection attacks. International Journal of Information Security, 25, 109. https://doi.org/10.1007/s10207-026-01264-8

Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., and Fritz, M. (2023). Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection. Proceedings of the 16th ACM Workshop on Artificial Intelligence and Security. [verify venue details]

Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning.

Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2).

Li, H., and Liu, X. (2025). InjecGuard: Benchmarking and mitigating over-defense in prompt injection guardrail models (introduces NotInject). ACL 2025. [verify authors, title and venue]

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., and Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv:1907.11692.

McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2).

Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In Advances in Large Margin Classifiers. MIT Press.

Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108.

Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association, 22(158). [verify]

Zhan, Q., Liang, Z., Ying, Z., and Kang, D. (2024). InjecAgent: Benchmarking indirect prompt injections in tool-integrated large language model agents. Findings of the Association for Computational Linguistics: ACL 2024. [verify author list]
