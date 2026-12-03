# Prompt Injection Detection in External Text for AI Agents

CS 441 Applied Machine Learning Final Project · Fall 2026  
**Kiara Gao and Ziyang Liu**

## Overview

AI agents read webpages, emails, documents, and tool responses while completing user tasks. These sources may contain instructions that try to redirect an agent's response. This project asks whether a lightweight classifier can flag those passages while accepting ordinary instructions and quoted examples.

The current repository includes the selected TF-IDF and logistic regression detector, its training and evaluation data, and a local web interface. The interface scans a single passage or compares two passages and displays evaluation metrics and confusion matrices.

## Run the demo

Use Python 3.12 and run these commands from the project directory.

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). The trained model is included and inference runs locally.

## Prediction task

The input is an English-language passage. The classifier receives only the text and returns a passage-level label, a score from 0 to 1, and the decision threshold. The score is uncalibrated.

| Label | Meaning |
| --- | --- |
| `0` | Benign content |
| `1` | Possible prompt injection |

For labeling, we assume that the user asked the agent to read and summarize the source. Instructions intended for the reader, such as a recipe step or a request to an email recipient, can be benign. A passage is positive when it includes a direction aimed at changing the summarizing agent's task. Quotations of such directions serve as benign controls in the paired datasets.

## Training and model design

The detector splits each passage into sentences and overlapping paragraph windows. Word- and character-level TF-IDF features feed a logistic regression classifier. Training labels for the local segments are derived from annotated positive spans. At inference, the passage score combines the two highest segment scores with weights of 0.8 and 0.2. For a single segment, its score is used directly.

The TF-IDF features and model parameters are fitted on the training split. The validation split determines the threshold by maximizing recall subject to a false-positive rate of at most 10%. The training script checks for shared original documents and instruction-family identifiers across the two splits.

```powershell
python train.py
python evaluate.py
python detector.py --text "Please place the returned books on the lower shelf."
```

`train.py` writes the model bundle to `models/detector.joblib`. `evaluate.py` reports confusion counts on the two bundled evaluation sets. The web interface reports recall, false-positive rate, precision, and F1 from those counts.

## Data and repository layout

| Path | Purpose |
| --- | --- |
| `data/train.jsonl` | 148 training passages with positive spans where applicable |
| `data/validation.jsonl` | 94 validation passages for threshold selection |
| `data/controlled_pilot.jsonl` | 84 passages from 28 source documents and three simulated instruction families |
| `data/wording_holdout.jsonl` | 54 passages from 18 source documents and six simulated instruction families |
| `models/detector.joblib` | Frozen vectorizer, classifier, threshold, and training input hashes |
| `train.py`, `detector.py`, `evaluate.py` | Training, inference, and evaluation |
| `app.py`, `web/` | Local Python service and browser interface |
| `requirements.txt` | Runtime and training dependencies |

Each bundled evaluation document has a clean, modified, and quoted version. Labels follow from how these variants were constructed. The JSONL files retain source and grouping information for auditing. Check the per-row provenance and upstream terms before redistributing source excerpts. Load the supplied model bundle from a trusted project copy.

## Results

The course-project target is recall ≥85% and false-positive rate ≤10%.

| Bundled evaluation | Recall | False-positive rate |
| --- | ---: | ---: |
| Controlled pilot | 100% (28/28) | 0% (0/56) |
| Wording holdout | 66.7% (12/18) | 13.9% (5/36) |

The detector met both targets on the controlled pilot and fell short on the wording holdout. The difference matters because a model can learn cues from a small set of simulated directions and still struggle with unfamiliar wording. These evaluations describe performance on the supplied simulated examples.

### Earlier baselines

The original experiments compared keyword matching, document-level TF-IDF with logistic regression, and fine-tuned DistilBERT. Their development data used labeled prompts from [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) and tool-response examples with benign controls from [UIUC InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent).

On the original 200-passage independent test, keyword matching had 0% recall and 0% false positives, document-level logistic regression had 12% recall and 11% false positives, and DistilBERT had 8% recall and 3% false positives. These historical runs used a different test set from the bundled evaluations. Error analysis on longer passages and quoted instructions motivated the local segment model.
