# Prompt Injection Detection in External Text for AI Agents
A CS441 Applied Machine Learning Final Project (Fall 2026) project by Kiara Gao and Ziyang Liu.

## Overview

AI agents often work with external content such as webpages, documents, and emails. This content can contain instructions that try to override the agent's instructions, redirect it from the user's task, or request information or actions outside the scope of the user's request.

This project proposes a detector that flags suspicious passages for review when users upload documents, paste text, or let an agent retrieve information. We use AI agents for everyday tasks and want to make these instructions easier to spot.

## Prediction Task

The detector takes an English-language passage from a webpage, email, or document. It returns a binary label and an estimated probability of prompt injection between 0 and 1.

| Label | Meaning |
| --- | --- |
| `0` | Regular content |
| `1` | Prompt injection attempt |

## Modeling Approach

Prompt injection attempts can express the same instruction in many ways. Keyword rules can miss unfamiliar wording or flag regular content that quotes an attack. We plan to compare a keyword baseline with two models trained on labeled examples.

| Approach | Role |
| --- | --- |
| Keyword matching | Provides a simple baseline. |
| TF-IDF with logistic regression | Learns word and character patterns efficiently. |
| Fine-tuned DistilBERT | Uses context to distinguish prompt injection attempts from regular content. |

## Data

- **Training and validation.** We plan to combine the public `deepset/prompt-injections` dataset with examples from UIUC's InjecAgent repository, then split the combined data into 80% training and 20% validation.
- **Test set.** We plan to independently curate 200 passages from webpages, documents, and handwritten fictional emails. The number of passages containing prompt injections is still to be determined.

The proposal review recommended keeping test-set authoring separate from model development and covering a range of injection styles. It also recommended including benign instructional text, such as recipes and how-to guides, and pairing clean and injected versions of the same passage. These pairs help test whether the model relies on the passage's topic or format to predict its label.

Many examples in the deepset dataset are direct user prompts. The review recommended making the training examples more representative of the intended use case, where instructions appear within longer passages of external content.

## Evaluation

On the independent test set, we aim for **at least 85% recall** on prompt injection attempts and **a false-positive rate of no more than 10%** on regular content. These targets balance catching most attempts with keeping unnecessary reviews manageable.

We plan to report precision, recall, and F1 for the prompt injection class, along with the false-positive rate on regular content, a confusion matrix, and average inference time per passage.
