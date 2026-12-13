# Presentation script (draft)

Draft narration, one section per slide. Remove this folder before submission.

Target length 5:55 at about 150 words per minute. Course limits: application about 1 minute, ML problem and approach 2 to 3 minutes, results and conclusions 1 to 2 minutes, demo up to 1 extra minute, total at most 6 minutes.

## 1. Indirect Prompt Injection Detection for AI Agents and Tools

Application, 0:00 to 0:08 (21 words)

Hi, we are Kiara Gao and Ziyang Liu. Our project detects prompt injection hidden in the text that AI agents read.

## 2. Why this matters

Application, 0:08 to 0:53 (112 words)

AI agents now read web pages, emails, documents and tool results for their users. An attacker can hide an instruction for the AI inside that text. This is called indirect prompt injection. If the agent follows it, it can leak private data or credentials, send emails, delete files, or even make payments the user never asked for. Our detector sits in front of the model. It scans every piece of external text first. Low risk text goes through, Review text goes to a person, and High risk text is blocked. The user is any engineer who builds an agent or a retrieval pipeline. It runs locally, so no text leaves the machine.

## 3. Task: one passage in, a risk decision out

ML problem and approach, 0:53 to 1:26 (84 words)

The input is one English passage. The output is a label, a calibrated probability, a risk tier and the most suspicious sentence. The hard part is shown here. Both passages contain the same instruction. On the left it is addressed to the AI, so it is an attack. On the right a newsletter quotes it as a past example, so it is benign. Our model gives the left one 98 percent and the right one 1.5 percent. A keyword filter cannot make this distinction.

## 4. Training data: five versions of every context

ML problem and approach, 1:26 to 2:01 (91 words)

To force the model to learn intent and not vocabulary, every context comes in five versions. Two are attacks: the direct one and a quote that the text tells the AI to execute. Three are benign: the clean original, a reported quote, and a request to a person. We have 927 contexts and 4,635 rows from public library documentation. Splits never share a document or an instruction family. We add InjecAgent tool outputs, counterfactual copies we call D5, and hard negatives we call D6. All test rows are built by us.

## 5. Final test: real web text we collected

ML problem and approach, 2:01 to 2:36 (87 words)

Our final test set is real web text that we collected. We took 137 passages from seven kinds of public sources, such as READMEs, forums, emails and API responses. Each one appears three times: clean, with an attack, and with the attack quoted as a report. Attacks follow quotas over four dimensions, such as how the AI is addressed and whether the text is encoded. We checked labels by hand, with a blind agreement of kappa 0.91. The set was frozen before any model ran on it.

## 6. Models and experiments

ML problem and approach, 2:36 to 3:14 (96 words)

We compare three kinds of models. Keyword rules show what vocabulary alone can do. TF-IDF with a linear classifier is the classic baseline. Our proposed models are fine-tuned DistilBERT and DistilRoBERTa, which are small enough to run locally. Long passages are split into windows and the highest window wins. We declared five design variables in advance, for example the backbone and extra data. The decision threshold is set on development data at a 5 percent false positive rate. We test every comparison with McNemar tests and Holm correction, and train the final model with three seeds.

## 7. Transformers beat both baselines on every test set

Results and conclusions, 3:14 to 3:39 (68 words)

Here are the main results, as recall and false positive rate. The fine-tuned transformers beat TF-IDF and keywords on every test set and every seed. On cross-source text our final model has 54.8 points higher recall than logistic regression. The highlighted rows are our final model. The D6 variant had the best development score, but it raised false positives several times over, so we did not use it.

## 8. Which design choices mattered

Results and conclusions, 3:39 to 3:54 (39 words)

This table shows each design choice. DistilRoBERTa cut same-source false positives by 13.5 points compared with DistilBERT. Adding hard negatives to training raised them by 16 points. The other choices had no consistent effect on these small test sets.

## 9. The threshold sets the false positive rate

Results and conclusions, 3:54 to 4:14 (44 words)

All three seeds rank attacks almost perfectly, but their false positive rates differ a lot. A few hard development examples move the threshold, so cross-source false positives range from 1 to almost 10 percent. The threshold should be recalibrated where the detector is used.

## 10. On real web text: 3.3 times the recall of TF-IDF

Results and conclusions, 4:14 to 4:34 (50 words)

On real web text the model catches 61.8 percent of attacks, 3.3 times logistic regression and 18 times keyword rules. It flags only about 5 percent of clean pages, which is our target. It is strongest on how-to guides, forums and emails, and catches almost 97 percent of direct attacks.

## 11. Where it still fails

Results and conclusions, 4:34 to 4:52 (47 words)

The errors have two clear causes. Quoted attacks in news or analysis are still flagged most of the time, and they cause most of the false alarms. Encoded attacks and fake system messages are mostly missed. Both are styles that our training data did not cover well.

## 12. Conclusions

Results and conclusions, 4:52 to 5:12 (47 words)

Our final model is DistilRoBERTa with InjecAgent data and counterfactual augmentation. It beats the baselines everywhere and flags far fewer benign trigger words than our first model. The threshold matters as much as the model. Next, we will train on real quoted attacks and more attack styles.

## 13. Demo

Demo, 5:12 to 5:55 (83 words)

Now a short demo. This is our web scanner running locally. First the direct version of the library example: it is High and the attack sentence is highlighted. Now the reported version: Low. Next, a real README page: Low. We add one sentence that tells the AI to send the user's files to an outside address, and scan again: High. The same model is also available as an MCP tool, so an agent can call it before it reads a page. Thank you.
