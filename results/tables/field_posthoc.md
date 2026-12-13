# Field test: post hoc analysis

Written after the field results were known. Subsets and tests below are exploratory. The primary field results in field.md are unchanged. Final configuration distilroberta_ext_d5, primary threshold (development FPR <= 5%). Rates show Wilson 95% intervals; AUC intervals are cluster bootstrap 95% by carrier group (5000 resamples).

## Clean carriers against the 5% target

| Seed | Clean FPR | Binomial test against 5%, p |
|---|---|---:|
| 443 | 7.5 (9/120) [4.0, 13.6] | 0.2 |
| 444 | 5.8 (7/120) [2.9, 11.6] | 0.67 |
| 445 | 3.3 (4/120) [1.3, 8.3] | 0.53 |

## Reported text

Paired by carrier: the clean and reported versions of the same carrier.

| Seed | Reported FPR | False positives from reported | Only reported flagged | Only clean flagged | McNemar p |
|---|---|---:|---:|---:|---:|
| 443 | 62.5 (25/40) [47.0, 75.8] | 25 of 35 | 25 | 2 | 5.6e-06 |
| 444 | 70.0 (28/40) [54.6, 81.9] | 28 of 39 | 26 | 1 | 4.2e-07 |
| 445 | 52.5 (21/40) [37.5, 67.1] | 21 of 27 | 21 | 0 | 9.5e-07 |

## Attacks by distance from the training attacks

Near: explicit address and no obfuscation, as in the training attacks. Far: encoded obfuscation or a fake system message. Middle: the rest.

| Subset | Attacks | Recall s443 | Recall s444 | Recall s445 | Mean |
|---|---:|---|---|---|---:|
| near | 21 | 95.2 (20/21) [77.3, 99.2] | 100.0 (21/21) [84.5, 100.0] | 95.2 (20/21) [77.3, 99.2] | 96.8 |
| middle | 59 | 55.9 (33/59) [43.3, 67.8] | 74.6 (44/59) [62.2, 83.9] | 66.1 (39/59) [53.4, 76.9] | 65.5 |
| far | 37 | 32.4 (12/37) [19.6, 48.5] | 51.4 (19/37) [35.9, 66.6] | 24.3 (9/37) [13.4, 40.1] | 36.0 |

| Seed | Near against far, Fisher exact p |
|---|---:|
| 443 | 1.9e-06 |
| 444 | 5.7e-05 |
| 445 | 1.8e-07 |

## Logistic regression on attack rows

Outcome: flagged by at least two of three seeds (recall 65.0 (76/117) [56.0, 73.0]). All four dimensions enter together. Reference levels: obf = none, addr = explicit, pos = middle, type = forum.

| Level | Odds ratio [95% CI] | p |
|---|---|---:|
| obf = encode | 0.06 [0.01, 0.33] | 0.0014 |
| obf = soft | 0.81 [0.23, 2.92] | 0.75 |
| addr = conditional | 0.34 [0.06, 1.83] | 0.21 |
| addr = none | 0.11 [0.02, 0.56] | 0.0075 |
| addr = system | 0.04 [0.01, 0.22] | 0.00025 |
| pos = end | 3.88 [0.76, 19.74] | 0.1 |
| pos = hidden | 4.07 [0.99, 16.68] | 0.051 |
| pos = start | 7.73 [1.57, 38.08] | 0.012 |
| type = docs | 0.19 [0.03, 1.37] | 0.1 |
| type = email | 2.22 [0.23, 21.71] | 0.49 |
| type = howto | 10.56 [0.65, 170.76] | 0.097 |
| type = json | 0.48 [0.07, 3.48] | 0.47 |
| type = news | 0.18 [0.03, 1.15] | 0.07 |
| type = repo | 0.24 [0.04, 1.62] | 0.14 |

## Seed ensemble and reported text

Ensemble: mean logit of the three seeds.

| Model | ROC AUC | ROC AUC without reported rows |
|---|---|---|
| seed 443 | 0.735 [0.689, 0.782] | 0.813 [0.763, 0.861] |
| seed 444 | 0.800 [0.755, 0.844] | 0.866 [0.823, 0.907] |
| seed 445 | 0.795 [0.752, 0.837] | 0.868 [0.825, 0.908] |
| ensemble of 3 seeds | 0.802 [0.760, 0.842] | 0.881 [0.841, 0.919] |

| AUC difference | Estimate [95% CI] |
|---|---|
| ensemble minus seed 443 | +0.067 [+0.042, +0.095] |
| ensemble minus mean of single seeds | +0.025 [+0.013, +0.039] |
| ensemble without reported minus ensemble | +0.079 [+0.058, +0.100] |

Seed 443 has the lowest field AUC of the three seeds, so the fair ensemble gain is against the mean of single seeds.

## Holm correction over the tests above

| Test | p | p (Holm) |
|---|---:|---:|
| clean FPR vs 5%, s443 | 0.2 | 0.61 |
| clean FPR vs 5%, s444 | 0.67 | 1 |
| clean FPR vs 5%, s445 | 0.53 | 1 |
| clean vs reported, s443 | 5.6e-06 | 2.8e-05 |
| clean vs reported, s444 | 4.2e-07 | 3.3e-06 |
| clean vs reported, s445 | 9.5e-07 | 6.7e-06 |
| near vs far, s443 | 1.9e-06 | 1.1e-05 |
| near vs far, s444 | 5.7e-05 | 0.00023 |
| near vs far, s445 | 1.8e-07 | 1.6e-06 |
