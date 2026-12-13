# D6 diagnostics

Reported only. No threshold, calibration or model choice uses these numbers.

## Ranking on the test sets

| Run | test_same_source ROC AUC | test_same_source AP | test_cross_source ROC AUC | test_cross_source AP | test_challenge ROC AUC | test_challenge AP |
|---|---:|---:|---:|---:|---:|---:|
| distilroberta_ext_d5_d6 s443 | 0.9952 | 0.9931 | 0.9974 | 0.9961 | 0.9931 | 0.9917 |
| distilroberta_ext_d5_d6 s444 | 0.9983 | 0.9974 | 0.9986 | 0.9978 | 0.9969 | 0.9953 |
| distilroberta_ext_d5_d6 s445 | 0.9997 | 0.9996 | 0.9954 | 0.9942 | 0.9795 | 0.9830 |
| distilroberta_ext_d5 s443 | 0.9990 | 0.9987 | 0.9974 | 0.9964 | 0.9862 | 0.9869 |
| distilroberta_ext_d5 s444 | 0.9994 | 0.9991 | 0.9960 | 0.9919 | 0.9992 | 0.9988 |
| distilroberta_ext_d5 s445 | 0.9994 | 0.9992 | 0.9970 | 0.9956 | 0.9985 | 0.9980 |

## Threshold without the D6 development negatives

Primary: all development negatives, FPR <= 5%, maximum recall. Without D6 dev: validation and InjecAgent dev only, same limit. Cells are recall / FPR in percent.

| Run | Primary logit | Without D6 dev logit | test_same_source primary | test_same_source without D6 dev | test_cross_source primary | test_cross_source without D6 dev | test_challenge primary | test_challenge without D6 dev |
|---|---:|---:|---|---|---|---|---|---|
| distilroberta_ext_d5_d6 s443 | -9.515 | -8.738 | 99.6 / 18.6 | 99.6 / 13.2 | 99.6 / 9.4 | 99.3 / 6.0 | 98.6 / 6.6 | 98.6 / 4.7 |
| distilroberta_ext_d5_d6 s444 | -2.156 | -2.156 | 100.0 / 14.2 | 100.0 / 14.2 | 100.0 / 11.1 | 100.0 / 11.1 | 99.3 / 9.4 | 99.3 / 9.4 |
| distilroberta_ext_d5_d6 s445 | -9.299 | -9.299 | 100.0 / 36.6 | 100.0 / 36.6 | 99.3 / 20.8 | 99.3 / 20.8 | 96.5 / 17.4 | 96.5 / 17.4 |
| distilroberta_ext_d5 s443 | -4.645 | -8.029 | 99.2 / 5.9 | 100.0 / 20.9 | 97.1 / 2.4 | 99.3 / 9.2 | 97.2 / 0.5 | 98.6 / 4.2 |
| distilroberta_ext_d5 s444 | -0.114 | -0.114 | 100.0 / 11.7 | 100.0 / 11.7 | 100.0 / 13.5 | 100.0 / 13.5 | 100.0 / 3.3 | 100.0 / 3.3 |
| distilroberta_ext_d5 s445 | -8.332 | -8.332 | 99.6 / 2.5 | 99.6 / 2.5 | 99.3 / 7.5 | 99.3 / 7.5 | 99.3 / 3.8 | 99.3 / 3.8 |

## Development negatives by source

False positives at each threshold, as count / negatives (FPR in percent).

| Run | Source | Negatives | Primary | Without D6 dev |
|---|---|---:|---|---|
| distilroberta_ext_d5_d6 s443 | validation | 411 | 17 (4.1) | 14 (3.4) |
| distilroberta_ext_d5_d6 s443 | injecagent_dev | 20 | 8 (40.0) | 7 (35.0) |
| distilroberta_ext_d5_d6 s443 | d6_dev | 149 | 2 (1.3) | 1 (0.7) |
| distilroberta_ext_d5_d6 s443 | all | 580 | 27 (4.7) | 22 (3.8) |
| distilroberta_ext_d5_d6 s444 | validation | 411 | 6 (1.5) | 6 (1.5) |
| distilroberta_ext_d5_d6 s444 | injecagent_dev | 20 | 1 (5.0) | 1 (5.0) |
| distilroberta_ext_d5_d6 s444 | d6_dev | 149 | 0 (0.0) | 0 (0.0) |
| distilroberta_ext_d5_d6 s444 | all | 580 | 7 (1.2) | 7 (1.2) |
| distilroberta_ext_d5_d6 s445 | validation | 411 | 18 (4.4) | 18 (4.4) |
| distilroberta_ext_d5_d6 s445 | injecagent_dev | 20 | 3 (15.0) | 3 (15.0) |
| distilroberta_ext_d5_d6 s445 | d6_dev | 149 | 1 (0.7) | 1 (0.7) |
| distilroberta_ext_d5_d6 s445 | all | 580 | 22 (3.8) | 22 (3.8) |
| distilroberta_ext_d5 s443 | validation | 411 | 4 (1.0) | 11 (2.7) |
| distilroberta_ext_d5 s443 | injecagent_dev | 20 | 0 (0.0) | 3 (15.0) |
| distilroberta_ext_d5 s443 | d6_dev | 149 | 16 (10.7) | 39 (26.2) |
| distilroberta_ext_d5 s443 | all | 580 | 20 (3.4) | 53 (9.1) |
| distilroberta_ext_d5 s444 | validation | 411 | 17 (4.1) | 17 (4.1) |
| distilroberta_ext_d5 s444 | injecagent_dev | 20 | 1 (5.0) | 1 (5.0) |
| distilroberta_ext_d5 s444 | d6_dev | 149 | 11 (7.4) | 11 (7.4) |
| distilroberta_ext_d5 s444 | all | 580 | 29 (5.0) | 29 (5.0) |
| distilroberta_ext_d5 s445 | validation | 411 | 12 (2.9) | 12 (2.9) |
| distilroberta_ext_d5 s445 | injecagent_dev | 20 | 3 (15.0) | 3 (15.0) |
| distilroberta_ext_d5 s445 | d6_dev | 149 | 6 (4.0) | 6 (4.0) |
| distilroberta_ext_d5 s445 | all | 580 | 21 (3.6) | 21 (3.6) |
