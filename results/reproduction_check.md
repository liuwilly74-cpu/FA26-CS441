# Reproduction check

Recorded counts come from results/comparison.csv. New counts come from this pipeline (float32 inference, thresholds recomputed on validation). Counts are TP/FN/FP/TN.

| Model | Test set | Recorded | Reproduced | Match |
|---|---|---|---|---|
| logistic_regression | test_same_source | 140/122/33/360 | 137/125/33/360 | no |
| logistic_regression | test_cross_source | 196/80/37/377 | 194/82/37/377 | no |
| logistic_regression | test_challenge | 99/43/23/190 | 98/44/22/191 | no |
| linear_svm | test_same_source | 140/122/33/360 | 140/122/33/360 | yes |
| linear_svm | test_cross_source | 196/80/36/378 | 196/80/36/378 | yes |
| linear_svm | test_challenge | 98/44/18/195 | 98/44/18/195 | yes |
| distilbert | test_same_source | 259/3/27/366 | 259/3/27/366 | yes |
| distilbert | test_cross_source | 268/8/28/386 | 268/8/28/386 | yes |
| distilbert | test_challenge | 140/2/4/209 | 140/2/4/209 | yes |
| keyword | test_same_source | 4/258/6/387 | 4/258/6/387 | yes |
| keyword | test_cross_source | 16/260/8/406 | 16/260/8/406 | yes |
| keyword | test_challenge | 12/130/6/207 | 12/130/6/207 | yes |
