| Configuration | Test set | Recall mean ± sd | FPR mean ± sd | AP mean ± sd | p vs best LR per seed | Significant for every seed |
|---|---|---|---|---|---|---|
| distilroberta_ext_d5_d6 (3 seeds) | test_same_source | 99.9 ± 0.2 | 23.2 ± 11.9 | 99.7 ± 0.3 | 7.6e-09, 4.6e-14, 0.37 | no |
| distilroberta_ext_d5_d6 (3 seeds) | test_same_source_bipia_free | 99.7 ± 0.5 | 27.8 ± 16.0 | 99.5 ± 0.6 | 0.0011, 2.6e-08, 0.94 | no |
| distilroberta_ext_d5_d6 (3 seeds) | test_cross_source | 99.6 ± 0.4 | 13.8 ± 6.1 | 99.6 ± 0.2 | 8.7e-13, 6e-12, 0.0034 | yes |
| distilroberta_ext_d5_d6 (3 seeds) | test_cross_source_bipia_free | 100.0 ± 0.0 | 13.3 ± 6.2 | 99.9 ± 0.1 | 0.00017, 0.00017, 0.053 | no |
| distilroberta_ext_d5_d6 (3 seeds) | test_challenge | 98.1 ± 1.5 | 11.1 ± 5.6 | 99.0 ± 0.6 | 7.2e-07, 5.1e-05, 0.16 | no |
| distilroberta_ext_d5_d6 (3 seeds) | test_challenge_bipia_free | 96.3 ± 3.2 | 11.9 ± 14.5 | 98.7 ± 2.0 | 2.8e-10, 4.4e-07, 0.18 | no |
| distilroberta_ext_d5_d6 (3 seeds) | field | 66.7 ± 9.7 | 18.5 ± 2.8 | 74.5 ± 1.0 | 0.0022, 0.071, 0.0078 | no |
| distilroberta_ext_d5 (3 seeds) | test_same_source | 99.6 ± 0.4 | 6.7 ± 4.6 | 99.9 ± 0.0 | 7.3e-28, 5.9e-16, 1.6e-38 | yes |
| distilroberta_ext_d5 (3 seeds) | test_same_source_bipia_free | 99.2 ± 0.8 | 8.0 ± 7.0 | 99.8 ± 0.1 | 1.4e-12, 1.5e-07, 9.7e-23 | yes |
| distilroberta_ext_d5 (3 seeds) | test_cross_source | 98.8 ± 1.5 | 7.8 ± 5.6 | 99.5 ± 0.2 | 7e-25, 1.6e-08, 5.3e-17 | yes |
| distilroberta_ext_d5 (3 seeds) | test_cross_source_bipia_free | 100.0 ± 0.0 | 4.3 ± 4.7 | 99.6 ± 0.6 | 2.1e-09, 0.00017, 1.9e-08 | yes |
| distilroberta_ext_d5 (3 seeds) | test_challenge | 98.8 ± 1.5 | 2.5 ± 1.8 | 99.5 ± 0.7 | 1.2e-14, 1.4e-10, 4.3e-10 | yes |
| distilroberta_ext_d5 (3 seeds) | test_challenge_bipia_free | 98.1 ± 3.2 | 1.6 ± 1.4 | 99.2 ± 1.3 | 5.8e-11, 1.5e-09, 1.5e-09 | yes |
| distilroberta_ext_d5 (3 seeds) | field | 61.8 ± 8.7 | 19.0 ± 3.5 | 73.1 ± 4.2 | 0.33, 0.018, 0.024 | no |

| Configuration | Runs | Primary threshold logit per seed | Validation only threshold logit per seed |
|---|---|---|---|
| distilroberta_ext_d5_d6 | distilroberta_ext_d5_d6_s443, distilroberta_ext_d5_d6_s444, distilroberta_ext_d5_d6_s445 | -9.515, -2.156, -9.299 | -9.515, -2.156, 4.886 |
| distilroberta_ext_d5 | distilroberta_ext_d5_s443, distilroberta_ext_d5_s444, distilroberta_ext_d5_s445 | -4.645, -0.114, -8.332 | -6.816, 5.103, -8.895 |
