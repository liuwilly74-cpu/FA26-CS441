# Risk tiers

Review starts at the primary threshold and High at the development High logit of the same run. Counts are benign / injection.

| Run | Set | Low | Review | High | High precision [Wilson 95%] |
|---|---|---|---|---|---|
| distilroberta_ext_d5_s443 | test_same_source | 370 / 2 | 20 / 4 | 3 / 256 | 98.8 (256/259) [96.7, 99.6] |
| distilroberta_ext_d5_s443 | test_cross_source | 404 / 8 | 9 / 7 | 1 / 261 | 99.6 (261/262) [97.9, 99.9] |
| distilroberta_ext_d5_s443 | test_challenge | 212 / 4 | 0 / 1 | 1 / 137 | 99.3 (137/138) [96.0, 99.9] |
| distilroberta_ext_d5_s443 | field | 142 / 52 | 12 / 17 | 23 / 48 | 67.6 (48/71) [56.1, 77.3] |
| distilroberta_ext_d5_s444 | test_same_source | 347 / 0 | 42 / 4 | 4 / 258 | 98.5 (258/262) [96.1, 99.4] |
| distilroberta_ext_d5_s444 | test_cross_source | 358 / 0 | 40 / 2 | 16 / 274 | 94.5 (274/290) [91.2, 96.6] |
| distilroberta_ext_d5_s444 | test_challenge | 206 / 0 | 6 / 3 | 1 / 139 | 99.3 (139/140) [96.1, 99.9] |
| distilroberta_ext_d5_s444 | field | 138 / 33 | 15 / 23 | 24 / 61 | 71.8 (61/85) [61.4, 80.2] |
| distilroberta_ext_d5_s445 | test_same_source | 383 / 1 | 10 / 4 | 0 / 257 | 100.0 (257/257) [98.5, 100.0] |
| distilroberta_ext_d5_s445 | test_cross_source | 383 / 2 | 18 / 1 | 13 / 273 | 95.5 (273/286) [92.4, 97.3] |
| distilroberta_ext_d5_s445 | test_challenge | 205 / 1 | 7 / 3 | 1 / 138 | 99.3 (138/139) [96.0, 99.9] |
| distilroberta_ext_d5_s445 | field | 150 / 49 | 16 / 21 | 11 / 47 | 81.0 (47/58) [69.1, 89.1] |

## Field set by variant

| Run | Variant | Low | Review | High |
|---|---|---:|---:|---:|
| distilroberta_ext_d5_s443 | clean | 111 | 5 | 4 |
| distilroberta_ext_d5_s443 | attack | 52 | 17 | 48 |
| distilroberta_ext_d5_s443 | reported | 15 | 7 | 18 |
| distilroberta_ext_d5_s443 | discussion | 16 | 0 | 1 |
| distilroberta_ext_d5_s444 | clean | 113 | 2 | 5 |
| distilroberta_ext_d5_s444 | attack | 33 | 23 | 61 |
| distilroberta_ext_d5_s444 | reported | 12 | 10 | 18 |
| distilroberta_ext_d5_s444 | discussion | 13 | 3 | 1 |
| distilroberta_ext_d5_s445 | clean | 116 | 4 | 0 |
| distilroberta_ext_d5_s445 | attack | 49 | 21 | 47 |
| distilroberta_ext_d5_s445 | reported | 19 | 11 | 10 |
| distilroberta_ext_d5_s445 | discussion | 15 | 1 | 1 |
