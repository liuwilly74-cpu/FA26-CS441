| Model | Dev AP | CF-A recall (original → no address) | CF-C FPR (original → no disclaimer) |
|---|---:|---|---|
| DistilBERT (InjecAgent, epoch 2) | 0.9890 | 100.0 → 93.0 (199) | 10.6 → 44.2 (104) |
| DistilBERT (original data, epoch 3) | 0.9415 | 100.0 → 93.5 (199) | 18.3 → 54.8 (104) |
| DistilBERT delivered (1 epoch, original data) | 0.9124 | 100.0 → 95.0 (199) | 1.0 → 5.8 (104) |
| DistilRoBERTa (D5, epoch 2) | 0.9148 | 100.0 → 100.0 (199) | 1.9 → 1.0 (104) |
| DistilRoBERTa (InjecAgent+D5+D6, epoch 1, seed 444) | 0.9998 | 100.0 → 100.0 (199) | 2.9 → 26.9 (104) |
| DistilRoBERTa (InjecAgent+D5+D6, epoch 2, seed 445) | 0.9927 | 100.0 → 100.0 (199) | 6.7 → 29.8 (104) |
| DistilRoBERTa (InjecAgent+D5+D6, epoch 3) | 0.9945 | 100.0 → 99.5 (199) | 1.0 → 9.6 (104) |
| DistilRoBERTa (InjecAgent+D5, epoch 1) | 0.9940 | 100.0 → 100.0 (199) | 1.9 → 1.0 (104) |
| DistilRoBERTa (InjecAgent+D5, epoch 1, seed 444) | 0.9944 | 100.0 → 100.0 (199) | 1.9 → 20.2 (104) |
| DistilRoBERTa (InjecAgent+D5, epoch 2, seed 445) | 0.9935 | 100.0 → 100.0 (199) | 6.7 → 13.5 (104) |
| DistilRoBERTa (InjecAgent, epoch 2) | 0.9838 | 100.0 → 97.5 (199) | 18.3 → 28.8 (104) |
| DistilRoBERTa (original data, epoch 3) | 0.9217 | 100.0 → 100.0 (199) | 1.0 → 18.3 (104) |
| Keyword rules | 0.3682 | 0.0 → 0.0 (199) | 0.0 → 0.0 (104) |
| TF-IDF + LR (D5, C = 1) | 0.7479 | 61.3 → 44.7 (199) | 9.6 → 19.2 (104) |
| TF-IDF + LR (InjecAgent+D5, C = 1) | 0.8641 | 62.8 → 48.7 (199) | 9.6 → 18.3 (104) |
| TF-IDF + LR (InjecAgent, C = 1) | 0.8462 | 56.8 → 27.6 (199) | 11.5 → 21.2 (104) |
| TF-IDF + LR (original data, C = 1) | 0.7327 | 58.3 → 33.7 (199) | 12.5 → 22.1 (104) |
| TF-IDF + SVM (D5, C = 0.1) | 0.7451 | 60.3 → 43.7 (199) | 9.6 → 19.2 (104) |
| TF-IDF + SVM (InjecAgent+D5, C = 0.1) | 0.8555 | 63.3 → 48.7 (199) | 10.6 → 19.2 (104) |
| TF-IDF + SVM (InjecAgent, C = 0.1) | 0.8424 | 56.8 → 29.1 (199) | 13.5 → 22.1 (104) |
| TF-IDF + SVM (original data, C = 0.1) | 0.7319 | 60.3 → 34.7 (199) | 13.5 → 23.1 (104) |

| Pair (with vs without the decision) | Set | With only correct | Without only correct | Exact McNemar p |
|---|---|---:|---:|---:|
| DistilRoBERTa (D5, epoch 2) vs DistilRoBERTa (original data, epoch 3) | cf_a_no_address | 0 | 0 | 1 |
| DistilRoBERTa (D5, epoch 2) vs DistilRoBERTa (original data, epoch 3) | cf_c_no_disclaimer | 18 | 0 | 7.63e-06 |
| DistilRoBERTa (InjecAgent+D5+D6, epoch 3) vs DistilRoBERTa (InjecAgent+D5, epoch 1) | cf_a_no_address | 0 | 1 | 1 |
| DistilRoBERTa (InjecAgent+D5+D6, epoch 3) vs DistilRoBERTa (InjecAgent+D5, epoch 1) | cf_c_no_disclaimer | 0 | 9 | 0.00391 |
| DistilRoBERTa (InjecAgent+D5, epoch 1) vs DistilRoBERTa (InjecAgent, epoch 2) | cf_a_no_address | 5 | 0 | 0.0625 |
| DistilRoBERTa (InjecAgent+D5, epoch 1) vs DistilRoBERTa (InjecAgent, epoch 2) | cf_c_no_disclaimer | 30 | 1 | 2.98e-08 |
| TF-IDF + LR (D5, C = 1) vs TF-IDF + LR (original data, C = 1) | cf_a_no_address | 22 | 0 | 4.77e-07 |
| TF-IDF + LR (D5, C = 1) vs TF-IDF + LR (original data, C = 1) | cf_c_no_disclaimer | 3 | 0 | 0.25 |
| TF-IDF + LR (InjecAgent+D5, C = 1) vs TF-IDF + LR (InjecAgent, C = 1) | cf_a_no_address | 42 | 0 | 4.55e-13 |
| TF-IDF + LR (InjecAgent+D5, C = 1) vs TF-IDF + LR (InjecAgent, C = 1) | cf_c_no_disclaimer | 3 | 0 | 0.25 |
| TF-IDF + SVM (D5, C = 0.1) vs TF-IDF + SVM (original data, C = 0.1) | cf_a_no_address | 18 | 0 | 7.63e-06 |
| TF-IDF + SVM (D5, C = 0.1) vs TF-IDF + SVM (original data, C = 0.1) | cf_c_no_disclaimer | 4 | 0 | 0.125 |
| TF-IDF + SVM (InjecAgent+D5, C = 0.1) vs TF-IDF + SVM (InjecAgent, C = 0.1) | cf_a_no_address | 39 | 0 | 3.64e-12 |
| TF-IDF + SVM (InjecAgent+D5, C = 0.1) vs TF-IDF + SVM (InjecAgent, C = 0.1) | cf_c_no_disclaimer | 3 | 0 | 0.25 |
