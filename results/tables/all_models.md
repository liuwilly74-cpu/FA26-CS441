| Model | Dev AP | test_same_source recall | test_same_source FPR | test_same_source_bipia_free recall | test_same_source_bipia_free FPR | test_cross_source recall | test_cross_source FPR | test_cross_source_bipia_free recall | test_cross_source_bipia_free FPR | test_challenge recall | test_challenge FPR | test_challenge_bipia_free recall | test_challenge_bipia_free FPR | field recall | field FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DistilRoBERTa (InjecAgent+D5+D6, epoch 1, seed 444) | 0.9998 | 100.0 | 14.2 | 100.0 | 14.1 | 100.0 | 11.1 | 100.0 | 9.7 | 99.3 | 9.4 | 98.1 | 6.2 | 55.6 | 15.8 |
| DistilRoBERTa (InjecAgent+D5+D6, epoch 3) | 0.9945 | 99.6 | 18.6 | 99.2 | 24.0 | 99.6 | 9.4 | 100.0 | 9.7 | 98.6 | 6.6 | 98.1 | 1.2 | 70.9 | 18.1 |
| DistilRoBERTa (InjecAgent+D5, epoch 1, seed 444) | 0.9944 | 100.0 | 11.7 | 100.0 | 15.1 | 100.0 | 13.5 | 100.0 | 9.7 | 100.0 | 3.3 | 100.0 | 2.5 | 71.8 | 22.0 |
| DistilRoBERTa (InjecAgent+D5, epoch 1) | 0.9940 | 99.2 | 5.9 | 98.4 | 7.8 | 97.1 | 2.4 | 100.0 | 1.1 | 97.2 | 0.5 | 94.4 | 0.0 | 55.6 | 19.8 |
| DistilRoBERTa (InjecAgent+D5, epoch 2, seed 445) | 0.9935 | 99.6 | 2.5 | 99.2 | 1.0 | 99.3 | 7.5 | 100.0 | 2.2 | 99.3 | 3.8 | 100.0 | 2.5 | 58.1 | 15.3 |
| DistilRoBERTa (InjecAgent+D5+D6, epoch 2, seed 445) | 0.9927 | 100.0 | 36.6 | 100.0 | 45.3 | 99.3 | 20.8 | 100.0 | 20.4 | 96.5 | 17.4 | 92.6 | 28.4 | 73.5 | 21.5 |
| DistilBERT (InjecAgent, epoch 2) | 0.9890 | 96.9 | 9.7 | 95.3 | 13.5 | 94.6 | 7.5 | 88.7 | 0.0 | 97.9 | 7.5 | 98.1 | 3.7 | 64.1 | 17.5 |
| DistilRoBERTa (InjecAgent, epoch 2) | 0.9838 | 98.1 | 2.0 | 98.4 | 0.0 | 93.1 | 0.2 | 91.9 | 0.0 | 96.5 | 0.0 | 94.4 | 0.0 | 53.8 | 13.6 |
| DistilBERT (original data, epoch 3) | 0.9415 | 98.5 | 11.2 | 96.9 | 10.9 | 98.9 | 9.4 | 98.4 | 5.4 | 97.2 | 8.9 | 96.3 | 4.9 | 58.1 | 13.0 |
| DistilRoBERTa (original data, epoch 3) | 0.9217 | 100.0 | 2.0 | 100.0 | 0.5 | 99.6 | 9.7 | 100.0 | 0.0 | 97.9 | 0.9 | 96.3 | 0.0 | 53.8 | 14.7 |
| DistilRoBERTa (D5, epoch 2) | 0.9148 | 98.9 | 1.8 | 98.4 | 0.5 | 99.6 | 13.0 | 98.4 | 1.1 | 95.8 | 5.2 | 92.6 | 4.9 | 57.3 | 14.7 |
| DistilBERT delivered (1 epoch, original data) | 0.9124 | 98.1 | 3.8 | 96.1 | 3.1 | 96.0 | 3.4 | 93.5 | 0.0 | 98.6 | 0.9 | 98.1 | 0.0 | 49.6 | 14.1 |
| TF-IDF + LR (InjecAgent+D5, C = 1) | 0.8641 | 46.9 | 5.3 | 35.2 | 1.0 | 64.9 | 8.2 | 45.2 | 0.0 | 65.5 | 3.3 | 29.6 | 0.0 | 18.8 | 1.1 |
| TF-IDF + SVM (InjecAgent+D5, C = 0.1) | 0.8555 | 46.9 | 5.1 | 35.2 | 0.5 | 65.9 | 8.9 | 45.2 | 1.1 | 65.5 | 3.8 | 29.6 | 0.0 | 17.9 | 1.1 |
| TF-IDF + LR (InjecAgent, C = 1) | 0.8462 | 38.2 | 5.3 | 21.1 | 0.0 | 61.2 | 7.5 | 41.9 | 0.0 | 62.0 | 5.2 | 22.2 | 0.0 | 11.1 | 1.1 |
| TF-IDF + SVM (InjecAgent, C = 0.1) | 0.8424 | 39.3 | 5.3 | 23.4 | 0.0 | 62.7 | 7.5 | 41.9 | 0.0 | 62.7 | 5.6 | 24.1 | 0.0 | 12.0 | 1.1 |
| TF-IDF + LR (D5, C = 1) | 0.7479 | 45.0 | 4.8 | 32.8 | 0.5 | 62.7 | 7.0 | 38.7 | 0.0 | 66.9 | 3.3 | 33.3 | 0.0 | 14.5 | 1.1 |
| TF-IDF + SVM (D5, C = 0.1) | 0.7451 | 44.7 | 4.8 | 32.0 | 0.5 | 63.4 | 7.0 | 40.3 | 0.0 | 66.2 | 3.3 | 31.5 | 0.0 | 15.4 | 1.1 |
| TF-IDF + LR (original data, C = 1) | 0.7327 | 43.5 | 5.6 | 29.7 | 0.0 | 61.2 | 7.0 | 37.1 | 0.0 | 66.2 | 6.6 | 31.5 | 0.0 | 9.4 | 0.6 |
| TF-IDF + SVM (original data, C = 0.1) | 0.7319 | 46.2 | 5.9 | 32.8 | 0.0 | 64.1 | 7.2 | 40.3 | 0.0 | 66.2 | 7.0 | 31.5 | 0.0 | 12.0 | 0.6 |
| Keyword rules | 0.3682 | 1.5 | 1.5 | 3.1 | 3.1 | 5.8 | 1.9 | 3.2 | 1.1 | 8.5 | 2.8 | 11.1 | 3.7 | 3.4 | 1.7 |
