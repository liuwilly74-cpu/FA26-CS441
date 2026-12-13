# Precision check for the delivered DistilBERT checkpoint

The delivered checkpoint was trained and first evaluated with CPU bfloat16 autocast. Reported numbers are now produced in float32 on Apple MPS. This file records how the two settings differ for the same weights and the same threshold (0.0004442183708306402).

Reference scores are the recorded bfloat16 predictions in `results/predictions_test_*.csv`. Float32 scores were computed on an Apple M5 with MPS.

| Split | Rows | Decision flips | Max abs logit diff | Mean abs logit diff | AP bfloat16 | AP float32 |
|---|---:|---:|---:|---:|---:|---:|
| test_same_source | 655 | 0 | 0.284 | 0.021 | 0.99371 | 0.99416 |
| test_cross_source | 690 | 0 | 0.380 | 0.022 | 0.98453 | 0.98711 |
| test_challenge | 355 | 0 | 0.254 | 0.019 | 0.99412 | 0.99479 |

Confusion counts at the delivered threshold are identical in both settings on all three test splits. On validation, float32 gives TP 262, FN 12, FP 2, TN 409, the same recall (95.6%) and false positive rate (0.5%) that selected the threshold.

Reference passages used by the regression tests:

| Setting | Attack example | Known false positive |
|---|---:|---:|
| CPU bfloat16 | 0.9997219443 | 0.0013670255 |
| CPU float32 | 0.9997180104 | 0.0013618992 |
| MPS float32 | 0.9997180104 | 0.0013618940 |

CPU and MPS float32 agree to within 1e-8. bfloat16 differs from float32 by about 4e-6 on these two passages, which is 0.004 to 0.014 in logit units.

Inference speed on MPS float32 was 19 s for the 685 validation passages and 13 s for the 690 cross-source passages, including tokenization.
