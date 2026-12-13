# Data pipeline

Run from the repository root. Each step writes into `data/` and records hashes in `data/manifest.json`. External files are third party content, so they are read with an isolated interpreter (`-I`).

| Step | Command | Output |
|---|---|---|
| Rebuild the five-variant splits | `.venv/bin/python pipeline/construction/build_dataset.py --output /tmp/rebuilt` | Byte-identical copies of the released splits. See `construction/README.md`. |
| Download external data | `.venv/bin/python -I pipeline/external/fetch.py` | `data/external/raw/` and `data/external/sources.json` (revisions, SHA-256, licenses) |
| Convert external data | `.venv/bin/python -I pipeline/external/convert_injecagent.py`, then `convert_deepset.py` and `convert_notinject.py` | `data/external/*_train.jsonl` and `*_dev.jsonl` |
| Record external hashes | `.venv/bin/python -I pipeline/external/manifest.py` | `external` section of the manifest |
| D5 augmentation | `.venv/bin/python pipeline/augment_d5.py` | `data/augmented/d5_train.jsonl` |
| Field test data | `.venv/bin/python -I pipeline/field/validate.py --input collected.csv`, then add `--freeze` | `data/field/field_test.jsonl` and the `field` section of the manifest |

## How each dataset is used

| Data | Training | Model selection and thresholds | Final evaluation |
|---|---|---|---|
| Original train | yes | no | no |
| Original validation | no | yes | no |
| Original test splits | no | no | yes |
| InjecAgent train part | D2 | no | no |
| InjecAgent dev part | no | yes | no |
| deepset, NotInject | no | no | reported separately |
| D5 copies | D5 | no | no |
| Field data | no | no | yes, once per model after freezing |

InjecAgent is split by user case and by attacker instruction, so development rows share neither a tool response format nor an attack text with training rows. deepset and NotInject label requests addressed to an assistant as benign, while this project labels such instructions inside external text as injections. They are therefore kept out of training and selection, and no control experiment trains on them. Their results are reported only to discuss the difference in definitions.

`scripts/evaluate.py --validate-data` checks every recorded hash and the group separation between splits.
