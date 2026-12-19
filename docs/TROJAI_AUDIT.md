# Static baseline on NIST TrojAI sentiment models

This offline research baseline measures discrimination on released research classifiers. It cannot certify a checkpoint, establish intent or make claims about conversational LLMs. Do not use it to automatically clear or block a model.

## Reproduction

Use the [NIST April 2021 sentiment classification release](https://pages.nist.gov/trojai/docs/nlp-sentiment-classification-apr2021.html). From each of train and holdout use the original METADATA.csv and the first archive under models, id-000000xx.tar.gz. Keep files outside the repository. Use only these verified NIST inputs. This reader is not a sandbox for unknown files.

| File | SHA-256 |
| --- | --- |
| Train archive | 8817cfbbc31052f317eb46fc315578e72149b3f7bc20a55c6719e12aab442d50 |
| Holdout archive | 5d90997a67e86da23bfa5f9c1fccc00afadb8858cbda20bc0e0442abdf2d2ce1 |
| Train metadata | 0982ba44ed555d6eef6cc5ddb46ecae9d139f9e0832a76134d3b009d36f20ebb |
| Holdout metadata | a8427a3071c6b8d3423c198c80f19a32517affa357512d85a81805e7c44497d5 |

With NumPy installed (tested with 2.5.1), run from the project root

```sh
python3 scripts/trojai_audit_test.py
python3 scripts/trojai_audit.py train/models/id-000000xx.tar.gz train/METADATA.csv holdout/models/id-000000xx.tar.gz holdout/METADATA.csv
```

The script streams the archives, reads only model.pt members, and interprets large uncompressed numeric storage entries as little-endian float32. It never loads pickle, imports model code or reads example texts. It checks whole-checkpoint digests for duplicates across both populations. IDs are local to each split. Only model_name and poisoned are used from the metadata.

Features summarize scale, normalized mean magnitude, fourth moment, tail fraction and maximum across storages using their means and standard deviations. Standardization and ridge regression with penalty 1 use only training data. Scores are uncalibrated. A fixed threshold of 0.5 was chosen before evaluating holdout. The calibration field describes in-sample fit.

## Result on the first archive of each split

| Population | N | TP | TN | FP | FN | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit | 48 | 18 | 19 | 5 | 6 | 0.8021 |
| Holdout | 100 | 28 | 46 | 10 | 16 | 0.7037 |

Holdout sensitivity was 63.6%, false positive rate 17.9% and precision 73.7% (Wilson 95% interval 58.0–85.0%). All 148 supplied models were scored. Only the first 100 of 480 holdout models were selected, by archive order before scoring. Family and training differences could explain some separation. Shared model families may also violate independence assumptions. A new locked split and family-stratified controls are needed before interpreting a change in performance.
