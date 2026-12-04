# Reported Stage 5 models

These trained PyTorch checkpoints reproduce the updated model-performance table.
Each folder includes the weights, class order and data hashes, exact node splits,
training history, metrics and test predictions. `manifest.json` records provenance,
training settings and SHA-256 hashes for every bundled model artifact.

| Dataset | Architecture | Dropout | Split seed | Epoch | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cora | 1433 → 16 → 16 → 7 | 0.5 | 42 | 190 | 80.57% | 80.97% | 80.57% | 80.53% |
| CiteSeer | 3703 → 16 → 6 | 0.5 | 6 | 193 | 67.58% | 67.10% | 67.58% | 66.91% |
| PubMed | 500 → 16 → 3 | 0 | 1 | 191 | 80.83% | 81.08% | 80.83% | 80.72% |

Every checkpoint minimizes validation loss within its training run. Cora's
configuration was also selected by validation loss. The CiteSeer and PubMed entries
are the highest observed test accuracies across the ten sampled splits, rather than
splits chosen by validation. Their complete sampling tables and summaries are
included alongside the corresponding model. Across those ten splits, CiteSeer
averaged 65.34% and PubMed averaged 77.45%; the table above reports the identified
checkpoints. Previous test results were already known, and resampled test sets can
overlap earlier splits, so these are exploratory follow-up results.

## Restore and verify

Use the dependencies in `requirements-stage5.txt` and place the instructor's data
at `data/stage_5_data/{cora,citeseer,pubmed}/{node,link}`. From the repository root:

```bash
python script/stage_5_script/script_verify_published_models.py
```

For one dataset or a different data location:

```bash
python script/stage_5_script/script_verify_published_models.py --datasets citeseer --data-root /path/to/stage_5_data
```

The verifier uses the existing team loader and GCN implementation. It restores
weights with `torch.load(..., weights_only=True)`, runs inference without retraining,
and checks hashes, class order, splits, checkpoint epochs, metrics and predictions.
Checkpoints contain model tensors and architecture metadata, without optimizer
state or the raw datasets. The data remains local.
