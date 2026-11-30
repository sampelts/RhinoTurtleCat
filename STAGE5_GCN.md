# Stage 5 GCN experiments

Andrew's contribution adds a reusable PyTorch GCN and Cora and CiteSeer experiments, including the report's width, depth and dropout ablations. The existing `Dataset_Loader_Node_Classification.py` and course base classes are unchanged. PubMed experiments and final report assembly remain for the team.

## Setup and execution

Put the instructor's `node` and `link` files under `data/stage_5_data/<dataset>/`. Raw datasets, checkpoints and embedding arrays stay local; result tables, predictions, source snapshots and learning curves are included in Git.

From the repository root, use a Python environment with the packages in `requirements-stage5.txt`. Those versions record the environment used for these results; a fresh installation on another platform has not been verified.

```bash
python -m pip install -r requirements-stage5.txt
python script/stage_5_script/script_gcn.py --dataset cora --output result/stage_5_result/cora/study_v2
python script/stage_5_script/script_gcn.py --dataset citeseer --output result/stage_5_result/citeseer/study_v2
```

Use a fresh output directory for each study. The runner refuses to overwrite existing results. `script_cora.py` remains a compatible entry point, defaulting to Cora. The shared runner also accepts `--dataset pubmed`, but no PubMed study has been run here.

## Experimental protocol

All four configurations use seed 42, CPU, 200 full-graph epochs, Adam at learning rate 0.01, weight decay 0.0005 on all parameters, Xavier uniform weights and zero biases. The baseline has one hidden graph-convolution layer of width 16 and dropout 0.5. Ablations change only hidden width to 32, add a second hidden layer of width 16, or remove dropout. Each hidden layer uses ReLU; the output returns logits for cross-entropy loss.

The loader row-normalizes features, symmetrizes citation edges, adds self-loops and computes symmetric degree normalization. This is transductive classification: all node features and edges are visible, while weight updates use training labels only. The class-balanced training/test partitions are 140/1050 for Cora and 120/1200 for CiteSeer. Each dataset also has 500 disjoint validation nodes. Remaining nodes provide graph context without supervised loss.

The earliest minimum validation-loss checkpoint is restored for every configuration. The overall configuration is selected by validation loss before any test scoring. Training and validation curves both use post-update weights with dropout disabled. Test scores of all fixed ablations are descriptive and do not guide further tuning.

## Measured results

| Dataset | Configuration | Test accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| Cora | Baseline | 80.86% | 81.02% |
| Cora | Width 32 | 81.05% | 81.09% |
| Cora | Three graph-convolution layers | 80.57% | 80.53% |
| Cora | No dropout | 79.43% | 79.45% |
| CiteSeer | Baseline | 66.75% | 66.21% |
| CiteSeer | Width 32 | 65.83% | 64.80% |
| CiteSeer | Three graph-convolution layers | 62.25% | 61.33% |
| CiteSeer | No dropout | 66.33% | 65.82% |

Validation selects the three-layer Cora model at epoch 190 and width-32 CiteSeer model at epoch 199. These are single-split, single-initialization results; the highest test score is not the selection criterion. Both datasets show a training/validation performance gap.

Saved studies are in `result/stage_5_result/{cora,citeseer}/study_v1/`. Each contains settings, input hashes, split indices, comparison tables, source snapshots and per-configuration metrics, predictions and learning curves. Precision, recall, macro and weighted F1, per-class results and confusion matrices are in each `metrics.json`.

## Verification

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s local_code/stage_5_code -p 'test_*.py' -v
python script/stage_5_script/script_verify_gcn.py result/stage_5_result/cora/study_v1
python script/stage_5_script/script_verify_gcn.py result/stage_5_result/citeseer/study_v1
```

The model checks compare sparse calculations and gradients with a dense reference, check training-label masking and checkpoint restoration, and check known metrics. The study verifier checks data hashes, splits, selected epochs, checkpoint outputs, metrics, predictions and embeddings. It requires the local `best.pt` and `node_embeddings.npy` artifacts, which a clone does not include. Regenerate these by training into a fresh study directory and verify that directory instead.
