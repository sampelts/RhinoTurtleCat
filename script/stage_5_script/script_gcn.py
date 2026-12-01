"""Run a fixed GCN baseline and three one-factor ablations on a citation graph.

--study picks which setting the three ablations change (the baseline is the same in every study):
    architecture   width 32, three layers, no dropout (default)
    learning_rate  Adam learning rate 0.001, 0.005, 0.05 instead of 0.01
    weight_decay   weight decay 0, 5e-5, 5e-3 instead of 5e-4
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
import torch

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Evaluate_Node_Classification import Evaluate_Node_Classification


# every study compares the same baseline with three one-factor changes
BASELINE = {"name": "baseline", "hidden_sizes": [16], "dropout": 0.5, "learning_rate": 0.01, "weight_decay": 5e-4}
STUDIES = {
    "architecture": [
        {},
        {"name": "width32", "hidden_sizes": [32]},
        {"name": "depth3", "hidden_sizes": [16, 16]},
        {"name": "no_dropout", "dropout": 0.0},
    ],
    "learning_rate": [
        {},
        {"name": "lr_0.001", "learning_rate": 0.001},
        {"name": "lr_0.005", "learning_rate": 0.005},
        {"name": "lr_0.05", "learning_rate": 0.05},
    ],
    "weight_decay": [
        {},
        {"name": "wd_0", "weight_decay": 0.0},
        {"name": "wd_5e-5", "weight_decay": 5e-5},
        {"name": "wd_5e-3", "weight_decay": 5e-3},
    ],
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_history(path, history, selected_epoch, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, metric in zip(axes, ("loss", "accuracy")):
        for split, label in (("train", "Training"), ("val", "Validation")):
            axis.plot([r["epoch"] for r in history], [r[f"{split}_{metric}"] for r in history], label=label)
        axis.axvline(selected_epoch, color="gray", linestyle="--", label="Selected epoch")
        axis.set(xlabel="Training epoch", ylabel="Cross-entropy loss" if metric == "loss" else "Accuracy")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cora", "citeseer", "pubmed"), default="cora")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study", choices=sorted(STUDIES), default="architecture")
    args = parser.parse_args()
    if args.output is None:
        name = "study_v1" if args.study == "architecture" else f"study_{args.study}"
        args.output = ROOT / "result/stage_5_result" / args.dataset / name
    if args.data_dir is None:
        args.data_dir = ROOT / "data/stage_5_data" / args.dataset
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.output.exists():
        parser.error("Output already exists; choose a fresh directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    loader = Dataset_Loader(args.dataset, f"{args.dataset} citation graph", seed=args.seed)
    loader.dataset_source_folder_path = str(args.data_dir.resolve())
    loaded = loader.load()
    graph, splits = loaded["graph"], loaded["train_test_val"]
    X, y, A = graph["X"], graph["y"], graph["utility"]["A"].coalesce()
    args.output.mkdir(parents=True)
    # Freeze the complete comparison plan before running any experiment.
    variants = [{**BASELINE, **change} for change in STUDIES[args.study]]
    config = {"dataset": args.dataset, "study": args.study, "epochs": args.epochs, "split_seed": args.seed,
              "training_seed": args.seed, "device": "cpu", "threads": 1,
              "optimizer": "Adam", "learning_rate": BASELINE["learning_rate"], "weight_decay": BASELINE["weight_decay"],
              "weight_decay_scope": "all parameters", "initialization": "Xavier uniform weights; zero bias",
              "selection_rule": "minimum validation cross-entropy; earliest epoch on tie; plan order on configuration tie",
              "protocol": "transductive: all features and edges visible; optimization uses training labels only",
              "preprocessing": "unchanged team loader: row-normalized features, binary undirected edges, one self-loop, symmetric degree normalization",
              "variants": variants, "classes": graph["classes"].tolist(),
              "nodes": len(y), "input_features": X.shape[1], "normalized_adjacency_nnz": A._nnz(),
              "split_sizes": {k: len(v) for k, v in splits.items()},
              "data_sha256": {name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest() for name in ("node", "link")},
              "versions": {"python": platform.python_version(), "torch": torch.__version__,
                           "numpy": np.__version__, "scipy": scipy.__version__,
                           "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__}}
    write_json(args.output / "study_config.json", config)
    write_json(args.output / "splits.json", {k: v.tolist() for k, v in splits.items()})
    # Snapshot exactly the implementation used for the saved measurements.
    for source in (Path(__file__), ROOT / "local_code/stage_5_code/Method_GCN.py",
                   ROOT / "local_code/stage_5_code/Evaluate_Node_Classification.py",
                   ROOT / "local_code/stage_5_code/Dataset_Loader_Node_Classification.py"):
        target = args.output / "source" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    training = {"X": X, "A": A, "idx_train": splits["idx_train"], "idx_val": splits["idx_val"],
                "train_y": y[splits["idx_train"]], "val_y": y[splits["idx_val"]]}
    fitted = []
    evaluator = Evaluate_Node_Classification()
    for variant in variants:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        folder = args.output / variant["name"]
        folder.mkdir()
        model = Method_GCN(int(X.shape[1]), len(graph["classes"]),
                           hidden_sizes=variant["hidden_sizes"], dropout=variant["dropout"])
        run_started = time.perf_counter()
        fit = model.run(training, epochs=args.epochs, learning_rate=variant["learning_rate"],
                        weight_decay=variant["weight_decay"])
        fit_seconds = time.perf_counter() - run_started
        with torch.inference_mode():
            logits = model(X, A)
        metrics = {"name": variant["name"], "parameter_count": sum(p.numel() for p in model.parameters()),
                   "selected_epoch": fit["selected_epoch"], "training_seconds": fit_seconds,
                   "train": evaluator.evaluate(logits, y, splits["idx_train"]),
                   "validation": evaluator.evaluate(logits, y, splits["idx_val"])}
        torch.save({"model_state_dict": model.state_dict(), "architecture": variant,
                    "input_features": int(X.shape[1]), "num_classes": len(graph["classes"]),
                    "selected_epoch": fit["selected_epoch"]}, folder / "best.pt")
        write_json(folder / "metrics.json", metrics)
        write_csv(folder / "history.csv", fit["history"])
        plot_history(folder / "learning_curves.png", fit["history"], fit["selected_epoch"], f"{args.dataset.capitalize()} GCN: {variant['name']}")
        fitted.append((variant, folder, model, metrics))
        print(f"{variant['name']}: epoch {fit['selected_epoch']}, val loss {metrics['validation']['loss']:.6f}, val accuracy {metrics['validation']['accuracy']:.2%}", flush=True)

    winner = min(fitted, key=lambda item: item[3]["validation"]["loss"])[0]["name"]
    write_json(args.output / "selection.json", {"selected_configuration": winner,
               "criterion": config["selection_rule"], "test_evaluation_started": False})
    # The whole plan, all checkpoints and the winner are fixed before test scoring.
    rows = []
    for variant, folder, model, metrics in fitted:
        with torch.inference_mode():
            logits, embeddings = model(X, A, return_embeddings=True)
        metrics["test"] = evaluator.evaluate(logits, y, splits["idx_test"])
        write_json(folder / "metrics.json", metrics)
        reverse = graph["utility"]["reverse_idx"]
        write_csv(folder / "test_predictions.csv", [
            {"node_index": i, "node_id": int(reverse[i]), "true_class": int(y[i]),
             "predicted_class": int(logits[i].argmax())} for i in splits["idx_test"].tolist()])
        np.save(folder / "node_embeddings.npy", embeddings.numpy())
        rows.append({"configuration": variant["name"], "selected_by_validation": variant["name"] == winner,
                     "parameters": metrics["parameter_count"], "selected_epoch": metrics["selected_epoch"],
                     "validation_loss": metrics["validation"]["loss"],
                     "validation_accuracy": metrics["validation"]["accuracy"],
                     **{f"test_{k}": metrics["test"][k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}})
    write_csv(args.output / "comparison.csv", rows)
    write_json(args.output / "summary.json", {"selected_configuration": winner, "results": rows,
               "elapsed_seconds": time.perf_counter() - started,
               "limitation": "Single split and initialization seed; no uncertainty estimate. Test scores are descriptive, not used to tune."})
    print(json.dumps(rows, indent=2), flush=True)
    print(f"Saved to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
