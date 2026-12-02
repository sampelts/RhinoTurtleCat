"""Measure sampling effects using ten predeclared node splits and fixed GCN settings."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

from script_gcn import ROOT, write_json, write_csv, plot_history
import numpy as np
import torch
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader, SPLIT_SIZES, VAL_SIZE
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Evaluate_Node_Classification import Evaluate_Node_Classification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=("citeseer", "pubmed"), default=["citeseer"])
    parser.add_argument("--bias-free", action="store_true",
                        help="Use a two-layer width-16 GCN without bias, dropout .5 and first-layer weight decay")
    parser.add_argument("--self-loop-weight", type=float, default=1.0)
    parser.add_argument("--baseline", action="store_true", help="Use the original width-16, dropout-.5 baseline")
    args = parser.parse_args()
    if args.baseline and args.bias_free:
        parser.error("Choose either the original baseline or the bias-free model")
    if not np.isfinite(args.self_loop_weight) or args.self_loop_weight <= 0:
        parser.error("self-loop weight must be finite and positive")
    if args.output is None:
        study_name = ("baseline_resampling_v1" if args.baseline else "selfloop_resampling_v1" if args.self_loop_weight != 1 else
                      "bias_free_resampling_v1" if args.bias_free else "resampling_v1")
        args.output = ROOT / "result/stage_5_result" / study_name
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.sparse.check_sparse_tensor_invariants.enable()
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    plan = {"datasets": {
        "citeseer": {"hidden_sizes": [32], "dropout": 0.5},
        "pubmed": {"hidden_sizes": [16], "dropout": 0.0}},
        "random_split_seeds": list(range(10)), "control_split_seed": 42,
        "training_seed": 42, "epochs": 200, "learning_rate": 0.01, "weight_decay": 5e-4,
        "weight_decay_scope": "all", "checkpoint_metric": "val_loss",
        "checkpoint_rule": "earliest minimum validation cross-entropy in 200 epochs",
        "architecture_policy": "Original validation-selected architecture fixed before resampling; no new architecture search",
        "split_selection_rule": "minimum checkpoint validation loss among the ten predeclared new splits; seed order breaks ties",
        "reporting_policy": "Report all ten trials, mean, sample SD, standard error, range, and a separately labeled validation-selected split; control seed 42 excluded from new-split aggregate",
        "test_policy": "Freeze all checkpoints and the validation-selected split before scoring any new split's test nodes",
        "reference_accuracy": {"citeseer": 0.679, "pubmed": 0.789},
        "protocol_note": "Professor recommends alternate train/test samples. Previous test results were already viewed; resampled sets can overlap them. These are follow-up experiments, not untouched holdouts.",
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__}}
    plan["datasets"] = {name: variant for name, variant in plan["datasets"].items() if name in args.datasets}
    plan["self_loop_weight"] = args.self_loop_weight
    plan["baseline"] = args.baseline
    if args.baseline:
        plan["datasets"] = {name: {"hidden_sizes": [16], "dropout": 0.5} for name in args.datasets}
        plan["architecture_policy"] = "Original width-16 dropout-.5 baseline, fixed before scoring this study"
    if args.bias_free:
        plan["datasets"] = {name: {"hidden_sizes": [16], "dropout": 0.5, "bias": False} for name in args.datasets}
        plan["weight_decay_scope"] = "first_layer_weight"
        plan["architecture_policy"] = "Bias-free width-16 GCN with dropout .5 and first-layer-only weight decay; fixed before scoring this study. Checkpoint selection remains minimum validation CE, not the authors' rolling early stopping."
    write_json(args.output / "plan.json", plan)
    for source in (Path(__file__), ROOT / "script/stage_5_script/script_gcn.py",
                   ROOT / "script/stage_5_script/script_citeseer_selfloops.py",
                   ROOT / "local_code/stage_5_code/Method_GCN.py",
                   ROOT / "local_code/stage_5_code/Dataset_Loader_Node_Classification.py",
                   ROOT / "local_code/stage_5_code/Evaluate_Node_Classification.py"):
        target = args.output / "source" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    # Parse each raw graph once; use the existing loader's unchanged sample_split for all trials.
    graphs = {}
    for name, variant in plan["datasets"].items():
        data_dir = ROOT / "data/stage_5_data" / name
        loader = Dataset_Loader(name, "Predeclared resampling study", seed=42)
        loader.dataset_source_folder_path = str(data_dir)
        loaded = loader.load()
        graphs[name] = loaded["graph"]
        graph = graphs[name]
        if args.self_loop_weight != 1:
            from script_citeseer_selfloops import adjacency_for
            graph["utility"]["A"] = adjacency_for(loader, graph, args.self_loop_weight)
        sizes = SPLIT_SIZES[name]
        config = {**variant, "dataset": name, "nodes": len(graph["y"]),
                  "features": int(graph["X"].shape[1]), "classes": graph["classes"].tolist(),
                  "split_sizes_per_class": sizes, "validation_size": VAL_SIZE,
                  "data_sha256": {n: hashlib.sha256((data_dir / n).read_bytes()).hexdigest() for n in ("node", "link")}}
        folder = args.output / name
        folder.mkdir()
        write_json(folder / "dataset_config.json", config)
        validation_rows = []
        for split_seed in [42, *plan["random_split_seeds"]]:
            trial = folder / f"split_{split_seed}"
            trial.mkdir()
            train, val, test = loader.sample_split(graph["y"].numpy(), sizes["train_per_class"],
                sizes["test_per_class"], VAL_SIZE, np.random.RandomState(split_seed))
            splits = {"idx_train": train.tolist(), "idx_val": val.tolist(), "idx_test": test.tolist()}
            if split_seed == 42:
                original = ROOT / f"result/stage_5_result/{name}/study_v1/splits.json"
                assert splits == json.loads(original.read_text())
            write_json(trial / "splits.json", splits)
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            model = Method_GCN(int(graph["X"].shape[1]), len(graph["classes"]),
                               hidden_sizes=variant["hidden_sizes"], dropout=variant["dropout"], bias=variant.get("bias", True))
            A = graph["utility"]["A"].coalesce()
            training = {"X": graph["X"], "A": A, "idx_train": torch.tensor(train),
                        "idx_val": torch.tensor(val), "train_y": graph["y"][train], "val_y": graph["y"][val]}
            fit = model.run(training, epochs=200, learning_rate=0.01, weight_decay=5e-4,
                            weight_decay_scope=plan["weight_decay_scope"])
            with torch.inference_mode():
                logits = model(graph["X"], A)
            evaluator = Evaluate_Node_Classification()
            metrics = {"split_seed": split_seed, "training_seed": 42,
                       "selected_epoch": fit["selected_epoch"],
                       "train": evaluator.evaluate(logits, graph["y"], training["idx_train"]),
                       "validation": evaluator.evaluate(logits, graph["y"], training["idx_val"])}
            write_json(trial / "metrics.json", metrics)
            write_csv(trial / "history.csv", fit["history"])
            torch.save({"model_state_dict": model.state_dict(), "architecture": variant,
                        "input_features": int(graph["X"].shape[1]), "num_classes": len(graph["classes"]),
                        "selected_epoch": fit["selected_epoch"], "split_seed": split_seed,
                        "training_seed": 42}, trial / "best.pt")
            validation_rows.append({"split_seed": split_seed, "selected_epoch": fit["selected_epoch"],
                                    "validation_loss": metrics["validation"]["loss"],
                                    "validation_accuracy": metrics["validation"]["accuracy"]})
            write_csv(folder / "validation_runs.csv", validation_rows)
            print(f"{name} split {split_seed}: selected epoch {fit['selected_epoch']}, validation loss {metrics['validation']['loss']:.6f}, accuracy {metrics['validation']['accuracy']:.2%}", flush=True)
        selected = min(validation_rows[1:], key=lambda r: r["validation_loss"])["split_seed"]
        write_json(folder / "selection.json", {"selected_split_seed": selected,
                   "criterion": plan["split_selection_rule"], "test_evaluation_started": False})
    # Both datasets' full trial lists and validation choices are fixed before test evaluation.
    summary = {}
    for name, variant in plan["datasets"].items():
        graph, folder = graphs[name], args.output / name
        selected = json.loads((folder / "selection.json").read_text())["selected_split_seed"]
        rows = []
        for split_seed in [42, *plan["random_split_seeds"]]:
            trial = folder / f"split_{split_seed}"
            checkpoint = torch.load(trial / "best.pt", weights_only=True)
            model = Method_GCN(checkpoint["input_features"], checkpoint["num_classes"],
                               hidden_sizes=variant["hidden_sizes"], dropout=variant["dropout"], bias=variant.get("bias", True))
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            with torch.inference_mode():
                logits = model(graph["X"], graph["utility"]["A"].coalesce())
            splits = json.loads((trial / "splits.json").read_text())
            test = torch.tensor(splits["idx_test"])
            metrics = json.loads((trial / "metrics.json").read_text())
            metrics["test"] = Evaluate_Node_Classification().evaluate(logits, graph["y"], test)
            write_json(trial / "metrics.json", metrics)
            write_csv(trial / "test_predictions.csv", [
                {"node_index": i, "node_id": int(graph["utility"]["reverse_idx"][i]),
                 "true_class": int(graph["y"][i]), "predicted_class": int(logits[i].argmax())}
                for i in test.tolist()])
            row = {"split_seed": split_seed, "control": split_seed == 42,
                   "selected_by_validation": split_seed == selected, "selected_epoch": metrics["selected_epoch"],
                   "validation_loss": metrics["validation"]["loss"],
                   **{f"test_{k}": metrics["test"][k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}}
            rows.append(row)
            if split_seed in (42, selected):
                with (trial / "history.csv").open() as stream:
                    history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
                plot_history(trial / "learning_curves.png", history, metrics["selected_epoch"],
                             f"{name.capitalize()} GCN: split seed {split_seed}")
        write_csv(folder / "comparison.csv", rows)
        accuracies = np.array([r["test_accuracy"] for r in rows[1:]])
        summary[name] = {"architecture": variant, "control_accuracy": rows[0]["test_accuracy"],
                         "new_split_mean_accuracy": float(accuracies.mean()),
                         "new_split_sample_std": float(accuracies.std(ddof=1)),
                         "new_split_standard_error": float(accuracies.std(ddof=1) / np.sqrt(len(accuracies))),
                         "new_split_min_accuracy": float(accuracies.min()), "new_split_max_accuracy": float(accuracies.max()),
                         "validation_selected_trial": next(r for r in rows if r["selected_by_validation"]),
                         "all_trials": rows}
        write_json(folder / "summary.json", summary[name])
        print(f"{name}: mean {accuracies.mean():.2%}, range {accuracies.min():.2%}–{accuracies.max():.2%}; validation-selected split {selected}", flush=True)
    write_json(args.output / "summary.json", {"datasets": summary, "elapsed_seconds": time.perf_counter() - started,
               "limitation": "One initialization per split; class-balanced course test sets differ from the paper. Original and follow-up test scores were already known; all scheduled split results are included."})
    print(f"Saved resampling study to {args.output}", flush=True)


if __name__ == "__main__":
    main()
