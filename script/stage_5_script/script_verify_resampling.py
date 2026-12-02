"""Verify saved random-split studies, aggregate statistics and every restored model."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader, SPLIT_SIZES, VAL_SIZE
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Evaluate_Node_Classification import Evaluate_Node_Classification


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    plan = read(args.study / "plan.json")
    torch.set_num_threads(1)
    checked = 0
    for name, variant in plan["datasets"].items():
        folder = args.study / name
        config = read(folder / "dataset_config.json")
        loader = Dataset_Loader(name, seed=42)
        data_dir = ROOT / "data/stage_5_data" / name
        loader.dataset_source_folder_path = str(data_dir)
        for n, sha in config["data_sha256"].items():
            assert hashlib.sha256((data_dir / n).read_bytes()).hexdigest() == sha
        graph = loader.load()["graph"]
        if plan.get("self_loop_weight", 1) != 1:
            from script_citeseer_selfloops import adjacency_for
            graph["utility"]["A"] = adjacency_for(loader, graph, plan["self_loop_weight"])
            neighbors = [set() for _ in range(len(graph["y"]))]
            for a, b in graph["edge"]:
                if a != b:
                    neighbors[int(a)].add(int(b))
                    neighbors[int(b)].add(int(a))
            A = graph["utility"]["A"].coalesce()
            row, col = A.indices()
            actual_diagonal = torch.zeros(len(neighbors))
            actual_diagonal[row[row == col]] = A.values()[row == col]
            weight = plan["self_loop_weight"]
            expected_diagonal = torch.tensor([weight / (weight + len(n)) for n in neighbors])
            torch.testing.assert_close(actual_diagonal, expected_diagonal)
        sizes = SPLIT_SIZES[name]
        summary = read(folder / "summary.json")
        stats = []
        for seed in [42, *plan["random_split_seeds"]]:
            trial = folder / f"split_{seed}"
            splits = read(trial / "splits.json")
            expected = loader.sample_split(graph["y"].numpy(), sizes["train_per_class"],
                sizes["test_per_class"], VAL_SIZE, np.random.RandomState(seed))
            assert splits == dict(zip(("idx_train", "idx_val", "idx_test"), (x.tolist() for x in expected)))
            sets = [set(splits[k]) for k in ("idx_train", "idx_val", "idx_test")]
            assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
            for split, count in (("train", sizes["train_per_class"]), ("test", sizes["test_per_class"])):
                assert torch.bincount(graph["y"][splits[f"idx_{split}"]]).tolist() == [count] * len(graph["classes"])
            metrics = read(trial / "metrics.json")
            with (trial / "history.csv").open() as stream:
                best = min(csv.DictReader(stream), key=lambda row: float(row["val_loss"]))
            assert int(best["epoch"]) == metrics["selected_epoch"]
            checkpoint = torch.load(trial / "best.pt", weights_only=True)
            assert checkpoint["split_seed"] == seed and checkpoint["training_seed"] == 42
            model = Method_GCN(checkpoint["input_features"], checkpoint["num_classes"],
                               hidden_sizes=variant["hidden_sizes"], dropout=variant["dropout"], bias=variant.get("bias", True))
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            with torch.inference_mode():
                logits = model(graph["X"], graph["utility"]["A"].coalesce())
            for split, key in (("train", "train"), ("val", "validation"), ("test", "test")):
                actual = Evaluate_Node_Classification().evaluate(logits, graph["y"], torch.tensor(splits[f"idx_{split}"]))
                assert actual == metrics[key]
            with (trial / "test_predictions.csv").open() as stream:
                predictions = list(csv.DictReader(stream))
            idx = [int(row["node_index"]) for row in predictions]
            truth = [int(row["true_class"]) for row in predictions]
            pred = [int(row["predicted_class"]) for row in predictions]
            assert idx == splits["idx_test"]
            assert truth == graph["y"][idx].tolist() and pred == logits[idx].argmax(1).tolist()
            assert accuracy_score(truth, pred) == metrics["test"]["accuracy"]
            assert abs(f1_score(truth, pred, average="macro") - metrics["test"]["macro_f1"]) < 1e-12
            if seed == 42:
                original = ROOT / f"result/stage_5_result/{name}/study_v1"
                assert splits == read(original / "splits.json")
                original_name = read(original / "selection.json")["selected_configuration"]
                if plan.get("baseline"):
                    original_name = "baseline"
                old = read(original / original_name / "metrics.json")
                if variant.get("bias", True) and plan.get("self_loop_weight", 1) == 1:
                    assert old["selected_epoch"] == metrics["selected_epoch"]
                    assert old["test"]["accuracy"] == metrics["test"]["accuracy"]
            else:
                stats.append((seed, metrics["validation"]["loss"], metrics["test"]["accuracy"]))
            checked += 1
        accuracies = np.array([s[2] for s in stats])
        assert summary["new_split_mean_accuracy"] == float(accuracies.mean())
        assert summary["new_split_sample_std"] == float(accuracies.std(ddof=1))
        assert summary["new_split_standard_error"] == float(accuracies.std(ddof=1) / np.sqrt(len(accuracies)))
        selected = min(stats, key=lambda s: s[1])[0]
        assert read(folder / "selection.json")["selected_split_seed"] == selected
        assert summary["validation_selected_trial"]["split_seed"] == selected
        print(f"{name}: verified all splits, class counts, checkpoints, predictions, original control and aggregate statistics", flush=True)
    print(f"Verified {checked} trials; every predeclared split is included.")


if __name__ == "__main__":
    main()
