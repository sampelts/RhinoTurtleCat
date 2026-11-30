"""Restore a saved study and verify splits, selected checkpoints and predictions."""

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
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Evaluate_Node_Classification import Evaluate_Node_Classification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    config = json.loads((args.study / "study_config.json").read_text())
    data_dir = args.data_dir or ROOT / "data/stage_5_data" / config["dataset"]
    for name, checksum in config["data_sha256"].items():
        assert hashlib.sha256((data_dir / name).read_bytes()).hexdigest() == checksum
    torch.set_num_threads(1)
    loader = Dataset_Loader(config["dataset"], seed=config["split_seed"])
    loader.dataset_source_folder_path = str(data_dir)
    loaded = loader.load()
    graph, splits = loaded["graph"], loaded["train_test_val"]
    assert json.loads((args.study / "splits.json").read_text()) == {k: v.tolist() for k, v in splits.items()}
    validation_losses = {}
    for variant in config["variants"]:
        folder = args.study / variant["name"]
        saved = json.loads((folder / "metrics.json").read_text())
        with (folder / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        best = min(history, key=lambda row: float(row["val_loss"]))
        assert int(best["epoch"]) == saved["selected_epoch"]
        checkpoint = torch.load(folder / "best.pt", weights_only=True)
        model = Method_GCN(checkpoint["input_features"], checkpoint["num_classes"],
                           hidden_sizes=variant["hidden_sizes"], dropout=variant["dropout"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        with torch.inference_mode():
            logits, embedding = model(graph["X"], graph["utility"]["A"].coalesce(), return_embeddings=True)
        np.testing.assert_array_equal(embedding.numpy(), np.load(folder / "node_embeddings.npy"))
        evaluator = Evaluate_Node_Classification()
        for split, key in (("train", "train"), ("val", "validation"), ("test", "test")):
            actual = evaluator.evaluate(logits, graph["y"], splits[f"idx_{split}"])
            assert actual == saved[key], f"{variant['name']}: {split} metrics differ"
        with (folder / "test_predictions.csv").open() as stream:
            predictions = list(csv.DictReader(stream))
        assert [int(row["node_index"]) for row in predictions] == splits["idx_test"].tolist()
        for row in predictions:
            i = int(row["node_index"])
            assert int(row["node_id"]) == graph["utility"]["reverse_idx"][i]
            assert int(row["true_class"]) == graph["y"][i].item()
            assert int(row["predicted_class"]) == logits[i].argmax().item()
        validation_losses[variant["name"]] = saved["validation"]["loss"]
        print(f"{variant['name']}: verified checkpoint, best epoch, all metrics, predictions and embeddings")
    winner = min(validation_losses, key=validation_losses.get)
    assert winner == json.loads((args.study / "selection.json").read_text())["selected_configuration"]
    assert winner == json.loads((args.study / "summary.json").read_text())["selected_configuration"]
    print(f"Verified {config['dataset']} study; validation-selected configuration: {winner}")


if __name__ == "__main__":
    main()
