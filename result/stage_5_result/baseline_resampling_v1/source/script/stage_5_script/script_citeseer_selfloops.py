"""Fixed self-loop-weight comparison on the split selected by the resampling study."""

import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

from script_gcn import ROOT, write_json, write_csv, plot_history
import numpy as np
import scipy.sparse as sp
import torch
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Evaluate_Node_Classification import Evaluate_Node_Classification


def adjacency_for(loader, graph, weight):
    n = len(graph["y"])
    edges = graph["edge"]
    adjacency = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    adjacency.data[:] = 1.0
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    normalized = loader.adj_normalize(adjacency + weight * sp.eye(n))
    return loader.sparse_mx_to_torch_sparse_tensor(normalized).coalesce()


def main():
    output = ROOT / "result/stage_5_result/citeseer/selfloops_v1"
    if output.exists():
        raise FileExistsError("Existing study will not be overwritten")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.sparse.check_sparse_tensor_invariants.enable()
    previous = ROOT / "result/stage_5_result/resampling_v1/citeseer"
    split_seed = json.loads((previous / "selection.json").read_text())["selected_split_seed"]
    loader = Dataset_Loader("citeseer", seed=split_seed)
    data_dir = ROOT / "data/stage_5_data/citeseer"
    loader.dataset_source_folder_path = str(data_dir)
    loaded = loader.load()
    graph, splits = loaded["graph"], loaded["train_test_val"]
    saved_splits = {k: v.tolist() for k, v in splits.items()}
    assert saved_splits == json.loads((previous / f"split_{split_seed}/splits.json").read_text())
    torch.testing.assert_close(adjacency_for(loader, graph, 1).to_dense(), graph["utility"]["A"].to_dense())
    output.mkdir(parents=True)
    config = {"split_seed": split_seed, "training_seed": 42, "self_loop_weights": [1, 2, 4, 8],
              "hidden_sizes": [32], "dropout": 0.5, "bias": True, "learning_rate": 0.01,
              "weight_decay": 0.0005, "weight_decay_scope": "all", "epochs": 200,
              "selection_rule": "minimum class-balanced validation cross-entropy, earliest epoch then candidate order on ties",
              "adjacency": "symmetric degree normalization of binary undirected A + lambda I",
              "data_sha256": {n: hashlib.sha256((data_dir / n).read_bytes()).hexdigest() for n in ("node", "link")},
              "limitation": "Follow-up on a split selected by validation; the preceding study already exposed this split's test score. Only the newly validation-selected model is tested."}
    write_json(output / "plan.json", config)
    write_json(output / "splits.json", saved_splits)
    for source in (Path(__file__), ROOT / "local_code/stage_5_code/Method_GCN.py",
                   ROOT / "local_code/stage_5_code/Dataset_Loader_Node_Classification.py",
                   ROOT / "local_code/stage_5_code/Evaluate_Node_Classification.py",
                   ROOT / "script/stage_5_script/script_gcn.py"):
        target = output / "source" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    scores = []
    for weight in config["self_loop_weights"]:
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        A = adjacency_for(loader, graph, weight)
        model = Method_GCN(int(graph["X"].shape[1]), len(graph["classes"]), hidden_sizes=(32,), dropout=0.5)
        training = {"X": graph["X"], "A": A, "idx_train": splits["idx_train"], "idx_val": splits["idx_val"],
                    "train_y": graph["y"][splits["idx_train"]], "val_y": graph["y"][splits["idx_val"]]}
        fit = model.run(training, selection_metric="val_balanced_loss")
        with torch.inference_mode():
            logits = model(graph["X"], A)
        metrics = {"self_loop_weight": weight, "selected_epoch": fit["selected_epoch"],
                   "balanced_validation_loss": Method_GCN.balanced_loss(logits[splits["idx_val"]], training["val_y"]),
                   "validation": Evaluate_Node_Classification().evaluate(logits, graph["y"], splits["idx_val"])}
        folder = output / f"lambda_{weight}"
        folder.mkdir()
        write_csv(folder / "history.csv", fit["history"])
        write_json(folder / "metrics.json", metrics)
        torch.save({"model_state_dict": model.state_dict(), "self_loop_weight": weight,
                    "selected_epoch": fit["selected_epoch"]}, folder / "best.pt")
        scores.append(metrics)
        write_json(output / "validation_scores.json", scores)
        print(f"lambda {weight}: balanced validation loss {metrics['balanced_validation_loss']:.6f}, macro recall {metrics['validation']['macro_recall']:.2%}", flush=True)
    winner = min(scores, key=lambda r: r["balanced_validation_loss"])
    write_json(output / "selection.json", {"self_loop_weight": winner["self_loop_weight"],
               "criterion": config["selection_rule"], "test_evaluation_started": False})
    folder = output / f"lambda_{winner['self_loop_weight']}"
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True)["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        logits = model(graph["X"], adjacency_for(loader, graph, winner["self_loop_weight"]))
    winner["test"] = Evaluate_Node_Classification().evaluate(logits, graph["y"], splits["idx_test"])
    write_json(folder / "metrics.json", winner)
    write_csv(folder / "test_predictions.csv", [{"node_index": i, "node_id": int(graph["utility"]["reverse_idx"][i]),
              "true_class": int(graph["y"][i]), "predicted_class": int(logits[i].argmax())}
              for i in splits["idx_test"].tolist()])
    with (folder / "history.csv").open() as stream:
        history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    plot_history(folder / "learning_curves.png", history, winner["selected_epoch"],
                 f"CiteSeer GCN: self-loop weight {winner['self_loop_weight']}, split {split_seed}")
    write_json(output / "summary.json", winner)
    print(f"Selected lambda {winner['self_loop_weight']}: test accuracy {winner['test']['accuracy']:.2%}", flush=True)


if __name__ == "__main__":
    main()
