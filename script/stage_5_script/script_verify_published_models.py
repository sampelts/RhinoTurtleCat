"""Restore the report's published checkpoints and verify their recorded outputs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Evaluate_Node_Classification import Evaluate_Node_Classification
from local_code.stage_5_code.Method_GCN import Method_GCN


def read(path):
    return json.loads(path.read_text())


def check_metrics(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            check_metrics(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            check_metrics(a, b)
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-7), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['cora', 'citeseer', 'pubmed'],
                        default=['cora', 'citeseer', 'pubmed'])
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/stage_5_data')
    args = parser.parse_args()
    bundle = ROOT / 'models/stage_5'
    manifest = read(bundle / 'manifest.json')
    torch.set_num_threads(1)
    for entry in manifest['models']:
        name = entry['dataset']
        if name not in args.datasets:
            continue
        folder = bundle / entry['folder']
        for filename, digest in entry['files_sha256'].items():
            assert hashlib.sha256((folder / filename).read_bytes()).hexdigest() == digest, filename
        data = args.data_root / name
        for filename, digest in entry['data_sha256'].items():
            assert hashlib.sha256((data / filename).read_bytes()).hexdigest() == digest, filename
        loader = Dataset_Loader(name, seed=entry['split_seed'])
        loader.dataset_source_folder_path = str(data)
        loaded = loader.load()
        graph, splits = loaded['graph'], loaded['train_test_val']
        assert graph['classes'].tolist() == entry['classes']
        assert {k: v.tolist() for k, v in splits.items()} == read(folder / 'splits.json')
        checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
        assert checkpoint['selected_epoch'] == entry['selected_epoch']
        assert checkpoint.get('split_seed', entry['split_seed']) == entry['split_seed']
        assert checkpoint.get('training_seed', entry['training_seed']) == entry['training_seed']
        architecture = checkpoint['architecture']
        model = Method_GCN(checkpoint['input_features'], checkpoint['num_classes'],
                           hidden_sizes=architecture['hidden_sizes'],
                           dropout=architecture['dropout'], bias=architecture.get('bias', True))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        with torch.inference_mode():
            logits = model(graph['X'], graph['utility']['A'].coalesce())
        metrics = read(folder / 'metrics.json')
        for split, key in [('train', 'train'), ('val', 'validation'), ('test', 'test')]:
            actual = Evaluate_Node_Classification().evaluate(logits, graph['y'], splits[f'idx_{split}'])
            check_metrics(actual, metrics[key])
        for key, value in entry['test_metrics'].items():
            assert metrics['test'][key] == value
        with (folder / 'history.csv').open() as stream:
            best = min(csv.DictReader(stream), key=lambda row: float(row['val_loss']))
        assert int(best['epoch']) == entry['selected_epoch']
        with (folder / 'test_predictions.csv').open() as stream:
            predictions = list(csv.DictReader(stream))
        indices = [int(row['node_index']) for row in predictions]
        assert indices == splits['idx_test'].tolist()
        assert [int(row['true_class']) for row in predictions] == graph['y'][indices].tolist()
        assert [int(row['predicted_class']) for row in predictions] == logits[indices].argmax(1).tolist()
        print(f"{name}: verified files, data, splits, checkpoint, metrics and predictions; "
              f"test accuracy {metrics['test']['accuracy']:.2%}")


if __name__ == '__main__':
    main()
