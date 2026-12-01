"""Classification metrics for a specified held-out subset of graph nodes."""

import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from local_code.base_class.evaluate import evaluate


class Evaluate_Node_Classification(evaluate):
    def __init__(self):
        super().__init__("Node classification", "Accuracy, precision, recall and F1")

    def evaluate(self, logits, labels, indices):
        values, truth = logits[indices].detach().cpu(), labels[indices].detach().cpu()
        predictions = values.argmax(1)
        classes = list(range(logits.shape[1]))
        result = {"samples": len(indices), "correct": int((predictions == truth).sum()),
                  "loss": torch.nn.functional.cross_entropy(values, truth).item(),
                  "accuracy": float((predictions == truth).double().mean())}
        for average in ("macro", "weighted"):
            precision, recall, f1, _ = precision_recall_fscore_support(
                truth.numpy(), predictions.numpy(), labels=classes, average=average, zero_division=0)
            result.update({f"{average}_precision": float(precision),
                           f"{average}_recall": float(recall), f"{average}_f1": float(f1)})
        p, r, f, support = precision_recall_fscore_support(
            truth.numpy(), predictions.numpy(), labels=classes, zero_division=0)
        result["per_class"] = [{"class_index": c, "precision": float(p[c]), "recall": float(r[c]),
                                 "f1": float(f[c]), "support": int(support[c])} for c in classes]
        result["confusion_matrix"] = confusion_matrix(truth, predictions, labels=classes).tolist()
        return result
