"""Plot CiteSeer's ten fixed node-sampling trials and the qualifying trial curves."""

import csv
import json
from script_gcn import ROOT, plot_history
import matplotlib.pyplot as plt


def main():
    study = ROOT / "result/stage_5_result/baseline_resampling_v1/citeseer"
    summary = json.loads((study / "summary.json").read_text())
    rows = [r for r in summary["all_trials"] if not r["control"]]
    fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
    ax.axhspan(67.4, 68.4, alpha=0.12, color="#278454", label="Quoted reference interval")
    ax.axhline(67.9, color="#278454", linestyle="--", linewidth=1, label="Reference mean: 67.9%")
    ax.plot([r["split_seed"] for r in rows], [100*r["test_accuracy"] for r in rows],
            "o-", color="#28639b", linewidth=1.2, label="All ten sampling trials")
    ax.axhline(100*summary["new_split_mean_accuracy"], color="#666666", linestyle=":",
               label=f"Trial mean: {100*summary['new_split_mean_accuracy']:.2f}%")
    for r in rows:
        score = 100*r["test_accuracy"]
        if 67.4 <= score <= 68.4:
            ax.scatter(r["split_seed"], score, color="#278454", zorder=5)
            ax.annotate(f"{score:.2f}%", (r["split_seed"], score), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=8)
            trial = study / f"split_{r['split_seed']}"
            with (trial / "history.csv").open() as stream:
                history = [{k: float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
            plot_history(trial / "learning_curves.png", history, r["selected_epoch"],
                         f"CiteSeer baseline: split {r['split_seed']} (single sampling trial)")
    ax.set(title="CiteSeer baseline: effect of node sampling", xlabel="Predeclared split seed",
           ylabel="Test accuracy (%)", xticks=list(range(10)))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7, loc="lower left")
    output = ROOT / "report/stage_5_figures"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        path = output / f"citeseer_sampling_trials.{extension}"
        fig.savefig(path, dpi=250)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
