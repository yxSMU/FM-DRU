"""Compute run-level metrics before averaging. Plot the paper sweeps."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .experiments import registry


def metrics(y, pred, k):
    c = np.bincount(k * y.astype(int) + pred, minlength=k * k).reshape(k, k)
    tp = c.diagonal()
    actual = c.sum(1)
    predicted = c.sum(0)
    macro = [
        np.mean(tp / np.maximum(predicted, 1)),
        np.mean(tp / actual),
        np.mean(2 * tp / (actual + predicted)),
    ]
    return np.array([tp.sum() / len(y), *macro]) * 100, 100 * c / actual[:, None]


def summarize(task, root, seeds):
    runs = []
    matrices = []
    epochs = set()
    for s in seeds:
        path = root / task.name / f"seed{s}"
        info = json.loads((path / "done.json").read_text())
        epochs.add(json.loads((path / "config.json").read_text())["epochs"])
        with np.load(path / "predictions.npz") as d:
            m, c = metrics(d["y"], d["pred"], len(task.digits))
        if not np.isclose(m[0], 100 * info["final"]):
            raise ValueError(path)
        runs.append([*m, 100 * info["peak"]])
        matrices.append(c)
    if len(epochs) != 1:
        raise ValueError("Mixed epoch counts")
    sd = np.std(runs, axis=0, ddof=1) if len(runs) > 1 else np.full(5, np.nan)
    return np.mean(runs, axis=0), sd, np.mean(matrices, axis=0), epochs.pop()


def plot(suite, results, path):
    import matplotlib.pyplot as plt

    if suite == "table5":
        fig, axes = plt.subplots(2, 2, figsize=(9, 9), layout="constrained")
        for ax, (t, (mean, _, c, _)) in zip(axes.flat, results):
            im = ax.imshow(c, cmap="Blues", vmin=0, vmax=100)
            ax.set(
                title=f"R={t.depth}   {t.loss.upper()}   {mean[0]:.2f}%",
                xlabel="Predicted digit",
                ylabel="True digit",
                xticks=range(10),
                yticks=range(10),
            )
            for (i, j), v in np.ndenumerate(c):
                if v >= 0.05:
                    ax.text(
                        j,
                        i,
                        f"{v:.1f}",
                        color="white" if v > 55 else "black",
                        ha="center",
                        va="center",
                        fontsize=7,
                    )
        fig.colorbar(im, ax=axes, label="Row percentage")
    else:
        cases = list(dict.fromkeys((t.dataset, t.digits) for t, _ in results))
        fig, axes = plt.subplots(
            len(cases) // 3,
            3,
            figsize=(13, 3.9 * len(cases) // 3),
            layout="constrained",
            squeeze=False,
        )
        for ax, key in zip(axes.flat, cases):
            entries = [
                (t, m, s) for t, (m, s, _, _) in results if (t.dataset, t.digits) == key
            ]
            labels = [
                {
                    "fig3": str(t.depth),
                    "fig4": "Tail only" if t.tail else "Standard",
                    "fig5": f"{t.margin:.2f}",
                }[suite]
                for t, _, _ in entries
            ]
            x = np.arange(len(labels))
            means = [m[-1] for _, m, _ in entries]
            errs = [s[-1] for _, _, s in entries]
            ax.errorbar(
                x,
                means,
                yerr=errs if np.isfinite(errs).all() else None,
                fmt="o" if suite == "fig4" else "o-",
                capsize=3,
            )
            ax.set_xticks(x, labels, rotation=45 if suite == "fig5" else 0)
            ax.set(
                title=" / ".join(key),
                ylabel="Peak test accuracy (%)",
                xlabel={"fig3": "Depth R", "fig4": "CNOT placement", "fig5": "Margin"}[
                    suite
                ],
            )
    fig.savefig(path)
    plt.close(fig)


def main():
    groups = registry()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=groups)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--layout", choices=["server", "paper"], default="server")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seed")
    root = args.out / args.layout
    rows = [(t, summarize(t, root, args.seeds)) for t in groups[args.suite]]
    if len({r[3] for _, r in rows}) != 1:
        raise ValueError("Mixed epoch counts")
    prefix = root / (args.suite + "_" + "-".join(map(str, args.seeds)))
    with prefix.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["task", "epochs", "seeds"]
            + [
                k + "_" + s
                for k in ["final_acc", "precision", "recall", "f1", "peak_acc"]
                for s in ["mean", "sd"]
            ]
        )
        for t, (m, sd, _, e) in rows:
            w.writerow([t.name, e, len(args.seeds), *np.column_stack((m, sd)).ravel()])
    # Keep the confusion matrix and all of its metrics on the same checkpoint.
    final = args.suite == "table5"
    summary = prefix.with_suffix(".summary.csv")
    with summary.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "statistic", "runs", "mean_pct", "sample_sd_pp"])
        for task, (means, deviations, _, _) in rows:
            index = 0 if final else -1
            w.writerow(
                [
                    task.name,
                    "final" if final else "peak",
                    len(args.seeds),
                    means[index],
                    deviations[index] if len(args.seeds) > 1 else "",
                ]
            )
    print(summary)
    if args.suite in ["table5", "fig3", "fig4", "fig5"]:
        plot(args.suite, rows, prefix.with_suffix(".pdf"))
    print(prefix.with_suffix(".csv"))


if __name__ == "__main__":
    main()
