"""Render README figures from the result JSON files (no numbers are typed by hand).

Usage:  python scripts/make_figures.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vulntriage.config import get_settings  # noqa: E402
from vulntriage.cvss import METRICS  # noqa: E402

LABELS = {"majority": "Majority", "logreg": "TF-IDF+LogReg", "lightgbm": "TF-IDF+chi2+LightGBM",
          "transformer_frozen": "MiniLM frozen+MLP", "transformer_finetune": "MiniLM fine-tuned", "ensemble": "Ensemble"}
PALETTE = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]


def _load(res, name):
    p = res / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    s = get_settings()
    res, fig_dir = s.paths.results_dir, s.paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    comp = _load(res, "model_comparison")
    if comp:
        models = list(comp["test_per_metric_f1"])
        x = np.arange(len(METRICS))
        w = 0.8 / len(models)
        fig, ax = plt.subplots(figsize=(10, 3.8))
        for i, m in enumerate(models):
            ax.bar(x + i * w - 0.4 + w / 2, [comp["test_per_metric_f1"][m][k] for k in METRICS], w,
                   label=LABELS.get(m, m), color=PALETTE[i % len(PALETTE)])
        ax.set_xticks(x, list(METRICS))
        ax.set_ylabel("macro-F1 (test)")
        ax.set_ylim(0, 1)
        ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
        fig.tight_layout()
        fig.savefig(fig_dir / "per_metric_f1.png", dpi=150)
        plt.close(fig)

        sc = comp["best_severity_confusion"]
        mat = np.array(sc["matrix"], dtype=float)
        norm = mat / mat.sum(1, keepdims=True).clip(min=1)
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(mat)):
            for j in range(len(mat)):
                ax.text(j, i, f"{int(mat[i, j])}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(sc["labels"])), sc["labels"], rotation=30)
        ax.set_yticks(range(len(sc["labels"])), sc["labels"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(f"Severity, test ({LABELS.get(comp['best_model'], comp['best_model'])})", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "severity_confusion.png", dpi=150)
        plt.close(fig)

    curves = {v: _load(res, f"transformer_{v}_results") for v in ("frozen", "finetune")}
    curves = {k: v for k, v in curves.items() if v}
    if curves:
        fig, axes = plt.subplots(1, len(curves), figsize=(5 * len(curves), 3.2), squeeze=False)
        for ax, (v, r) in zip(axes[0], curves.items()):
            h = r["history"]
            ep = [e["epoch"] for e in h]
            ax.plot(ep, [e["train_loss"] for e in h], "o-", label="train loss")
            ax.plot(ep, [e["val_loss"] for e in h], "o-", label="val loss")
            ax2 = ax.twinx()
            ax2.plot(ep, [e["val_mean_macro_f1"] for e in h], "s--", color="#C44E52", label="val macro-F1")
            ax2.set_ylabel("val mean macro-F1")
            ax.set_xlabel("epoch")
            ax.set_xticks(ep)
            ax.set_title(LABELS[f"transformer_{v}"])
            lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
            ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "transformer_training_curves.png", dpi=150)
        plt.close(fig)

    ret = _load(res, "retrieval_results")
    if ret:
        r = ret["results"]
        names = list(r)
        fig, ax = plt.subplots(figsize=(9, 3.8))
        y = np.arange(len(names))
        for i, k in enumerate(("recall@1", "recall@5", "mrr@10")):
            ax.barh(y + (i - 1) * 0.27, [r[n][k] for n in names], 0.27, label=k, color=PALETTE[i])
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.legend(frameon=False, fontsize=8)
        ax.set_title(f"CWE retrieval on {ret['n_queries']} test CVEs", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "retrieval_comparison.png", dpi=150)
        plt.close(fig)

    drift = _load(res, "drift_report")
    if drift:
        wins = [w for w in drift["windows"] if "performance" in w]
        q = [w["window"] for w in wins]
        fig, ax = plt.subplots(figsize=(9, 3.4))
        for i, k in enumerate(("mean_metric_accuracy", "severity_accuracy", "exact_vector_match")):
            ax.plot(q, [w["performance"][k] for w in wins], "o-", label=k, color=PALETTE[i])
        ax.plot(q, [w["cna_label_share"] for w in wins], "x:", color="gray", label="share of CNA-scored labels")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        ax.set_title("TF-IDF+LogReg performance by publication quarter (trained on 2022-2023)", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "drift_over_time.png", dpi=150)
        plt.close(fig)
    print("figures written to", fig_dir)


if __name__ == "__main__":
    main()
