"""Synthetic crossplot figures for the blog post."""

import logging
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

from facies_clf.config import figure_output_path, load_config, section
from facies_clf.synthetic_data import make_plot_demo_df

logger = logging.getLogger(__name__)


def main(config_path: Path | None = None) -> Path:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config(config_path)
    data_cfg = section(config, "data")
    output_cfg = section(config, "output")
    model_cfg = section(config, "model")

    seed = data_cfg.get("seed", 42)
    n_samples = data_cfg.get("n_samples", 2000)
    scatter_alpha = model_cfg.get("alpha", 0.6)
    figsize = tuple(output_cfg.get("figsize", [14, 10]))
    dpi = output_cfg.get("figure_dpi", 300)
    stem = output_cfg.get("plot_stem", "facies_classification")

    logger.info("Generating facies classification plot...")
    logger.info("Timestamp: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    df = make_plot_demo_df(n_samples=n_samples, seed=seed)
    save_path = figure_output_path(config, stem)
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    for ax, x, y, title, log_y in [
        (axes[0, 0], "GR", "RHOB", "GR vs RHOB Crossplot", False),
        (axes[0, 1], "NPHI", "RHOB", "Neutron-Density Crossplot", False),
        (axes[1, 0], "GR", "RT", "GR vs Resistivity", True),
    ]:
        for facies in df["FACIES"].unique():
            mask = df["FACIES"] == facies
            ax.scatter(
                df.loc[mask, x],
                df.loc[mask, y],
                label=facies,
                alpha=scatter_alpha,
                s=20,
            )
        ax.set_xlabel(x if x != "NPHI" else "Neutron Porosity (v/v)")
        ax.set_ylabel(y if y != "RHOB" else "Bulk Density (g/cc)")
        ax.set_title(title, fontsize=13, fontweight="bold")
        if log_y:
            ax.set_yscale("log")
        ax.legend()

    ax4 = axes[1, 1]
    counts = df["FACIES"].value_counts()
    ax4.bar(range(len(counts)), counts.values, color=plt.cm.Set3(range(len(counts))))
    ax4.set_xticks(range(len(counts)))
    ax4.set_xticklabels(counts.index, rotation=45)
    ax4.set_ylabel("Count")
    ax4.set_title("Training Data Distribution", fontsize=13, fontweight="bold")

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Generated: %s", save_path)
    return save_path


if __name__ == "__main__":
    main()
