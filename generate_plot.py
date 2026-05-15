#!/usr/bin/env python3
"""
Generate visualization for Facies Classification blog post.
Creates a four-panel figure showing crossplots and facies distribution.
"""

import logging
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_config(config_path=None):
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as _f:
        import yaml as _yaml

        return _yaml.safe_load(_f) or {}



def main():
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Set publication-quality defaults

    logger.info("Generating facies classification plot...")
    logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    np.random.seed(42)
    n_samples = 2000

    # Generate synthetic facies data
    data_list = []

    # Sand
    sand_data = pd.DataFrame(
        {
            "GR": np.random.normal(35, 15, int(n_samples * 0.35)).clip(10, 70),
            "NPHI": np.random.normal(0.18, 0.06, int(n_samples * 0.35)).clip(0.05, 0.35),
            "RHOB": np.random.normal(2.25, 0.10, int(n_samples * 0.35)).clip(2.0, 2.5),
            "RT": np.random.lognormal(1.5, 0.8, int(n_samples * 0.35)).clip(5, 500),
            "FACIES": "Sand",
        }
    )
    pd.concat([data_list, sand_data])

    # Shaly Sand
    shaly_sand_data = pd.DataFrame(
        {
            "GR": np.random.normal(65, 15, int(n_samples * 0.25)).clip(40, 95),
            "NPHI": np.random.normal(0.22, 0.05, int(n_samples * 0.25)).clip(0.10, 0.35),
            "RHOB": np.random.normal(2.35, 0.08, int(n_samples * 0.25)).clip(2.15, 2.55),
            "RT": np.random.lognormal(0.8, 0.7, int(n_samples * 0.25)).clip(2, 100),
            "FACIES": "Shaly_Sand",
        }
    )
    pd.concat([data_list, shaly_sand_data])

    # Shale
    shale_data = pd.DataFrame(
        {
            "GR": np.random.normal(120, 25, int(n_samples * 0.25)).clip(80, 200),
            "NPHI": np.random.normal(0.35, 0.08, int(n_samples * 0.25)).clip(0.20, 0.50),
            "RHOB": np.random.normal(2.55, 0.12, int(n_samples * 0.25)).clip(2.30, 2.80),
            "RT": np.random.lognormal(0.2, 0.5, int(n_samples * 0.25)).clip(0.5, 10),
            "FACIES": "Shale",
        }
    )
    pd.concat([data_list, shale_data])

    # Siltstone
    silt_data = pd.DataFrame(
        {
            "GR": np.random.normal(85, 20, int(n_samples * 0.15)).clip(50, 120),
            "NPHI": np.random.normal(0.25, 0.06, int(n_samples * 0.15)).clip(0.12, 0.38),
            "RHOB": np.random.normal(2.45, 0.10, int(n_samples * 0.15)).clip(2.25, 2.65),
            "RT": np.random.lognormal(1.0, 0.7, int(n_samples * 0.15)).clip(3, 80),
            "FACIES": "Siltstone",
        }
    )
    pd.concat([data_list, silt_data])

    df = pd.concat(data_list, ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Create figure
    fig, axes = plt.subplots(
        2, 2, figsize=tuple(config.get("output", {}).get("figsize", [14, 10]))
    )

    # GR vs RHOB
    ax1 = axes[0, 0]
    for facies in df["FACIES"].unique():
        mask = df["FACIES"] == facies
        ax1.scatter(df.loc[mask, "GR"], df.loc[mask, "RHOB"], label=facies, alpha=0.6, s=20)
    ax1.set_xlabel("Gamma Ray (API)", fontsize=11)
    ax1.set_ylabel("Bulk Density (g/cc)", fontsize=11)
    ax1.set_title("GR vs RHOB Crossplot", fontsize=13, fontweight="bold")
    ax1.legend()


    # NPHI vs RHOB (neutron-density)
    ax2 = axes[0, 1]
    for facies in df["FACIES"].unique():
        mask = df["FACIES"] == facies
        ax2.scatter(
            df.loc[mask, "NPHI"], df.loc[mask, "RHOB"], label=facies, alpha=0.6, s=20
        )
    ax2.set_xlabel("Neutron Porosity (v/v)", fontsize=11)
    ax2.set_ylabel("Bulk Density (g/cc)", fontsize=11)
    ax2.set_title("Neutron-Density Crossplot", fontsize=13, fontweight="bold")
    ax2.legend()


    # RT vs GR
    ax3 = axes[1, 0]
    for facies in df["FACIES"].unique():
        mask = df["FACIES"] == facies
        ax3.scatter(df.loc[mask, "GR"], df.loc[mask, "RT"], label=facies, alpha=0.6, s=20)
    ax3.set_xlabel("Gamma Ray (API)", fontsize=11)
    ax3.set_ylabel("Resistivity (ohm-m)", fontsize=11)
    ax3.set_yscale("log")
    ax3.set_title("GR vs Resistivity", fontsize=13, fontweight="bold")
    ax3.legend()


    # Facies distribution
    ax4 = axes[1, 1]
    facies_counts = df["FACIES"].value_counts()
    colors = plt.cm.Set3(range(len(facies_counts)))
    ax4.bar(range(len(facies_counts)), facies_counts.values, color=colors)
    ax4.set_xticks(range(len(facies_counts)))
    ax4.set_xticklabels(facies_counts.index, rotation=45)
    ax4.set_ylabel("Count", fontsize=11)
    ax4.set_title("Training Data Distribution", fontsize=13, fontweight="bold")


    plt.tight_layout()
    plt.savefig("facies_classification.png", dpi=300, bbox_inches="tight")
    plt.close()

    logger.info("Generated: facies_classification.png")
    logger.info("Plot uses synthetic data for demonstration.\n")


if __name__ == "__main__":
    main()
