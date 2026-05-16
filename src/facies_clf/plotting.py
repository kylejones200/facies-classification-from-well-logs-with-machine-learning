"""Well-log and facies visualization helpers."""

from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1 import make_axes_locatable

from facies_clf.config import figure_output_path, section


def compare_facies_plot(
    logs: pd.DataFrame,
    compadre: str,
    facies_colors: list[str],
    *,
    config: dict[str, Any],
    save: bool = True,
    figure_stem: str = "compare_facies",
) -> None:
    """Plot well logs beside facies strips for comparison."""
    output = section(config, "output")
    figsize = tuple(output.get("compare_facies_figsize", [9, 12]))

    logs = logs.sort_values(by="Depth")
    cmap_facies = mcolors.ListedColormap(facies_colors[0 : len(facies_colors)], name="indexed")

    ztop = logs.Depth.min()
    zbot = logs.Depth.max()

    cluster1 = np.repeat(np.expand_dims(logs["Facies"].values, 1), 100, 1)
    cluster2 = np.repeat(np.expand_dims(logs[compadre].values, 1), 100, 1)

    _, ax = plt.subplots(nrows=1, ncols=7, figsize=figsize)
    ax[0].plot(logs.GR, logs.Depth, "-g")
    ax[1].plot(logs.ILD_log10, logs.Depth, "-")
    ax[2].plot(logs.DeltaPHI, logs.Depth, "-", color="0.5")
    ax[3].plot(logs.PHIND, logs.Depth, "-", color="r")
    ax[4].plot(logs.PE, logs.Depth, "-", color="black")
    ax[5].imshow(cluster1, interpolation="none", aspect="auto", cmap=cmap_facies, vmin=1, vmax=9)
    im2 = ax[6].imshow(
        cluster2, interpolation="none", aspect="auto", cmap=cmap_facies, vmin=1, vmax=9
    )

    divider = make_axes_locatable(ax[6])
    cax = divider.append_axes("right", size="20%", pad=0.05)
    cbar = plt.colorbar(im2, cax=cax)
    cbar.set_label(
        (17 * " ").join([" SS ", "CSiS", "FSiS", "SiSh", " MS ", " WS ", " D  ", " PS ", " BS "])
    )
    cbar.set_ticks(range(0, 1))
    cbar.set_ticklabels("")

    for i in range(len(ax) - 2):
        ax[i].set_ylim(ztop, zbot)
        ax[i].invert_yaxis()
        ax[i].grid()
        ax[i].locator_params(axis="x", nbins=3)

    ax[0].set_xlabel("GR")
    ax[0].set_xlim(logs.GR.min(), logs.GR.max())
    ax[1].set_xlabel("ILD_log10")
    ax[1].set_xlim(logs.ILD_log10.min(), logs.ILD_log10.max())
    ax[2].set_xlabel("DeltaPHI")
    ax[2].set_xlim(logs.DeltaPHI.min(), logs.DeltaPHI.max())
    ax[3].set_xlabel("PHIND")
    ax[3].set_xlim(logs.PHIND.min(), logs.PHIND.max())
    ax[4].set_xlabel("PE")
    ax[4].set_xlim(logs.PE.min(), logs.PE.max())
    ax[5].set_xlabel("Facies")
    ax[6].set_xlabel(compadre)

    ax[1].set_yticklabels([])
    ax[2].set_yticklabels([])
    ax[3].set_yticklabels([])
    ax[4].set_yticklabels([])
    ax[5].set_yticklabels([])
    ax[5].set_xticklabels([])
    ax[6].set_xticklabels([])

    if save:
        save_path = figure_output_path(config, figure_stem)
        plt.savefig(
            save_path,
            dpi=output.get("figure_dpi", 300),
            bbox_inches="tight",
        )
        plt.close()
        print(f"Saved figure: {save_path}")
    else:
        plt.show()


def save_log_overview(df: pd.DataFrame, config: dict[str, Any]) -> Path | None:
    """Save a depth vs gamma-ray overview."""
    if "GR" not in df.columns:
        return None

    output = section(config, "output")
    figsize = tuple(output.get("figsize", [14, 10]))
    save_path = figure_output_path(config, "well_log_overview")

    depth = df["Depth"] if "Depth" in df.columns else df.index
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(df["GR"], depth, color="green", linewidth=0.8)
    ax.set_xlabel("Gamma Ray (API)")
    ax.set_ylabel("Depth")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        save_path,
        dpi=output.get("figure_dpi", 300),
        bbox_inches="tight",
    )
    plt.close(fig)
    return save_path
