"""Synthetic well-log facies data for demos and training."""

import numpy as np
import pandas as pd


def make_facies_block(
    n_samples: int,
    gr_mu: float,
    gr_sigma: float,
    nphi_mu: float,
    nphi_sigma: float,
    rhob_mu: float,
    rhob_sigma: float,
    rt_mu: float,
    rt_sigma: float,
    label: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Draw one facies population for crossplot / classifier demos."""
    return pd.DataFrame(
        {
            "GR": rng.normal(gr_mu, gr_sigma, n_samples).clip(5, 200),
            "NPHI": rng.normal(nphi_mu, nphi_sigma, n_samples).clip(0, 0.45),
            "RHOB": rng.normal(rhob_mu, rhob_sigma, n_samples).clip(1.9, 2.75),
            "RT": rng.lognormal(rt_mu, rt_sigma, n_samples).clip(0.5, 2000),
            "facies": label,
        }
    )


def make_synthetic_facies_df(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Synthetic sand / shale / carbonate mix matching the blog article."""
    rng = np.random.default_rng(seed)
    blocks = [
        make_facies_block(
            int(n_samples * 0.35),
            35,
            15,
            0.18,
            0.06,
            2.25,
            0.10,
            1.5,
            0.8,
            "Sand",
            rng,
        ),
        make_facies_block(
            int(n_samples * 0.45),
            90,
            20,
            0.30,
            0.07,
            2.52,
            0.08,
            0.3,
            0.6,
            "Shale",
            rng,
        ),
        make_facies_block(
            int(n_samples * 0.20),
            20,
            10,
            0.08,
            0.04,
            2.65,
            0.06,
            2.5,
            0.5,
            "Carbonate",
            rng,
        ),
    ]
    return (
        pd.concat(blocks, ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )


def make_plot_demo_df(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Four-class synthetic set used by generate_plot crossplots."""
    rng = np.random.default_rng(seed)
    blocks = [
        make_facies_block(
            int(n_samples * 0.35),
            35,
            15,
            0.18,
            0.06,
            2.25,
            0.10,
            1.5,
            0.8,
            "Sand",
            rng,
        ).rename(columns={"facies": "FACIES"}),
        make_facies_block(
            int(n_samples * 0.25),
            65,
            15,
            0.22,
            0.05,
            2.35,
            0.08,
            0.8,
            0.7,
            "Shaly_Sand",
            rng,
        ).rename(columns={"facies": "FACIES"}),
        make_facies_block(
            int(n_samples * 0.25),
            120,
            25,
            0.35,
            0.08,
            2.55,
            0.12,
            0.2,
            0.5,
            "Shale",
            rng,
        ).rename(columns={"facies": "FACIES"}),
        make_facies_block(
            int(n_samples * 0.15),
            85,
            20,
            0.25,
            0.06,
            2.45,
            0.10,
            1.0,
            0.7,
            "Siltstone",
            rng,
        ).rename(columns={"facies": "FACIES"}),
    ]
    return (
        pd.concat(blocks, ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )


def make_sample_well_csv(n_rows: int = 200, seed: int = 42) -> pd.DataFrame:
    """Small depth-indexed well log table for LAS/CSV analysis demos."""
    rng = np.random.default_rng(seed)
    depth = np.arange(6.0, 6.0 + n_rows * 0.5, 0.5)
    return pd.DataFrame(
        {
            "DEPT": depth,
            "GR": rng.normal(55, 25, n_rows).clip(10, 200),
            "RHOB": rng.normal(2.45, 0.15, n_rows).clip(2.0, 2.8),
            "RILD": rng.lognormal(1.5, 0.8, n_rows).clip(0.5, 100),
        }
    )
