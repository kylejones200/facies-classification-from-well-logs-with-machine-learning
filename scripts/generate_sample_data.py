#!/usr/bin/env python3
"""Regenerate optional synthetic demo CSV under data/seg (for source: synthetic)."""

from facies_clf.config import load_config, resolve_path, section
from facies_clf.synthetic_data import make_sample_well_csv, make_synthetic_facies_df


def main() -> None:
    config = load_config()
    data_cfg = section(config, "data")
    seed = data_cfg.get("seed", 42)
    data_dir = resolve_path(section(data_cfg, "seg").get("data_dir", "data/seg"))
    data_dir.mkdir(parents=True, exist_ok=True)

    sample_path = data_dir / "sample_demo.csv"
    training_path = data_dir / "synthetic_training.csv"
    make_sample_well_csv(seed=seed).to_csv(sample_path, index=False)
    make_synthetic_facies_df(
        n_samples=data_cfg.get("n_samples", 2000), seed=seed
    ).to_csv(training_path, index=False)
    print(f"Wrote {sample_path}")
    print(f"Wrote {training_path}")


if __name__ == "__main__":
    main()
