"""Post hoc check of the leading adjusted models under the notebook's 12 seeds.

Only the inner K-fold partitions (and estimator random states) change. Every
outer prediction still excludes one whole mouse. The original suite seed is
included so the same code can be checked against the full suite.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import LeaveOneOut

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import GTF_FILENAME, SEEDS  # noqa: E402
from src.corrected_analysis import (  # noqa: E402
    _baseline_predictions,
    _fit_outer_fold,
    _model_specs,
    load_cached_dataset,
    parse_gtf_annotations,
    regression_metrics,
)


def repeat(dataset, name, seed):
    specs = _model_specs(seed)
    model, grid = specs[name]
    index = list(specs).index(name)
    y = dataset.y
    condition = _baseline_predictions(y, dataset.condition)["condition_baseline"]
    predictions = []
    for fold, (train, test) in enumerate(LeaveOneOut().split(y)):
        prediction, *_ = _fit_outer_fold(
            model,
            grid,
            dataset.expression,
            y,
            dataset.condition,
            train,
            test,
            seed + fold + index * 1000,
            True,
            dataset.gene_ids,
        )
        predictions.append(prediction)
    return {
        "assay": dataset.assay,
        "outcome": dataset.outcome,
        "model": name,
        "quantification": dataset.quantification,
        "seed": seed,
        **regression_metrics(y, np.array(predictions)),
        "n_lower_absolute_error_than_condition": int(
            (np.abs(y - predictions) < np.abs(y - condition)).sum()
        ),
        "condition_r2": regression_metrics(y, condition)["r2"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "sensitivity")
    parser.add_argument("--n-jobs", type=int, default=2)
    args = parser.parse_args()
    annotations = parse_gtf_annotations(args.data_dir / GTF_FILENAME)
    rows = []
    for assay, outcome, families in [
        ("tunel", "Density_EC", ["linear"]),
        ("hne", "denEC", ["ridge", "lasso"]),
    ]:
        for q in ("star", "rsem"):
            print(f"Repeating {assay} {q}...", flush=True)
            data, _ = load_cached_dataset(args.data_dir, assay, outcome, q, annotations=annotations)
            rows.extend(
                Parallel(n_jobs=args.n_jobs)(
                    delayed(repeat)(data, family, seed)
                    for family in families
                    for seed in [2026, *SEEDS]
                )
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "adjusted_seeds.csv", index=False)


if __name__ == "__main__":
    main()
