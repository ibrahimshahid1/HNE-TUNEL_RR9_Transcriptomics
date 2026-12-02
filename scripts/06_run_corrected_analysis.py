#!/usr/bin/env python3
"""Run one corrected, subject-level RR-9 analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.corrected_analysis import (  # noqa: E402
    DEFAULT_OUTCOMES,
    evaluate_dataset,
    load_cached_dataset,
    write_analysis_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assay", choices=["hne", "tunel"], required=True)
    parser.add_argument("--outcome", help="Phenotype column; defaults to the assay primary endpoint")
    parser.add_argument("--quantification", choices=["star", "rsem"], required=True)
    parser.add_argument("--condition-adjusted", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "corrected")
    parser.add_argument("--gtf", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--permutations", type=int, default=5_000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outcome = args.outcome or DEFAULT_OUTCOMES[args.assay][0]
    gtf = args.gtf or args.data_dir / "Mus_musculus.GRCm39.115.gtf.gz"
    mode = "condition_adjusted" if args.condition_adjusted else "raw_outcome"
    run_dir = args.output_dir / f"{args.assay}__{outcome}__{args.quantification}__{mode}"
    cache_dir = args.output_dir / ".model_cache"

    dataset, annotations = load_cached_dataset(
        args.data_dir,
        args.assay,
        outcome,
        args.quantification,
        gtf_path=gtf,
    )
    print(
        f"Running {args.assay}/{outcome}/{args.quantification}/{mode}: "
        f"{len(dataset.y)} unique mice, {dataset.expression.shape[1]} protein-coding genes"
    )
    result = evaluate_dataset(
        dataset,
        annotations,
        seed=args.seed,
        adjust_condition=args.condition_adjusted,
        n_jobs=args.n_jobs,
        cache_dir=cache_dir,
        n_bootstrap=args.bootstrap,
        n_permutations=args.permutations,
    )
    write_analysis_outputs(result, run_dir, args.data_dir)
    print(json.dumps({row["name"]: row["r2"] for row in _performance(result)}, indent=2))
    print(f"Results written to {run_dir}")
    return 0


def _performance(result):
    for family in ("baselines", "models"):
        for name, details in result[family].items():
            yield {"name": name, **details["metrics"]}


if __name__ == "__main__":
    raise SystemExit(main())
