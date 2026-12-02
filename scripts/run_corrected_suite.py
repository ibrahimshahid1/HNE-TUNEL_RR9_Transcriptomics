#!/usr/bin/env python3
"""Run every corrected RR-9 sensitivity analysis.

The suite evaluates both count quantifications independently, both documented
HNE endpoints, TUNEL density, and raw-outcome plus flight-condition-adjusted
models.  Every output prediction comes from an outer leave-one-mouse-out fold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.corrected_analysis import (  # noqa: E402
    DEFAULT_OUTCOMES,
    evaluate_dataset,
    load_cached_dataset,
    write_analysis_outputs,
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "corrected")
    parser.add_argument("--gtf", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--permutations", type=int, default=5_000)
    parser.add_argument("--quantifications", nargs="+", choices=["star", "rsem"], default=["star", "rsem"])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["raw", "condition_adjusted"],
        default=["raw", "condition_adjusted"],
    )
    parser.add_argument("--resume", action="store_true", help="Skip runs with an existing analysis.json")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gtf = args.gtf or args.data_dir / "Mus_musculus.GRCm39.115.gtf.gz"
    cache_dir = args.output_dir / ".model_cache"
    performance_rows = []

    combinations = []
    for assay, outcomes in DEFAULT_OUTCOMES.items():
        for outcome in outcomes:
            for quantification in args.quantifications:
                for mode in args.modes:
                    combinations.append((assay, outcome, quantification, mode))

    for index, (assay, outcome, quantification, mode) in enumerate(combinations, start=1):
        run_name = f"{assay}__{outcome}__{quantification}__{mode}"
        run_dir = args.output_dir / run_name
        analysis_path = run_dir / "analysis.json"
        print(f"\n[{index}/{len(combinations)}] {run_name}", flush=True)
        if args.resume and analysis_path.exists():
            with analysis_path.open(encoding="utf-8") as handle:
                result = json.load(handle)
            print("  Reusing completed run")
        else:
            dataset, annotations = load_cached_dataset(
                args.data_dir,
                assay,
                outcome,
                quantification,
                gtf_path=gtf,
            )
            print(
                f"  {len(dataset.y)} unique mice; "
                f"{dataset.expression.shape[1]} protein-coding genes",
                flush=True,
            )
            result = evaluate_dataset(
                dataset,
                annotations,
                seed=args.seed,
                adjust_condition=(mode == "condition_adjusted"),
                n_jobs=args.n_jobs,
                cache_dir=cache_dir,
                n_bootstrap=args.bootstrap,
                n_permutations=args.permutations,
            )
            write_analysis_outputs(result, run_dir, args.data_dir)

        for family in ("baselines", "models"):
            for name, details in result[family].items():
                performance_rows.append(
                    {
                        "run": run_name,
                        "assay": assay,
                        "outcome": outcome,
                        "quantification": quantification,
                        "mode": mode,
                        "type": family[:-1],
                        "model": name,
                        **details["metrics"],
                        "spearman_permutation_p": details["spearman_permutation_p"],
                        "n_consensus_genes": len(result["consensus_genes"]),
                    }
                )

    summary = pd.DataFrame(performance_rows)
    summary.to_csv(args.output_dir / "suite_performance.csv", index=False)
    with (args.output_dir / "suite_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "seed": args.seed,
                "runs": ["__".join(item) for item in combinations],
                "n_runs": len(combinations),
                "validation": "nested leave-one-biological-subject-out",
            },
            handle,
            indent=2,
        )
    print(f"\nCompleted {len(combinations)} corrected runs")
    print(f"Summary: {args.output_dir / 'suite_performance.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
