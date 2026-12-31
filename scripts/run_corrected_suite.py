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
from importlib.metadata import version
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.config import GTF_FILENAME  # noqa: E402
from src.corrected_analysis import (  # noqa: E402
    DEFAULT_OUTCOMES,
    PHENOTYPE_FILES,
    RNA_FILES,
    _sha256,
    evaluate_dataset,
    load_cached_dataset,
    parse_gtf_annotations,
    write_analysis_outputs,
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "corrected")
    parser.add_argument("--gtf", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--permutations", type=int, default=5_000)
    parser.add_argument(
        "--quantifications", nargs="+", choices=["star", "rsem"], default=["star", "rsem"]
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["raw", "condition_adjusted"],
        default=["raw", "condition_adjusted"],
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete runs with matching inputs and settings",
    )
    return parser.parse_args(argv)


def resume_result(run_dir, expected, sources):
    """Ignore partial and stale runs, including results using another GTF."""
    artifacts = [
        "performance.csv",
        "outer_predictions.csv",
        "gene_stability.csv",
        "consensus_genes.csv",
        "predicted_vs_observed.png",
    ]
    if not all(
        (run_dir / name).is_file() and (run_dir / name).stat().st_size for name in artifacts
    ):
        return None
    try:
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        hashes = {item["name"]: item["sha256"] for item in manifest["source_files"]}
        if hashes != {p.name: _sha256(p) for p in sources}:
            return None
        result = json.loads((run_dir / "analysis.json").read_text())
        if (
            result["analysis"] == manifest["analysis"]
            and expected.items() <= result["analysis"].items()
        ):
            return result
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def main(argv=None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gtf = args.gtf or args.data_dir / GTF_FILENAME
    annotations = None
    dataset = None
    settings = {
        "seed": args.seed,
        "bootstrap": args.bootstrap,
        "permutations": args.permutations,
        "code_sha256": _sha256(REPO_ROOT / "src" / "corrected_analysis.py"),
        "packages": {
            name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]
        },
    }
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
        expected = {
            **settings,
            "assay": assay,
            "outcome": outcome,
            "quantification": quantification,
            "condition_adjusted": mode == "condition_adjusted",
        }
        sources = [
            args.data_dir / "metadata_255.csv",
            args.data_dir / PHENOTYPE_FILES[assay],
            args.data_dir / RNA_FILES[quantification],
            gtf,
        ]
        print(f"\n[{index}/{len(combinations)}] {run_name}", flush=True)
        result = resume_result(run_dir, expected, sources) if args.resume else None
        if result is not None:
            print("  Reusing completed run")
        else:
            if annotations is None:
                annotations = parse_gtf_annotations(gtf)
            if dataset is None or (dataset.assay, dataset.outcome, dataset.quantification) != (
                assay,
                outcome,
                quantification,
            ):
                dataset, _ = load_cached_dataset(
                    args.data_dir, assay, outcome, quantification, annotations=annotations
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
                n_bootstrap=args.bootstrap,
                n_permutations=args.permutations,
            )
            result["analysis"]["packages"] = settings["packages"]
            write_analysis_outputs(result, run_dir, args.data_dir, gtf)

        for family in ("baselines", "models"):
            for name, details in result[family].items():
                performance_rows.append(
                    {
                        "run": run_name,
                        "assay": assay,
                        "outcome": outcome,
                        "quantification": quantification,
                        "mode": mode,
                        "n_mice": result["analysis"]["n_biological_subjects"],
                        "type": family[:-1],
                        "model": name,
                        **details["metrics"],
                        "fixed_prediction_shuffle_p": details["fixed_prediction_shuffle_p"],
                        "n_consensus_genes": len(result["consensus_genes"]),
                    }
                )

    summary = pd.DataFrame(performance_rows)
    summary.to_csv(args.output_dir / "suite_performance.csv", index=False)
    with (args.output_dir / "suite_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                **settings,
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
