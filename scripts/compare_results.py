"""Check and tabulate RR-9 notebook, replay, paper and mouse-level results.

The paper reports model names above a threshold, not per-model point estimates.
Keep this indicator separate from rounded notebook medians and pooled outer R².
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

ROOT = Path(__file__).resolve().parents[1]
PAPER = json.loads((ROOT / "legacy" / "paper_reference.json").read_text())
KEY = ["assay", "outcome", "model"]


def compare_models(suite, replay):
    historical = (
        replay.groupby(KEY)
        .agg(
            notebook_fits=("seed", "size"),
            notebook_median_r2=("test_r2_printed", "median"),
            notebook_retained=("retained_test_r2", "count"),
            replay_median_r2=("r2", "median"),
            replay_retained=("retained", "sum"),
            r2_matches_printed=("r2_matches_printed", "sum"),
            retention_matches=("retention_matches", "sum"),
        )
        .reset_index()
    )
    historical["named_by_paper_above_0.9"] = [
        r.model in PAPER[r.assay]["models_named_above_0.9"] for r in historical.itertuples()
    ]
    primary = suite[(suite.type == "model") & (suite.outcome != "sumEC")]
    matrix = primary.pivot(index=KEY, columns=["mode", "quantification"], values="r2")
    matrix.columns = [f"mouse_r2_{mode}_{q}" for mode, q in matrix.columns]
    joined = historical.merge(matrix.reset_index(), on=KEY, how="outer", validate="one_to_one")
    if joined.shape[0] != 10 or joined.isna().any().any() or not (joined.notebook_fits == 12).all():
        raise ValueError("Incomplete notebook or corrected density comparisons")
    return joined


def condition_comparison(samples):
    x = samples.loc[samples.condition == 1, "outcome"]
    y = samples.loc[samples.condition == 0, "outcome"]
    if samples.source_name.duplicated().any():
        raise ValueError("Expected one outcome per mouse")
    return dict(
        n_flight=len(x),
        n_ground=len(y),
        mean_flight=x.mean(),
        mean_ground=y.mean(),
        difference=x.mean() - y.mean(),
        student_p=ttest_ind(x, y).pvalue,
        welch_p=ttest_ind(x, y, equal_var=False).pvalue,
        duplicated_welch_p=ttest_ind(x.repeat(2), y.repeat(2), equal_var=False).pvalue,
    )


def summarize_seeds(seeds, suite):
    keys = [*KEY, "quantification"]
    base = seeds[seeds.seed == 2026].merge(
        suite[suite["mode"] == "condition_adjusted"], on=keys, validate="one_to_one"
    )
    if len(base) != 6 or not np.allclose(base.r2_x, base.r2_y, atol=1e-10, rtol=0):
        raise ValueError("Seed control must reproduce adjusted suite R²")
    other = seeds[seeds.seed != 2026].copy()
    other["beats_condition"] = other.r2 > other.condition_r2
    summary = (
        other.groupby(keys)
        .agg(
            n_seeds=("seed", "nunique"),
            min_r2=("r2", "min"),
            median_r2=("r2", "median"),
            max_r2=("r2", "max"),
            median_mae=("mae", "median"),
            n_above_condition=("beats_condition", "sum"),
        )
        .reset_index()
    )
    if len(summary) != 6 or len(other) != 72 or not summary.n_seeds.eq(12).all():
        raise ValueError("Incomplete 12-seed sensitivity runs")
    return summary.merge(base[keys + ["r2_x"]].rename(columns={"r2_x": "r2_2026"}), on=keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    root = args.results_dir
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    suite = pd.read_csv(root / "corrected/suite_performance.csv")
    replay = pd.read_csv(root / "replay/comparison.csv")
    genes = pd.read_csv(root / "notebook/consensus_genes.csv")
    splits = pd.read_csv(root / "notebook/splits.csv")
    seeds = pd.read_csv(root / "sensitivity/adjusted_seeds.csv")
    manifest = json.loads((root / "corrected/suite_manifest.json").read_text())
    replay_manifest = json.loads((root / "replay/manifest.json").read_text())
    inputs = replay_manifest["inputs_sha256"]
    if not replay_manifest.get("replay_gene_votes"):
        raise ValueError("Replay the notebook with --genes before comparing gene lists")
    gene_replay = pd.read_csv(root / "replay/consensus_genes.csv")
    matches = genes.merge(
        gene_replay,
        on=["assay", "gene_symbol"],
        how="outer",
        validate="one_to_one",
        suffixes=("_saved", "_replay"),
    )
    matches["same_votes"] = matches.majority_seeds_saved == matches.majority_seeds_replay
    matches["same_final"] = matches.in_final_set_saved == matches.in_final_set_replay
    predictions = pd.read_csv(root / "replay/predictions.csv")
    predictions["absolute_error"] = (predictions.observed - predictions.predicted).abs()
    overlap = predictions.groupby(["assay", "overlap_split", "overlap_fit"], as_index=False).agg(
        test_rows=("absolute_error", "size"), mae=("absolute_error", "mean")
    )
    if len(suite) != 84 or manifest["n_runs"] != 12 or manifest["seed"] != 2026:
        raise ValueError("Expected all 12 seed-2026 suite runs")
    models = compare_models(suite, replay)
    seed_summary = summarize_seeds(seeds, suite)
    conditions, membership, quality = [], [], []
    for assay in ("hne", "tunel"):
        outcome = PAPER[assay]["outcome"]
        nb = genes[genes.assay == assay]
        sets = {
            "paper": set(PAPER[assay]["genes"]),
            "notebook_union": set(nb.gene_symbol),
            "notebook_final": set(nb.loc[nb.in_final_set, "gene_symbol"]),
        }
        reference = None
        for name in manifest["runs"]:
            if not name.startswith(assay + "__"):
                continue
            run = root / "corrected" / name
            data = json.loads((run / "analysis.json").read_text())
            meta = data["analysis"]
            sources = json.loads((run / "run_manifest.json").read_text())["source_files"]
            if any(inputs[f["name"]] != f["sha256"] for f in sources):
                raise ValueError("Source hashes differ between suite and replay")
            diagnostics = pd.DataFrame(
                d for m in data["models"].values() for d in m["convergence_by_outer_fold"]
            )
            quality.append(
                {"run": name, "outer_fits": len(diagnostics), **diagnostics.sum().to_dict()}
            )
            if meta["outcome"] != outcome:
                continue
            samples = pd.DataFrame(data["sample_table"])
            if reference is None:
                reference = samples
            elif not reference.equals(samples):
                raise ValueError("Different matched mice across sensitivity runs")
            sets[name.split("__", 2)[2]] = {g["gene_symbol"] for g in data["consensus_genes"]}
        stats = condition_comparison(reference)
        if not np.allclose(
            splits.loc[splits.assay == assay, "welch_p_printed"],
            stats["duplicated_welch_p"],
            atol=5.1e-6,
            rtol=0,
        ):
            raise ValueError("Matched outcomes fail to reproduce the notebook Welch comparison")
        conditions.append({"assay": assay, "outcome": outcome, **stats})
        for gene in sorted(set.union(*sets.values())):
            membership.append(
                {
                    "assay": assay,
                    "gene_symbol": gene,
                    **{key: gene in group for key, group in sets.items()},
                }
            )
    for name, frame in {
        "models": models,
        "gene_replay": matches,
        "overlap": overlap,
        "conditions": pd.DataFrame(conditions),
        "gene_membership": pd.DataFrame(membership),
        "seed_sensitivity": seed_summary,
        "convergence": pd.DataFrame(quality),
    }.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    print(
        f"Compared {len(replay)} historical fits against {len(suite)} mouse-level scores in {out}"
    )


if __name__ == "__main__":
    main()
