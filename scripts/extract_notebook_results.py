#!/usr/bin/env python3
"""Extract saved RR-9 npj notebook outputs without executing any cells.

Cell indices are zero-based. This parser targets the supplied notebook layout
and checks the score summaries, predictions and gene sets against each other.
"""

import argparse
import hashlib
import json
import re
from ast import literal_eval
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "notebook"
OUTCOMES = {"hne": "denEC", "tunel": "Density_EC"}
# Test label -> (repo name, notebook dictionary key, inner score label)
MODELS = {
    "SVR": ("svr", "svm", "svr"),
    "LASSO": ("lasso", "lasso", "lasso"),
    "LINEAR REGRESSION": ("linear", "lr", "linear regression"),
    "EN": ("elasticnet", "elastic", "elastic"),
    "RIDGE": ("ridge", "ridge", "ridge"),
}
TEST = re.compile(
    r"^(.+?) test root Mean Squared Error \(R?MSE\): (\S+)\n"
    r"\1 test R-squared \(R2(?: Score)?\): (\S+)\n"
    r" +test +pred\n((?:\d+ +\S+ +\S+\n)+)",
    re.M,
)


def stdout(cells, i):
    text = "".join(
        "".join(o["text"]) for o in cells[i].get("outputs", []) if o.get("name") == "stdout"
    )
    if not text.strip():
        raise ValueError(f"No saved stdout in cell {i}")
    return text


def field(pattern, text):
    matches = re.findall(pattern, text, re.M)
    if len(matches) != 1:
        raise ValueError(f"Expected one match for {pattern}, found {len(matches)}")
    return matches[0]


def read_scores(log, perf):
    scores, predictions, splits = [], [], []
    for block in log.split("running experiment:  ")[1:]:
        assay = block.splitlines()[0]
        outcome = OUTCOMES[assay]
        seed = int(field(rf"^running experiment of key: .*_{outcome}_r2_.*_{assay}_(\d+)$", block))
        key = dict(assay=assay, outcome=outcome, seed=seed)
        y = np.fromstring(field(r"y vals = +\[([^\]]+)\]", block), sep=" ")
        expected = Counter(np.round(y, 6))
        tests = TEST.findall(block)
        if sorted(t[0] for t in tests) != sorted(MODELS) or set(expected.values()) != {2}:
            raise ValueError(f"Missing model or unexpected paired outcomes for {key}")
        test_values = None
        for label, rmse, r2, table in tests:
            model, name, cv = MODELS[label]
            rows = np.fromstring(table, sep=" ").reshape(-1, 3)
            observed, predicted = rows[:, 1:].T
            if test_values is not None and not np.array_equal(observed, test_values):
                raise ValueError(f"Test outcomes differ across models for {key}")
            test_values = observed
            counts = Counter(observed)
            if len(rows) != int(np.ceil(len(y) * 0.30)) or counts - expected:
                raise ValueError(f"Unexpected test rows for {key}")
            # The displayed scores use two decimals and the table uses six.
            mse = np.mean((observed - predicted) ** 2)
            recalculated = [np.sqrt(mse), 1 - mse / np.var(observed)]
            if not np.allclose(recalculated, [float(rmse), float(r2)], atol=0.00501, rtol=0):
                raise ValueError(f"Score/prediction mismatch for {model} {key}")
            exact = perf[f"{name}_{assay}_{seed}"].get("test_r2")
            if (exact is not None and (exact <= 0.9 or round(exact, 2) != float(r2))) or (
                exact is None and float(r2) > 0.9
            ):
                raise ValueError(f"Retention mismatch for {model} {key}")
            inner = float(field(rf"^average {cv} kfold train score: +(\S+)", block))
            params = {}
            if model != "linear":
                param, value = field(rf"^{cv} best (C|alpha): +(\S+)", block)
                params[param] = float(value)
            scores.append(
                dict(
                    **key,
                    model=model,
                    best_params=json.dumps(params),
                    median_leave_two_out_r2=inner,
                    test_r2_printed=float(r2),
                    test_rmse_printed=float(rmse),
                    retained_test_r2=exact,
                )
            )
            predictions.extend(
                dict(
                    **key,
                    model=model,
                    test_row=int(i),
                    observed_printed=a,
                    predicted_printed=b,
                    counterpart_in_initial_train=counts[a] == 1,
                )
                for i, a, b in rows
            )
        splits.append(
            dict(
                **key,
                rows=len(y),
                test_rows=len(test_values),
                distinct_test_outcomes=len(counts),
                test_rows_with_training_counterpart=sum(n == 1 for n in counts.values()),
                welch_p_printed=float(field(r"'t-test p-value': ([\d.]+)", block)),
            )
        )
    if (
        not scores
        or len(scores) != len(perf)
        or len({(s["assay"], s["seed"]) for s in splits}) != len(splits)
    ):
        raise ValueError("Missing or repeated experiment blocks")
    return pd.DataFrame(scores), pd.DataFrame(predictions), pd.DataFrame(splits)


def read_genes(cells, splits):
    per_seed = stdout(cells, 56)
    unions = literal_eval(stdout(cells, 57))
    rows = []
    for assay, index, pos, neg in (("hne", 71, 66, 70), ("tunel", 72, 64, 68)):
        final = literal_eval(stdout(cells, index))
        signs = {
            gene: sign
            for cell, sign in [(pos, "positive"), (neg, "negative")]
            for gene in literal_eval(stdout(cells, cell).splitlines()[-1])
        }
        votes = {}
        for seed in splits.loc[splits.assay == assay, "seed"]:
            block = field(
                rf"^experiment: +{assay}\nseed: +{seed}\n([\s\S]*?)^intersection genes:", per_seed
            )
            models = literal_eval(field(r"^model genes: +(.+)", block))
            support = Counter(g for genes in models.values() for g in genes)
            votes[seed] = literal_eval(field(r"^majority genes: +(.+)", block))
            if votes[seed] != {g for g, n in support.items() if n >= 3}:
                raise ValueError(f"Majority mismatch for {assay} seed {seed}")
        if set().union(*votes.values()) != unions[assay] or final != unions[assay] & signs.keys():
            raise ValueError(f"Inconsistent gene sets for {assay}")
        for gene in sorted(unions[assay]):
            seeds = [str(seed) for seed, genes in votes.items() if gene in genes]
            rows.append(
                dict(
                    assay=assay,
                    gene_symbol=gene,
                    n_majority_seeds=len(seeds),
                    majority_seeds=",".join(seeds),
                    in_final_set=gene in final,
                    final_coefficient_sign=signs.get(gene),
                )
            )
    return pd.DataFrame(rows)


def extract(notebook: Path, output_dir: Path = OUTPUT_DIR):
    raw = notebook.read_bytes()
    cells = json.loads(raw)["cells"]
    scores, predictions, splits = read_scores(stdout(cells, 55), literal_eval(stdout(cells, 59)))
    genes = read_genes(cells, splits)
    summary = {
        "notebook_sha256": hashlib.sha256(raw).hexdigest(),
        "source": "Saved stdout only. No cells executed. Cell indices start at zero.",
        "scores": "Cell 55 prints two-decimal test metrics, six-decimal pairs and median leave-two-out R². Cell 59 gives full precision only for retained R² > 0.9. Blanks mean excluded.",
        "splits": "Cell 55 Welch p uses duplicated rows. Overlap is inferred from distinct paired outcomes. A test value present once has a counterpart in the initial training split, before leave-two-out.",
        "genes": "Cell 56 per-seed majorities, cell 57 union, cells 71 and 72 final sets filtered by the first coefficient lists only (linear regression seed 2, cells 64, 66, 68, 70).",
        "aggregates": "Computed over all printed model-seed scores per assay. MAEs pool printed pairs from five models by inferred split overlap. Repeated splits are dependent.",
        "assays": {},
    }
    for assay, group in scores.groupby("assay"):
        subset = genes[genes.assay == assay]
        pairs = predictions[predictions.assay == assay]
        errors = (pairs.observed_printed - pairs.predicted_printed).abs()
        overlap = pairs.counterpart_in_initial_train
        assay_splits = splits[splits.assay == assay]
        summary["assays"][assay] = dict(
            fits=len(group),
            retained=int(group.retained_test_r2.count()),
            retained_median_r2=group.retained_test_r2.median()
            if group.retained_test_r2.count()
            else None,
            mean_r2=group.test_r2_printed.mean(),
            median_r2=group.test_r2_printed.median(),
            min_r2=group.test_r2_printed.min(),
            max_r2=group.test_r2_printed.max(),
            median_rmse=round(group.test_rmse_printed.median(), 3),
            test_rows_per_model=int(assay_splits.test_rows.sum()),
            rows_with_counterpart_per_model=int(
                assay_splits.test_rows_with_training_counterpart.sum()
            ),
            mae_with_training_counterpart=errors[overlap].mean() if overlap.any() else None,
            mae_without_training_counterpart=errors[~overlap].mean() if (~overlap).any() else None,
            majority_genes=len(subset),
            final_genes=int(subset.in_final_set.sum()),
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("scores", scores),
        ("predictions", predictions),
        ("splits", splits),
        ("consensus_genes", genes),
    ]:
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    extract(args.notebook, args.output_dir)
    print(f"Extracted saved notebook outputs to {args.output_dir}")
