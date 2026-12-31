#!/usr/bin/env python3
"""Offline prediction replay of the supplied RR-9 npj notebook, for audit only.

Intentionally keeps paired rows, screening before splitting, the notebook's
nonstandard scaling and the best leave-two-out estimator. Never use its scores
as independent-mouse validation. Use archived BioMart biotypes with GTF exon lengths, or GTF biotypes alone.
Optional attribution is limited to fits contributing to the historical gene sets.
"""

import argparse
import gzip
import hashlib
import json
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, LeavePOut, cross_validate, train_test_split
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import GTF_FILENAME, SEEDS  # noqa: E402
from src.corrected_analysis import PHENOTYPE_FILES, RNA_FILES  # noqa: E402

OUTCOMES = {"hne": "denEC", "tunel": "Density_EC"}


def coding_lengths(gtf: Path, biomart: Path | None = None) -> pd.Series:
    """Protein-coding exon union lengths by gene, chromosome and strand."""
    coding = set()
    intervals = defaultdict(set)
    gene = re.compile(r'gene_id "([^"]+)"')
    opener = gzip.open if gtf.suffix == ".gz" else open
    with opener(gtf, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            chrom, _, feature, start, end, _, strand, _, attrs = line.split("\t", 8)
            if feature == "gene" and 'gene_biotype "protein_coding"' in attrs:
                coding.add(gene.search(attrs)[1])
            elif feature == "exon":
                gene_id = gene.search(attrs)[1]
                intervals[gene_id, chrom, strand].add((int(start), int(end)))
    if biomart is not None:
        table = pd.read_csv(biomart, sep="\t", names=["id", "symbol", "biotype"])
        coding = set(table.loc[table.biotype == "protein_coding", "id"])
    lengths = defaultdict(int)
    for (gene_id, _, _), exons in intervals.items():
        if gene_id in coding:
            last = 0
            for start, end in sorted(exons):
                lengths[gene_id] += max(0, end - max(start - 1, last))
                last = max(end, last)
    return pd.Series(lengths, dtype=int)


def paired_rows(data: Path, assay: str, lengths: pd.Series):
    """Mirror the notebook's differing row orders *before* its sample-name sort."""
    metadata = pd.read_csv(data / "metadata_255.csv")
    phenotype = pd.read_csv(data / PHENOTYPE_FILES[assay])
    if assay == "tunel":
        phenotype["Source Name"] = phenotype["Sample_Name"].str.split("_").str[0]
    subjects = metadata.merge(
        phenotype[["Source Name", OUTCOMES[assay]]], on="Source Name", validate="one_to_one"
    ).set_index("Sample Name")
    frames = []
    for quantification in ("rsem", "star"):
        counts = pd.read_csv(data / RNA_FILES[quantification], index_col=0).T
        counts.index.name = "sample"
        frames.append(counts.assign(quantification=quantification))
    matrix = pd.concat(frames)
    if assay == "hne":
        matrix = matrix.loc[matrix.index.isin(subjects.index)]
    else:
        matrix = matrix.loc[subjects.index]
    matrix = matrix.reset_index(names="sample").sort_values("sample").set_index("sample")
    rows = subjects.loc[matrix.index, ["Source Name", OUTCOMES[assay]]].copy()
    rows["quantification"] = matrix.pop("quantification")
    if len(rows) != 2 * len(subjects) or rows.duplicated(["Source Name", "quantification"]).any():
        raise ValueError(f"Expected one row per quantification per mouse for {assay}")
    matrix = matrix.dropna(axis=1)
    # Cell 13 (zero-based) includes the gene ID column in the denominator.
    matrix = matrix.loc[:, (matrix < 100).sum(axis=0) <= int(0.8 * (len(matrix) + 1))]
    matrix = matrix.loc[:, matrix.columns.isin(lengths.index)]
    return rows, matrix, lengths.loc[matrix.columns].to_numpy()


def notebook_transform(counts, lengths):
    """rnanorm TPM on the selected genes, followed by cell 36 as written."""
    rates = counts / lengths * 1e3
    tpm = rates / rates.sum(axis=1, keepdims=True) * 1e6
    return (tpm - tpm.mean(axis=0)) + 0.01 / (tpm.std(axis=0) + 0.01)


def models(seed):
    alpha = {"alpha": np.logspace(1, 10, 10)}
    return {
        "svr": (SVR(kernel="linear", gamma="auto"), {"C": [0.1, 1, 10, 100, 1000]}),
        "lasso": (Lasso(random_state=seed), alpha),
        "linear": (LinearRegression(), None),
        "elasticnet": (ElasticNet(random_state=seed), alpha),
        "ridge": (Ridge(random_state=seed), alpha),
    }


def attribution(model, x, y, seed, symbols):
    """Historical test-set attribution. Deliberately isolated from mouse-level runs."""
    coefs = model.coef_.ravel()
    pos = np.argsort(-coefs, kind="stable")[:40]
    neg = np.argsort(coefs, kind="stable")[:40]
    signed = set(symbols[pos[coefs[pos] > 0]]) | set(symbols[neg[coefs[neg] < 0]])
    pfi = permutation_importance(model, x, y, scoring="r2", n_repeats=5, random_state=seed)
    important = set(symbols[pfi.importances_mean.argsort()[::-1][:40]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        rfe = RFE(model, n_features_to_select=40, step=0.25).fit(x, y)
    selected = important & set(symbols[rfe.get_support()]) & signed
    return signed, selected, sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def consensus(scores):
    """Recreate the vote across three or more families and final seed-2 OLS screen."""
    rows = []
    for assay, fits in scores.groupby("assay"):
        first = fits[(fits.seed == SEEDS[0]) & (fits.model == "linear")]
        final_filter = set(first.signed_genes.iloc[0].split(","))
        votes = defaultdict(list)
        for seed, subset in fits[fits.retained].groupby("seed"):
            counts = Counter(g for genes in subset.selected_genes for g in genes.split(",") if g)
            for gene, count in counts.items():
                if count >= 3:
                    votes[gene].append(str(seed))
        for gene, seeds in sorted(votes.items()):
            rows.append(
                dict(
                    assay=assay,
                    gene_symbol=gene,
                    majority_seeds=",".join(seeds),
                    in_final_set=gene in final_filter,
                )
            )
    return pd.DataFrame(rows, columns=["assay", "gene_symbol", "majority_seeds", "in_final_set"])


def replay_split(assay, seed, rows, matrix, lengths, symbols=None):
    """Refit every model and record both stages of train/test mouse overlap."""
    y = rows[OUTCOMES[assay]].to_numpy()
    mice = rows["Source Name"].to_numpy()
    selector = SelectKBest(lambda x, y: mutual_info_regression(x, y, random_state=seed), k=1000)
    selected = selector.fit_transform(matrix.to_numpy(), y)
    train, test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=seed)
    x_train, x_test = [
        notebook_transform(selected[idx], lengths[selector.get_support()]) for idx in (train, test)
    ]
    split_overlap = np.isin(mice[test], mice[train])
    folds = list(LeavePOut(2).split(x_train))
    for name, (model, grid) in models(seed).items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            params = {}
            if grid:
                search = GridSearchCV(model, grid, scoring="r2", cv=5, error_score="raise")
                search.fit(x_train, y[train])
                params = search.best_params_
                model.set_params(**params)
            validation = cross_validate(
                model,
                x_train,
                y[train],
                cv=folds,
                scoring="r2",
                return_estimator=True,
                error_score="raise",
            )
        for warning in caught:
            if not issubclass(warning.category, ConvergenceWarning):
                warnings.warn(warning.message, stacklevel=2)
        best = np.argmax(validation["test_score"])
        fit, omitted = folds[best]
        fit_overlap = np.isin(mice[test], mice[train[fit]])
        predicted = validation["estimator"][best].predict(x_test)
        r2 = r2_score(y[test], predicted)
        key = dict(assay=assay, outcome=OUTCOMES[assay], seed=seed, model=name)
        score = dict(
            **key,
            r2=r2,
            rmse=root_mean_squared_error(y[test], predicted),
            retained=r2 > 0.9,
            median_leave_two_out_r2=np.median(validation["test_score"]),
            best_params=json.dumps(params),
            omitted_rows=",".join(map(str, train[omitted])),
            n_test_rows=len(test),
            n_test_mice=len(set(mice[test])),
            n_overlap_split=int(split_overlap.sum()),
            n_overlap_fit=int(fit_overlap.sum()),
            n_convergence_warnings=sum(issubclass(w.category, ConvergenceWarning) for w in caught),
        )
        predictions = pd.DataFrame(
            {
                **key,
                "test_row": np.arange(len(test)),
                "source_name": mice[test],
                "quantification": rows["quantification"].to_numpy()[test],
                "observed": y[test],
                "predicted": predicted,
                "overlap_split": split_overlap,
                "overlap_fit": fit_overlap,
            }
        )
        if symbols is not None:
            score.update(signed_genes="", selected_genes="", rfe_warnings=0)
            if score["retained"] or (seed == SEEDS[0] and name == "linear"):
                ids = matrix.columns[selector.get_support()]
                names = np.array([symbols.get(g, g) for g in ids])
                signed, selected, n_warn = attribution(
                    validation["estimator"][best], x_test, y[test], seed, names
                )
                score.update(
                    signed_genes=",".join(sorted(signed)),
                    selected_genes=",".join(sorted(selected)),
                    rfe_warnings=n_warn,
                )
        yield score, predictions


def check_saved_outputs(predictions, scores, notebook_dir):
    """Verify reconstructed splits, then compare to saved notebook stdout."""
    keys = ["assay", "outcome", "seed", "model"]
    paired = predictions.merge(
        pd.read_csv(notebook_dir / "predictions.csv"),
        on=[*keys, "test_row"],
        validate="one_to_one",
        how="outer",
    )
    if not np.allclose(paired.observed, paired.observed_printed, atol=5.1e-7, rtol=0):
        raise ValueError("Replayed splits do not reproduce the notebook's printed test outcomes")
    if "predicted_printed" in paired:
        paired["prediction_error"] = (paired.predicted - paired.predicted_printed).abs()
    if not (paired.overlap_split == paired.counterpart_in_initial_train).all():
        raise ValueError("Initial mouse overlaps disagree with the notebook's paired outcomes")
    joined = scores.merge(
        pd.read_csv(notebook_dir / "scores.csv"),
        on=keys,
        validate="one_to_one",
        how="outer",
        suffixes=("", "_saved"),
    )
    if joined[["r2", "test_r2_printed"]].isna().any().any():
        raise ValueError("Replayed and saved score keys differ")
    joined["r2_matches_printed"] = joined.r2.round(2) == joined.test_r2_printed
    joined["rmse_matches_printed"] = joined.rmse.round(2) == joined.test_rmse_printed
    if "prediction_error" in paired:
        max_diff = paired.groupby(keys, as_index=False).prediction_error.max()
        joined = joined.merge(
            max_diff.rename(columns={"prediction_error": "max_abs_prediction_diff"}), on=keys
        )
    if "best_params_saved" in joined:
        joined["params_match"] = joined.best_params == joined.best_params_saved
    joined["retention_matches"] = joined.retained == joined.retained_test_r2.notna()
    return joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "replay")
    parser.add_argument("--gtf", type=Path)
    parser.add_argument(
        "--biomart",
        type=Path,
        help="Archived Ensembl gene ID, symbol and biotype TSV without header",
    )
    parser.add_argument(
        "--notebook-dir",
        type=Path,
        help="Also compare against saved outputs from extract_notebook_results.py",
    )
    parser.add_argument(
        "--genes",
        action="store_true",
        help="Replay historical gene votes using archived BioMart symbols",
    )
    args = parser.parse_args()
    symbols = None
    if args.genes:
        if not args.biomart:
            parser.error("--genes requires --biomart for symbol lookup")
        mart = pd.read_csv(args.biomart, sep="\t", names=["id", "symbol", "biotype"])
        symbols = mart.dropna(subset=["symbol"]).set_index("id").symbol.to_dict()
    gtf = args.gtf or args.data_dir / GTF_FILENAME
    inputs = [gtf] + [
        args.data_dir / name
        for name in ["metadata_255.csv", *RNA_FILES.values(), *PHENOTYPE_FILES.values()]
    ]
    if args.biomart:
        inputs.append(args.biomart)
    manifest = {
        "role": "Offline notebook prediction replay. Paired mice and pre-split outcome screening.",
        "annotations": (
            "Archived BioMart coding biotypes and GTF exon-union TPM."
            if args.biomart
            else "Frozen GTF coding biotypes and exon-union TPM."
        ),
        "notebook_sha256": "c18e271f230511587c3123185d357a478a112a3307d7eb7eb288bf4eaf60632c",
        "replay_gene_votes": args.genes,
        "inputs_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs
        },
        "versions": {p.__name__: p.__version__ for p in (np, pd, scipy, sklearn)},
        "n_overlap_split": "Test mice also in initial training pool.",
        "n_overlap_fit": "Test mice also in replayed winning leave-two-out fit.",
        "omitted_rows": "Zero-based positions in the full stacked, sorted matrix.",
        "seeds": SEEDS,
        "genes_after_filtering": {},
    }
    lengths = coding_lengths(gtf, args.biomart)
    scores, predictions = [], []
    with threadpool_limits(limits=1):
        for assay in OUTCOMES:
            rows, matrix, aligned_lengths = paired_rows(args.data_dir, assay, lengths)
            manifest["genes_after_filtering"][assay] = matrix.shape[1]
            for seed in SEEDS:
                print(f"Replaying {assay} seed {seed}", flush=True)
                for score, table in replay_split(
                    assay, seed, rows, matrix, aligned_lengths, symbols
                ):
                    scores.append(score)
                    predictions.append(table)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    scores = pd.DataFrame(scores)
    predictions = pd.concat(predictions, ignore_index=True)
    if args.genes:
        consensus(scores).to_csv(args.output_dir / "consensus_genes.csv", index=False)
    scores.to_csv(args.output_dir / "performance.csv", index=False)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    if args.notebook_dir:
        saved = json.loads((args.notebook_dir / "summary.json").read_text())
        if saved["notebook_sha256"] != manifest["notebook_sha256"]:
            raise ValueError("Saved outputs come from a different notebook")
        joined = check_saved_outputs(predictions, scores, args.notebook_dir)
        joined = joined.drop(columns=["signed_genes", "selected_genes"], errors="ignore")
        joined.to_csv(args.output_dir / "comparison.csv", index=False)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
