"""Nested, subject-level analysis for the RR-9 retinal datasets.

The publication-era notebook is retained under ``legacy/``.  This module is a
separate implementation whose unit of analysis is one biological mouse.  STAR
and RSEM are evaluated as separate sensitivity analyses and are never
stacked as additional animals.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

RNA_FILES = {
    "star": "255_rna_seq_STAR_Unnormalized_Counts.csv",
    "rsem": "255_rna_seq_RSEM_Unnormalized_Counts.csv",
}

PHENOTYPE_FILES = {
    "hne": "phenotype_hne.csv",
    "tunel": "phenotype_tunel.csv",
}

DEFAULT_OUTCOMES = {
    "hne": ("denEC", "sumEC"),
    "tunel": ("Density_EC",),
}


@dataclass(frozen=True)
class AnalysisDataset:
    """One-row-per-mouse expression and phenotype dataset."""

    assay: str
    outcome: str
    quantification: str
    expression: np.ndarray
    gene_ids: tuple[str, ...]
    sample_table: pd.DataFrame

    @property
    def y(self) -> np.ndarray:
        return self.sample_table["outcome"].to_numpy(dtype=float)

    @property
    def condition(self) -> np.ndarray:
        return self.sample_table["condition"].to_numpy(dtype=float)


class LowCountFilter(BaseEstimator, TransformerMixin):
    """Remove genes with low counts using training samples only."""

    def __init__(self, threshold: float = 100.0, max_low_fraction: float = 0.8):
        self.threshold = threshold
        self.max_low_fraction = max_low_fraction

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        values = np.asarray(X, dtype=float)
        low_fraction = np.mean(values <= self.threshold, axis=0)
        self.support_ = low_fraction < self.max_low_fraction
        if not np.any(self.support_):
            raise ValueError("Low-count filtering removed every gene")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float)[:, self.support_]

    def get_support(self) -> np.ndarray:
        return self.support_.copy()


class LogCPM(BaseEstimator, TransformerMixin):
    """Per-sample log2 counts-per-million transform with no fitted state."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        library_sizes = values.sum(axis=1, keepdims=True)
        if np.any(library_sizes <= 0):
            raise ValueError("Every sample must have a positive library size")
        return np.log2((values / library_sizes) * 1_000_000.0 + 1.0)


class AdaptiveSelectKBest(BaseEstimator, TransformerMixin):
    """Select at most k features, allowing small training-fold matrices."""

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X: np.ndarray, y: np.ndarray):
        effective_k = min(int(self.k), np.asarray(X).shape[1])
        self.selector_ = SelectKBest(score_func=f_regression, k=effective_k)
        self.selector_.fit(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.selector_.transform(X)

    def get_support(self) -> np.ndarray:
        return self.selector_.get_support()


class ConditionAdjustedRegressor(RegressorMixin, BaseEstimator):
    """Fit expression to outcome residuals after a training-only condition model.

    Column zero of X is the binary flight condition; all remaining columns are
    expression counts.  Because this is a scikit-learn estimator, both the
    condition model and the expression pipeline are refit inside every inner
    cross-validation split.
    """

    def __init__(self, expression_pipeline: Pipeline):
        self.expression_pipeline = expression_pipeline

    def fit(self, X: np.ndarray, y: np.ndarray):
        values = np.asarray(X, dtype=float)
        condition = values[:, [0]]
        expression = values[:, 1:]
        self.condition_model_ = LinearRegression().fit(condition, y)
        residuals = np.asarray(y) - self.condition_model_.predict(condition)
        self.expression_pipeline_ = clone(self.expression_pipeline).fit(expression, residuals)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        condition_prediction = self.condition_model_.predict(values[:, [0]])
        residual_prediction = self.expression_pipeline_.predict(values[:, 1:])
        return condition_prediction + residual_prediction


def _strip_gene_version(gene_id: str) -> str:
    return str(gene_id).split(".", 1)[0]


def parse_gtf_annotations(gtf_path: str | Path) -> dict[str, dict[str, str]]:
    """Parse frozen GTF gene names and biotypes without a live BioMart query."""

    path = Path(gtf_path)
    opener = gzip.open if path.suffix == ".gz" else open
    attribute_pattern = re.compile(r'(\S+) "([^"]+)"')
    annotations: dict[str, dict[str, str]] = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attrs = dict(attribute_pattern.findall(fields[8]))
            gene_id = _strip_gene_version(attrs.get("gene_id", ""))
            if not gene_id:
                continue
            annotations[gene_id] = {
                "symbol": attrs.get("gene_name", gene_id),
                "biotype": attrs.get("gene_type", attrs.get("gene_biotype", "")),
            }
    if not annotations:
        raise ValueError(f"No gene annotations could be parsed from {path}")
    return annotations


def load_cached_dataset(
    data_dir: str | Path,
    assay: str,
    outcome: str,
    quantification: str,
    gtf_path: str | Path | None = None,
    *,
    annotations: dict[str, dict[str, str]] | None = None,
) -> tuple[AnalysisDataset, dict[str, dict[str, str]]]:
    """Load cached inputs and align one unique expression row per mouse."""

    assay = assay.lower()
    quantification = quantification.lower()
    if assay not in PHENOTYPE_FILES:
        raise ValueError(f"Unknown assay {assay!r}")
    if quantification not in RNA_FILES:
        raise ValueError(f"Unknown quantification {quantification!r}")

    root = Path(data_dir)
    metadata = pd.read_csv(root / "metadata_255.csv")
    phenotype = pd.read_csv(root / PHENOTYPE_FILES[assay])
    counts = pd.read_csv(root / RNA_FILES[quantification])

    if outcome not in phenotype.columns:
        available = ", ".join(map(str, phenotype.columns))
        raise ValueError(f"Outcome {outcome!r} is absent; available columns: {available}")

    if "Source Name" not in phenotype.columns:
        if assay != "tunel" or "Sample_Name" not in phenotype.columns:
            raise ValueError("Phenotype table has no usable biological subject identifier")
        phenotype = phenotype.copy()
        phenotype["Source Name"] = phenotype["Sample_Name"].astype(str).str.split("_").str[0]

    phenotype_values = phenotype[["Source Name", outcome]].copy()
    phenotype_values[outcome] = pd.to_numeric(phenotype_values[outcome], errors="coerce")
    phenotype_values = phenotype_values.dropna(subset=[outcome])
    if not np.isfinite(phenotype_values[outcome]).all():
        raise ValueError("Phenotype values must be finite")
    within_subject_unique = phenotype_values.groupby("Source Name")[outcome].nunique()
    if (within_subject_unique > 1).any():
        offenders = list(within_subject_unique[within_subject_unique > 1].index)
        raise ValueError(f"Multiple conflicting {outcome} values for subjects: {offenders}")
    phenotype_values = phenotype_values.drop_duplicates("Source Name")

    gene_column = counts.columns[0]
    counts[gene_column] = counts[gene_column].astype(str).map(_strip_gene_version)
    measurements = counts.iloc[:, 1:].to_numpy(dtype=float)
    if not np.isfinite(measurements).all() or np.any(measurements < 0):
        raise ValueError("RNA counts must be finite and nonnegative")
    counts = counts.groupby(gene_column, as_index=False).sum(numeric_only=True)

    required_meta = {"Source Name", "Sample Name", "Factor Value[Spaceflight]"}
    missing_meta = required_meta - set(metadata.columns)
    if missing_meta:
        raise ValueError(f"Metadata is missing columns: {sorted(missing_meta)}")

    sample_columns = set(counts.columns[1:])
    aligned = metadata[
        metadata["Sample Name"].isin(sample_columns)
        & metadata["Source Name"].isin(set(phenotype_values["Source Name"]))
    ].copy()
    aligned = aligned.merge(phenotype_values, on="Source Name", how="inner", validate="many_to_one")

    if aligned["Sample Name"].duplicated().any():
        raise ValueError("An RNA sample maps to multiple metadata rows")
    conditions = set(aligned["Factor Value[Spaceflight]"])
    if conditions != {"Space Flight", "Ground Control"}:
        raise ValueError(f"Expected both spaceflight conditions, found {conditions}")
    duplicate_subjects = aligned["Source Name"].duplicated(keep=False)
    if duplicate_subjects.any():
        duplicate_rows = aligned.loc[duplicate_subjects, ["Source Name", "Sample Name"]]
        raise ValueError(
            "More than one RNA sample maps to a biological subject:\n"
            + duplicate_rows.to_string(index=False)
        )

    aligned = aligned.sort_values("Sample Name").reset_index(drop=True)
    if len(aligned) < 8:
        raise ValueError(f"Only {len(aligned)} aligned biological subjects were found")

    gene_ids = counts[gene_column].astype(str).to_numpy()
    expression = counts[aligned["Sample Name"].tolist()].to_numpy(dtype=float).T

    if gtf_path is not None:
        if annotations is not None:
            raise ValueError("Pass either a GTF path or parsed annotations")
        annotations = parse_gtf_annotations(gtf_path)
    if annotations is not None:
        protein_mask = np.array(
            [annotations.get(gene, {}).get("biotype") == "protein_coding" for gene in gene_ids]
        )
        if protein_mask.sum() < 100:
            raise ValueError(
                f"Only {int(protein_mask.sum())} count features matched protein-coding GTF genes"
            )
        expression = expression[:, protein_mask]
        gene_ids = gene_ids[protein_mask]

    sample_table = pd.DataFrame(
        {
            "sample_name": aligned["Sample Name"].astype(str),
            "source_name": aligned["Source Name"].astype(str),
            "condition_label": aligned["Factor Value[Spaceflight]"].astype(str),
            "condition": (
                aligned["Factor Value[Spaceflight]"].astype(str) == "Space Flight"
            ).astype(int),
            "outcome": aligned[outcome].astype(float),
        }
    )
    if sample_table["source_name"].nunique() != len(sample_table):
        raise AssertionError("Biological subject IDs are not unique after alignment")

    dataset = AnalysisDataset(
        assay=assay,
        outcome=outcome,
        quantification=quantification,
        expression=expression,
        gene_ids=tuple(map(str, gene_ids)),
        sample_table=sample_table,
    )
    return dataset, annotations or {}


def _expression_pipeline(model: BaseEstimator, cache_dir: str | Path | None) -> Pipeline:
    return Pipeline(
        steps=[
            ("low_count", LowCountFilter(threshold=100.0, max_low_fraction=0.8)),
            ("log_cpm", LogCPM()),
            ("select", AdaptiveSelectKBest(k=5)),
            ("scale", StandardScaler()),
            ("model", model),
        ],
        memory=None if cache_dir is None else str(cache_dir),
    )


def _model_specs(seed: int) -> dict[str, tuple[BaseEstimator, dict[str, list[Any]]]]:
    feature_grid = [3, 5, 8]
    return {
        "ridge": (
            Ridge(),
            {"select__k": feature_grid, "model__alpha": list(np.logspace(-4, 4, 9))},
        ),
        "lasso": (
            Lasso(max_iter=100_000, random_state=seed),
            {"select__k": feature_grid, "model__alpha": list(np.logspace(-4, 2, 7))},
        ),
        "elasticnet": (
            ElasticNet(max_iter=100_000, random_state=seed),
            {
                "select__k": feature_grid,
                "model__alpha": list(np.logspace(-4, 2, 7)),
                "model__l1_ratio": [0.1, 0.5, 0.9],
            },
        ),
        "svr": (
            SVR(kernel="linear"),
            {
                "select__k": feature_grid,
                "model__C": list(np.logspace(-3, 3, 7)),
                "model__epsilon": [0.01, 0.1, 0.5],
            },
        ),
        "linear": (LinearRegression(), {"select__k": feature_grid}),
    }


def _selected_features(
    fitted_pipeline: Pipeline,
    gene_ids: tuple[str, ...],
) -> tuple[list[str], np.ndarray]:
    low_support = fitted_pipeline.named_steps["low_count"].get_support()
    genes_after_low = np.asarray(gene_ids)[low_support]
    selected_support = fitted_pipeline.named_steps["select"].get_support()
    selected = list(map(str, genes_after_low[selected_support]))
    model = fitted_pipeline.named_steps["model"]
    coefficients = getattr(model, "coef_", np.full(len(selected), np.nan))
    coefficients = np.asarray(coefficients, dtype=float).reshape(-1)
    if coefficients.size != len(selected):
        coefficients = np.full(len(selected), np.nan)
    return selected, coefficients


def _safe_correlation(function, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2 or len(np.unique(y_pred)) < 2:
        return float("nan")
    return float(function(y_true, y_pred).statistic)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "pearson": _safe_correlation(pearsonr, y_true, y_pred),
        "spearman": _safe_correlation(spearmanr, y_true, y_pred),
    }


def _row_correlation(x, y):
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x * y).sum(axis=1) / np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))


def bootstrap_metric_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    seed: int,
    n_bootstrap: int = 2_000,
) -> dict[str, list[float]]:
    """Descriptive paired resampling of fixed out-of-fold predictions, without refitting."""
    if not n_bootstrap:
        return {}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(y_true), (n_bootstrap, len(y_true)))
    x, y = y_true[indices], y_pred[indices]
    keep = np.ptp(x, axis=1) > 0
    x, y = x[keep], y[keep]
    if not len(x):
        return {}
    err = x - y
    metrics = {
        "r2": 1 - (err**2).sum(axis=1) / ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=1),
        "rmse": np.sqrt((err**2).mean(axis=1)),
        "mae": np.abs(err).mean(axis=1),
        "pearson": _row_correlation(x, y),
        "spearman": _row_correlation(rankdata(x, axis=1), rankdata(y, axis=1)),
    }
    for key in ("pearson", "spearman"):
        metrics[key][np.ptp(y, axis=1) == 0] = np.nan
    return {
        key: np.quantile(values[np.isfinite(values)], [0.025, 0.975]).tolist()
        for key, values in metrics.items()
        if np.isfinite(values).any()
    }


def permutation_pvalue(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    seed: int,
    n_permutations: int = 5_000,
) -> float:
    """Fixed-prediction rank shuffle diagnostic, not a permutation test of the pipeline."""
    if not n_permutations or min(np.ptp(y_true), np.ptp(y_pred)) == 0:
        return float("nan")
    # Norms are invariant under permutation. Half-rank dot products count ties exactly.
    x, y = rankdata(y_true), rankdata(y_pred)
    x -= x.mean()
    y -= y.mean()
    rng = np.random.default_rng(seed)
    shuffled = rng.permuted(np.broadcast_to(x, (n_permutations, len(x))), axis=1)
    extreme = np.count_nonzero(np.abs(shuffled @ y) >= abs(x @ y))
    return float((extreme + 1) / (n_permutations + 1))


def _baseline_predictions(y: np.ndarray, condition: np.ndarray) -> dict[str, np.ndarray]:
    mean_predictions = np.zeros_like(y, dtype=float)
    condition_predictions = np.zeros_like(y, dtype=float)
    for train_idx, test_idx in LeaveOneOut().split(y):
        mean_predictions[test_idx] = np.mean(y[train_idx])
        condition_model = LinearRegression().fit(condition[train_idx, None], y[train_idx])
        condition_predictions[test_idx] = condition_model.predict(condition[test_idx, None])
    return {"mean_baseline": mean_predictions, "condition_baseline": condition_predictions}


def _fit_outer_fold(model, grid, X, y, condition, train, test, split_seed, adjust, gene_ids):
    """Reuse a fitted transformation only within a single inner split and feature count.

    Preserve GridSearchCV candidate order, mean fold MAE and first-candidate tie
    rule. Refit the original pipeline on the full outer training set.
    """
    candidates = list(ParameterGrid(grid))
    inner = KFold(n_splits=min(5, len(train)), shuffle=True, random_state=split_seed)
    losses = np.empty((len(candidates), inner.n_splits))
    convergence = np.zeros_like(losses, dtype=bool)
    for j, (fit, valid) in enumerate(inner.split(train)):
        fit, valid = train[fit], train[valid]
        target, offset = y[fit], 0.0
        if adjust:
            baseline = LinearRegression().fit(condition[fit, None], target)
            target = target - baseline.predict(condition[fit, None])
            offset = baseline.predict(condition[valid, None])

        transformed = {}
        for k in grid["select__k"]:
            prep = _expression_pipeline(model, None)[:-1].set_params(select__k=k)
            transformed[k] = prep.fit_transform(X[fit], target), prep.transform(X[valid])
        for i, params in enumerate(candidates):
            a, b = transformed[params["select__k"]]
            kwargs = {
                key.removeprefix("model__"): v
                for key, v in params.items()
                if key.startswith("model__")
            }
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always", ConvergenceWarning)
                fitted = clone(model).set_params(**kwargs).fit(a, target)
            convergence[i, j] = _record_convergence(messages)
            losses[i, j] = np.mean(np.abs(y[valid] - (offset + fitted.predict(b))))

    if not np.isfinite(losses).all():
        raise ValueError("Non-finite inner-fold prediction errors")
    winner = losses.mean(axis=1).argmin()
    best = candidates[winner]
    pipeline = _expression_pipeline(model, None).set_params(**best)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always", ConvergenceWarning)
        if adjust:
            estimator = ConditionAdjustedRegressor(pipeline)
            X_fit = np.column_stack((condition[train], X[train]))
            X_test = np.column_stack((condition[test], X[test]))
            estimator.fit(X_fit, y[train])
            pipeline = estimator.expression_pipeline_
            prediction = estimator.predict(X_test)
            best = {f"expression_pipeline__{key}": val for key, val in best.items()}
        else:
            prediction = pipeline.fit(X[train], y[train]).predict(X[test])
    diagnostics = {
        "inner_warnings": int(convergence.sum()),
        "winning_inner_warnings": int(convergence[winner].sum()),
        "outer_warning": _record_convergence(messages),
    }
    genes, coefficients = _selected_features(pipeline, gene_ids)
    return (
        prediction[0],
        {key: _json_value(v) for key, v in best.items()},
        genes,
        coefficients,
        diagnostics,
    )


def _record_convergence(messages):
    failed = False
    for item in messages:
        if issubclass(item.category, ConvergenceWarning):
            failed = True
        else:
            warnings.warn(item.message, stacklevel=2)
    return failed


def evaluate_dataset(
    dataset: AnalysisDataset,
    annotations: dict[str, dict[str, str]],
    *,
    seed: int = 2026,
    adjust_condition: bool = False,
    n_jobs: int = 1,
    cache_dir: str | Path | None = None,
    n_bootstrap: int = 2_000,
    n_permutations: int = 5_000,
) -> dict[str, Any]:
    """Generate one outer prediction per mouse. cache_dir is accepted for compatibility."""
    if min(n_bootstrap, n_permutations) < 0:
        raise ValueError("Resampling counts must be nonnegative")

    X_expression = np.asarray(dataset.expression, dtype=float)
    y = dataset.y
    condition = dataset.condition
    outer = LeaveOneOut()
    model_outputs: dict[str, Any] = {}

    for model_index, (model_name, (model, grid)) in enumerate(_model_specs(seed).items()):
        predictions = np.zeros(len(y), dtype=float)
        fold_parameters: list[dict[str, Any]] = []
        selected_counts: Counter[str] = Counter()
        selected_coefficients: dict[str, list[float]] = defaultdict(list)

        folds = Parallel(n_jobs=n_jobs)(
            delayed(_fit_outer_fold)(
                model,
                grid,
                X_expression,
                y,
                condition,
                train,
                test,
                seed + fold + model_index * 1_000,
                adjust_condition,
                dataset.gene_ids,
            )
            for fold, (train, test) in enumerate(outer.split(X_expression))
        )
        convergence = []
        for fold, (prediction, params, selected, coefficients, diagnostics) in enumerate(folds):
            predictions[fold] = prediction
            fold_parameters.append(params)
            convergence.append(diagnostics)
            for gene, coefficient in zip(selected, coefficients, strict=True):
                selected_counts[gene] += 1
                if np.isfinite(coefficient):
                    selected_coefficients[gene].append(float(coefficient))

        stability = []
        for gene, count in selected_counts.most_common():
            annotation = annotations.get(gene, {})
            coefficients = selected_coefficients.get(gene, [])
            stability.append(
                {
                    "gene_id": gene,
                    "gene_symbol": annotation.get("symbol", gene),
                    "selected_folds": int(count),
                    "nonzero_coefficient_folds": int(np.count_nonzero(coefficients)),
                    "selection_frequency": float(count / len(y)),
                    "median_coefficient": (
                        float(np.median(coefficients)) if coefficients else None
                    ),
                }
            )

        model_outputs[model_name] = {
            "predictions": predictions.tolist(),
            "metrics": regression_metrics(y, predictions),
            "metric_95ci": bootstrap_metric_intervals(
                y, predictions, seed + model_index, n_bootstrap=n_bootstrap
            ),
            "fixed_prediction_shuffle_p": permutation_pvalue(
                y, predictions, seed + model_index, n_permutations=n_permutations
            ),
            "best_parameters_by_outer_fold": fold_parameters,
            "convergence_by_outer_fold": convergence,
            "feature_stability": stability,
        }

    baseline_outputs: dict[str, Any] = {}
    for baseline_index, (name, predictions) in enumerate(
        _baseline_predictions(y, condition).items()
    ):
        baseline_outputs[name] = {
            "predictions": predictions.tolist(),
            "metrics": regression_metrics(y, predictions),
            "metric_95ci": bootstrap_metric_intervals(
                y, predictions, seed + 10_000 + baseline_index, n_bootstrap=n_bootstrap
            ),
            "fixed_prediction_shuffle_p": permutation_pvalue(
                y,
                predictions,
                seed + 10_000 + baseline_index,
                n_permutations=n_permutations,
            ),
        }

    stable_models_by_gene: dict[str, list[str]] = defaultdict(list)
    for model_name, output in model_outputs.items():
        for row in output["feature_stability"]:
            if row["selection_frequency"] >= 0.5:
                stable_models_by_gene[row["gene_id"]].append(model_name)
    consensus = []
    for gene, models in stable_models_by_gene.items():
        if len(models) >= 2:
            consensus.append(
                {
                    "gene_id": gene,
                    "gene_symbol": annotations.get(gene, {}).get("symbol", gene),
                    "stable_models": sorted(models),
                    "n_stable_models": len(models),
                }
            )
    consensus.sort(key=lambda row: (-row["n_stable_models"], row["gene_symbol"]))

    return {
        "analysis": {
            "assay": dataset.assay,
            "outcome": dataset.outcome,
            "quantification": dataset.quantification,
            "condition_adjusted": adjust_condition,
            "n_biological_subjects": len(y),
            "n_expression_features": X_expression.shape[1],
            "outer_validation": "leave-one-biological-subject-out",
            "inner_selection_metric": "mean_absolute_error",
            "seed": seed,
            "code_sha256": _sha256(Path(__file__)),
            "bootstrap": n_bootstrap,
            "permutations": n_permutations,
            "resampling": "Descriptive only. Predictions held fixed, no refitting.",
            "consensus": "Screened in >=50% of outer folds for >=2 models, including zero coefficients.",
        },
        "sample_table": dataset.sample_table.to_dict(orient="records"),
        "models": model_outputs,
        "baselines": baseline_outputs,
        "consensus_genes": consensus,
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _json_safe(value: Any) -> Any:
    """Recursively replace NumPy scalars and non-finite floats for strict JSON."""

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_analysis_outputs(
    result: dict[str, Any],
    output_dir: str | Path,
    data_dir: str | Path,
    gtf_path: str | Path | None = None,
) -> None:
    """Write machine-readable results, diagnostics, and a small QA figure."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.json").unlink(missing_ok=True)

    analysis = result["analysis"]
    sample_table = pd.DataFrame(result["sample_table"])
    predictions = sample_table.copy()
    performance_rows = []
    for family in ("baselines", "models"):
        for name, details in result[family].items():
            predictions[f"prediction__{name}"] = details["predictions"]
            performance_rows.append(
                {
                    "type": family[:-1],
                    "name": name,
                    **details["metrics"],
                    "fixed_prediction_shuffle_p": details["fixed_prediction_shuffle_p"],
                }
            )
    predictions.to_csv(output / "outer_predictions.csv", index=False)
    pd.DataFrame(performance_rows).to_csv(output / "performance.csv", index=False)

    stability_rows = []
    for model_name, details in result["models"].items():
        for row in details["feature_stability"]:
            stability_rows.append({"model": model_name, **row})
    pd.DataFrame(stability_rows).to_csv(output / "gene_stability.csv", index=False)
    pd.DataFrame(
        result["consensus_genes"],
        columns=["gene_id", "gene_symbol", "stable_models", "n_stable_models"],
    ).to_csv(output / "consensus_genes.csv", index=False)

    data_root = Path(data_dir)
    source_files = [
        data_root / "metadata_255.csv",
        data_root / PHENOTYPE_FILES[analysis["assay"]],
        data_root / RNA_FILES[analysis["quantification"]],
    ]
    if gtf_path is not None:
        source_files.append(Path(gtf_path))
    manifest = {
        "analysis": analysis,
        "source_files": [
            {"name": path.name, "sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in source_files
        ],
    }
    with (output / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    _plot_predictions(predictions, output / "predicted_vs_observed.png")
    temporary = output / "analysis.json.tmp"
    temporary.write_text(json.dumps(_json_safe(result), indent=2, allow_nan=False))
    temporary.replace(output / "analysis.json")


def _plot_predictions(predictions: pd.DataFrame, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prediction_columns = [column for column in predictions if column.startswith("prediction__")]
    ncols = 3
    nrows = math.ceil(len(prediction_columns) / ncols)
    figure, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 4.0 * nrows), squeeze=False)
    observed = predictions["outcome"].to_numpy()
    colors = np.where(predictions["condition"].to_numpy() == 1, "#c73e1d", "#2d5f8b")
    lower = float(min(observed.min(), predictions[prediction_columns].min().min()))
    upper = float(max(observed.max(), predictions[prediction_columns].max().max()))
    for axis, column in zip(axes.ravel(), prediction_columns, strict=False):
        predicted = predictions[column].to_numpy()
        axis.scatter(observed, predicted, c=colors, edgecolor="white", linewidth=0.6, s=48)
        axis.plot([lower, upper], [lower, upper], linestyle="--", color="0.5", linewidth=1)
        axis.set_title(column.replace("prediction__", ""))
        axis.set_xlabel("Observed")
        axis.set_ylabel("Outer-fold prediction")
    for axis in axes.ravel()[len(prediction_columns) :]:
        axis.axis("off")
    figure.suptitle(
        "Leave-one-mouse-out predictions     •     Blue = ground     /     Orange = flight"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
