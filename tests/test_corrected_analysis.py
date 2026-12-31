import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import src.corrected_analysis as corrected


def test_legacy_snapshot_matches_author_file_when_available():
    snapshot = Path("legacy/rr9_final_notebook_for_v2.py")
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == (
        "2e98b35f4a5477066b84756b8a710e9eaa86abe9b939af9934ab2f5b18e03249"
    )


def test_low_count_filter_learns_support_from_training_only():
    train = np.array([[0, 200], [0, 300], [0, 400], [200, 500]], dtype=float)
    test = np.array([[500, 600]], dtype=float)
    selector = corrected.LowCountFilter(threshold=100, max_low_fraction=0.8).fit(train)
    assert selector.get_support().tolist() == [True, True]
    assert selector.transform(test).shape == (1, 2)


def test_log_cpm_is_per_sample_and_finite():
    counts = np.array([[1, 1], [10, 30]], dtype=float)
    transformed = corrected.LogCPM().fit_transform(counts)
    assert transformed.shape == counts.shape
    assert np.isfinite(transformed).all()
    np.testing.assert_allclose((2 ** transformed - 1).sum(axis=1), [1_000_000, 1_000_000])


def _write_fixture_data(root: Path, duplicate_subject=False):
    samples = [f"S{i:02d}" for i in range(8)]
    sources = [f"M{i:02d}" for i in range(8)]
    metadata = pd.DataFrame(
        {
            "Source Name": sources,
            "Sample Name": samples,
            "Factor Value[Spaceflight]": ["Ground Control"] * 4 + ["Space Flight"] * 4,
        }
    )
    if duplicate_subject:
        metadata.loc[1, "Source Name"] = metadata.loc[0, "Source Name"]
    metadata.to_csv(root / "metadata_255.csv", index=False)
    pd.DataFrame({"Source Name": sources, "denEC": np.arange(8.0)}).to_csv(
        root / "phenotype_hne.csv", index=False
    )
    pd.DataFrame({"Sample_Name": [f"{source}_x" for source in sources], "Density_EC": np.arange(8.0)}).to_csv(
        root / "phenotype_tunel.csv", index=False
    )
    counts = pd.DataFrame({"gene": ["ENSMUSG1", "ENSMUSG2", "ENSMUSG3"]})
    for index, sample in enumerate(samples):
        counts[sample] = [200 + index, 300 + index, 400 + index]
    counts.to_csv(root / "255_rna_seq_STAR_Unnormalized_Counts.csv", index=False)
    counts.to_csv(root / "255_rna_seq_RSEM_Unnormalized_Counts.csv", index=False)
    with gzip.open(root / "test.gtf.gz", "wt") as handle:
        for index in range(1, 4):
            handle.write(
                f'1\ttest\tgene\t1\t2\t.\t+\t.\tgene_id "ENSMUSG{index}"; '
                f'gene_name "Gene{index}"; gene_type "protein_coding";\n'
            )


def test_loader_returns_one_unique_row_per_mouse(tmp_path):
    _write_fixture_data(tmp_path)
    dataset, _ = corrected.load_cached_dataset(
        tmp_path, "hne", "denEC", "star", gtf_path=None
    )
    assert dataset.expression.shape == (8, 3)
    assert dataset.sample_table["source_name"].nunique() == 8


def test_loader_rejects_duplicate_biological_subjects(tmp_path):
    _write_fixture_data(tmp_path, duplicate_subject=True)
    with pytest.raises(ValueError, match="More than one RNA sample"):
        corrected.load_cached_dataset(tmp_path, "hne", "denEC", "star", gtf_path=None)


def test_outer_evaluation_predicts_each_mouse_once(monkeypatch, tmp_path):
    rng = np.random.default_rng(4)
    expression = rng.poisson(500, size=(8, 12)).astype(float)
    table = pd.DataFrame(
        {
            "sample_name": [f"S{i}" for i in range(8)],
            "source_name": [f"M{i}" for i in range(8)],
            "condition_label": ["Ground Control"] * 4 + ["Space Flight"] * 4,
            "condition": [0] * 4 + [1] * 4,
            "outcome": np.linspace(0, 7, 8),
        }
    )
    dataset = corrected.AnalysisDataset(
        "hne", "denEC", "star", expression, tuple(f"G{i}" for i in range(12)), table
    )
    monkeypatch.setattr(
        corrected,
        "_model_specs",
        lambda seed: {"linear": (LinearRegression(), {"select__k": [3]})},
    )
    result = corrected.evaluate_dataset(
        dataset,
        {},
        seed=1,
        cache_dir=tmp_path / "cache",
        n_bootstrap=20,
        n_permutations=20,
    )
    assert len(result["models"]["linear"]["predictions"]) == 8
    assert len(result["models"]["linear"]["best_parameters_by_outer_fold"]) == 8
