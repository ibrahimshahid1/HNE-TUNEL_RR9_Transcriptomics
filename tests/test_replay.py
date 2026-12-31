"""Regression checks for the deliberately historical notebook replay only."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from scripts import replay_notebook as replay


def test_union_exon_lengths_ignore_duplicates_and_non_coding_genes(tmp_path):
    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        '1\tt\tgene\t1\t50\t.\t+\t.\tgene_id "A"; gene_biotype "protein_coding";\n'
        '1\tt\texon\t1\t5\t.\t+\t.\tgene_id "A";\n'
        '1\tt\texon\t1\t5\t.\t+\t.\tgene_id "A";\n'
        '1\tt\texon\t3\t7\t.\t+\t.\tgene_id "A";\n'
        '1\tt\texon\t12\t13\t.\t+\t.\tgene_id "A";\n'
        '1\tt\tgene\t1\t50\t.\t+\t.\tgene_id "B"; gene_biotype "lncRNA";\n'
        '1\tt\texon\t1\t5\t.\t+\t.\tgene_id "B";\n'
    )
    assert replay.coding_lengths(gtf).to_dict() == {"A": 9}


def test_replay_preserves_the_notebook_scaling_expression():
    counts = np.array([[1, 2], [3, 2]])
    lengths = np.array([10, 20])
    expected = np.array([[-125000, 125000], [125000, -125000]]) + 0.01 / 125000.01
    np.testing.assert_allclose(replay.notebook_transform(counts, lengths), expected)
    np.testing.assert_array_equal(replay.notebook_transform(counts[:1], lengths), [[1, 1]])


def test_overlap_tracks_the_winning_fit_and_initial_split(monkeypatch):
    monkeypatch.setattr(replay, "models", lambda seed: {"linear": (LinearRegression(), None)})
    monkeypatch.setattr(
        replay, "mutual_info_regression", lambda x, y, random_state: np.arange(x.shape[1])
    )
    rng = np.random.default_rng(2)
    rows = pd.DataFrame(
        {
            "Source Name": np.repeat(np.arange(11), 2),
            "quantification": ["rsem", "star"] * 11,
            "denEC": np.repeat(rng.uniform(size=11), 2),
        }
    )
    matrix = pd.DataFrame(rng.poisson(500, size=(22, 1001)))
    score, predictions = next(replay.replay_split("hne", 2, rows, matrix, np.ones(1001)))
    train, test = train_test_split(np.arange(22), test_size=0.30, random_state=2)
    omitted = [int(i) for i in score["omitted_rows"].split(",")]
    fit = np.setdiff1d(train, omitted)
    assert len(fit) == 13
    assert score["n_overlap_split"] == 7
    np.testing.assert_array_equal(predictions.source_name, test // 2)
    np.testing.assert_array_equal(predictions.overlap_fit, np.isin(test // 2, fit // 2))
    assert score["n_overlap_fit"] == predictions.overlap_fit.sum()


def test_both_assays_pair_samples_and_keep_the_notebook_count_boundary(tmp_path):
    pd.DataFrame({"Source Name": ["F1", "GC2"], "Sample Name": ["Z", "A"]}).to_csv(
        tmp_path / "metadata_255.csv", index=False
    )
    pd.DataFrame({"Source Name": ["F1", "GC2"], "denEC": [12, 13]}).to_csv(
        tmp_path / "phenotype_hne.csv", index=False
    )
    pd.DataFrame({"Sample_Name": ["F1_eye", "GC2_eye"], "Density_EC": [12, 13]}).to_csv(
        tmp_path / "phenotype_tunel.csv", index=False
    )
    for filename in replay.RNA_FILES.values():
        pd.DataFrame({"Z": [100, 102], "A": [99, 101]}, index=["coding", "excluded"]).to_csv(
            tmp_path / filename
        )
    for assay in replay.OUTCOMES:
        rows, counts, lengths = replay.paired_rows(tmp_path, assay, pd.Series({"coding": 1000}))
        assert rows["Source Name"].tolist() == ["GC2", "GC2", "F1", "F1"]
        assert rows[replay.OUTCOMES[assay]].tolist() == [13, 13, 12, 12]
        assert rows.groupby("Source Name")["quantification"].nunique().tolist() == [2, 2]
        assert counts["coding"].tolist() == [99, 99, 100, 100]
        assert lengths.tolist() == [1000]


def test_saved_comparison_checks_label_and_mouse_overlap(tmp_path):
    key = dict(assay="hne", outcome="denEC", seed=2, model="linear")
    scores = pd.DataFrame([{**key, "r2": 0.899, "rmse": 0.231, "retained": False}])
    predictions = pd.DataFrame([{**key, "test_row": 0, "observed": 10.2, "overlap_split": True}])
    pd.DataFrame(
        [{**key, "test_r2_printed": 0.90, "test_rmse_printed": 0.23, "retained_test_r2": 0.902}]
    ).to_csv(tmp_path / "scores.csv", index=False)
    pd.DataFrame(
        [{**key, "test_row": 0, "observed_printed": 10.2, "counterpart_in_initial_train": True}]
    ).to_csv(tmp_path / "predictions.csv", index=False)
    joined = replay.check_saved_outputs(predictions, scores, tmp_path)
    assert joined.r2_matches_printed.all()
    assert joined.rmse_matches_printed.all()
    assert not joined.retention_matches.any()
    with pytest.raises(ValueError, match="outcomes"):
        replay.check_saved_outputs(predictions.assign(observed=10.3), scores, tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        replay.check_saved_outputs(predictions.assign(overlap_split=False), scores, tmp_path)


def test_notebook_majority_and_seed_two_filter():
    scores = pd.DataFrame(
        [
            dict(
                assay="tunel",
                seed=2,
                model="linear",
                retained=False,
                selected_genes="Z",
                signed_genes="A",
            ),
            *[
                dict(
                    assay="tunel",
                    seed=64,
                    model=model,
                    retained=True,
                    selected_genes="A,B,C" if model != "svr" else "A,B",
                    signed_genes="A,B,C",
                )
                for model in ["linear", "elasticnet", "svr"]
            ],
        ]
    )
    genes = replay.consensus(scores).set_index("gene_symbol")
    assert genes.in_final_set.to_dict() == {"A": True, "B": False}
    assert set(genes.majority_seeds) == {"64"}


def test_archive_biotype_and_gtf_length_are_separate_inputs(tmp_path):
    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        '1\tt\tgene\t1\t50\t.\t+\t.\tgene_id "A"; gene_biotype "lncRNA";\n'
        '1\tt\texon\t3\t7\t.\t+\t.\tgene_id "A";\n'
    )
    archive = tmp_path / "mouse.tsv"
    archive.write_text("A\tGeneA\tprotein_coding\n")
    assert replay.coding_lengths(gtf).empty
    assert replay.coding_lengths(gtf, archive).to_dict() == {"A": 5}
