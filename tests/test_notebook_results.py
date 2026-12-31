import hashlib
import json

import pandas as pd
import pytest

from scripts.extract_notebook_results import extract


@pytest.fixture
def saved_cells():
    """Two paired-outcome experiments with retained scores rounded to 0.90."""
    log, votes, retained = [], [], {}
    for assay, endpoint in [("hne", "denEC"), ("tunel", "Density_EC")]:
        log.extend(
            [
                f"running experiment:  {assay}",
                "y vals =  [1 1 3 3 5 5 7 7]",
                f"running experiment of key:  data_{endpoint}_r2_flags_{assay}_2",
            ]
        )
        for label, name, cv in [
            ("LINEAR REGRESSION", "lr", "linear regression"),
            ("SVR", "svm", "svr"),
            ("RIDGE", "ridge", "ridge"),
            ("EN", "elastic", "elastic"),
            ("LASSO", "lasso", "lasso"),
        ]:
            keep = name in {"lr", "svm", "ridge"}
            retained[f"{name}_{assay}_2"] = {"test_r2": 0.904} if keep else {}
            if name != "lr":
                log.append(f"{cv} best {'C' if name == 'svm' else 'alpha'}:  10.0")
            log.extend(
                [
                    f"average {cv} kfold train score:  -0.4",
                    f"{label} test root Mean Squared Error (RMSE): {'0.29' if keep else '1.15'}",
                    f"{label} test R-squared (R2 Score): {'0.90' if keep else '-0.50'}",
                    "        test       pred",
                    "0  1  1.505964" if keep else "0  1  3",
                    "1  1  1",
                    "2  3  3",
                ]
            )
        log.append(f"{{'{endpoint}': {{'t-test p-value': 0.03}}}}")
        votes.extend(
            [
                f"experiment:  {assay}",
                "seed:  2",
                "model genes:  {'lr': {'X'}, 'ridge': {'X'}, 'svm': {'X'}, 'lasso': set(), 'elastic': set()}",
                "majority genes:  {'X'}",
                "intersection genes:  set()",
            ]
        )
    return {
        55: "\n".join(log),
        56: "\n".join(votes),
        57: "{'hne': {'X'}, 'tunel': {'X'}}",
        59: repr(retained),
        64: "[]",
        66: "['X']",
        68: "[]",
        70: "[]",
        71: "{'X'}",
        72: "set()",
    }


def write_notebook(tmp_path, saved_cells):
    cells = [{} for _ in range(73)]
    for index, text in saved_cells.items():
        cells[index] = {
            "source": ["raise AssertionError('must not execute')"],
            "outputs": [{"name": "stdout", "text": text.splitlines(keepends=True)}],
        }
    path = tmp_path / "test.ipynb"
    path.write_text(json.dumps({"cells": cells}))
    return path


def test_extract_saved_scores_paired_rows_and_gene_sets(tmp_path, saved_cells):
    source = write_notebook(tmp_path, saved_cells)
    extract(source, tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["notebook_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    scores = pd.read_csv(tmp_path / "scores.csv")
    assert len(scores) == 10
    assert json.loads(scores.loc[scores.model == "svr", "best_params"].iloc[0]) == {"C": 10.0}
    assert scores.retained_test_r2.dropna().tolist() == [0.904] * 6
    assert summary["assays"]["hne"]["retained"] == 3
    assert summary["assays"]["hne"]["mae_with_training_counterpart"] == 0
    assert summary["assays"]["hne"]["mae_without_training_counterpart"] > 0
    assert pd.read_csv(tmp_path / "splits.csv").test_rows_with_training_counterpart.tolist() == [
        1,
        1,
    ]
    assert pd.read_csv(tmp_path / "consensus_genes.csv").in_final_set.tolist() == [True, False]


@pytest.mark.parametrize(
    "cell,old,new",
    [
        (55, "0  1  1.505964", "0  1  2.5"),
        (55, "1 1 3 3", "1 2 3 3"),
        (56, "majority genes:  {'X'}", "majority genes:  set()"),
        (59, "0.904", "0.900"),
        (66, "['X']", "[]"),
        (71, "{'X'}", "arbitrary_call()"),
    ],
)
def test_reject_inconsistent_or_nonliteral_output(tmp_path, saved_cells, cell, old, new):
    saved_cells[cell] = saved_cells[cell].replace(old, new)
    with pytest.raises(ValueError):
        extract(write_notebook(tmp_path, saved_cells), tmp_path)
    assert not (tmp_path / "scores.csv").exists()
