# RR-9 retinal RNA and histological injury

Can retinal RNA expression predict endothelial 4-HNE or TUNEL density in a mouse excluded from training? This repository evaluates that question and replays the prediction and gene-selection steps of the supplied npj notebook.

[Four-page report](results/comparison/RR9-comparison.pdf) · [Interactive report](results/comparison/index.html) (open locally) · [All suite scores](results/corrected/suite_performance.csv) · [Paper and notebook comparison](results/comparison/models.csv) · [Gene membership](results/comparison/gene_membership.csv)

## Findings on the matched mice

The notebook scores are reproducible. They measure performance on held-out rows, with biological overlap in every split. At both maximum scores (HNE 0.99886 and TUNEL 0.99624), **every test mouse was also represented in the fitted model**. The RNA-only models gave much lower scores when a whole mouse was excluded.

| Density | Mice (flight / ground) | Saved notebook median test R² | Fits above 0.9 | Condition-only R² | Highest RNA-only R² | Highest adjusted R² |
|---|---:|---:|---:|---:|---:|---:|
| 4-HNE `denEC` | 11 (6 / 5) | 0.485 | 15 / 60 | −0.092 | −0.076 | 0.274 |
| TUNEL `Density_EC` | 12 (6 / 6) | 0.275 | 10 / 60 | 0.085 | 0.018 | 0.642 |

Notebook medians summarize rounded scores from five models and 12 splits. The last three columns use pooled leave-one-mouse-out predictions at seed 2026. Maxima across models and quantifications are descriptive, selected after evaluation. Differences cannot be attributed to one change in the pipeline.

For TUNEL, adding RNA to a flight-condition model reduced OLS mean absolute error from 12.92 to 8.21 (STAR) and 8.29 (RSEM). The corresponding R² values were 0.642 and 0.629. Across 12 alternative tuning seeds the medians fell to **0.207 and 0.516**. The RSEM result exceeded the condition baseline for all 12 seeds. Both quantifications use the same mice. For HNE, one mouse contributed 60–75% of the squared-error gain in the leading adjusted models. Treat both findings as exploratory.

## Reproduce

Use Python 3.12. From the repository root, create an environment and run all 12 subject-level analyses.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/01_download_data.py --with-biomart
python scripts/run_all.py --n-jobs 3 --resume
```

The download step checks cached files, reads just the metadata table from the NASA archive, and installs each file after validation. The six primary inputs suffice for the corrected suite. The optional BioMart archive is for the historical replay. Use a different `--data-dir` for a fresh download. Pass the same directory to the analysis scripts. No mounted Drive, notebook package installation or live gene queries are needed during fitting.

To run one configuration, or rebuild the comparisons from the supplied notebook, use the following commands. The extractor reads saved outputs as data. The replay is a separate Python implementation.

```bash
python scripts/06_run_corrected_analysis.py --assay hne --outcome denEC --quantification star --condition-adjusted --output-dir results/single
python scripts/extract_notebook_results.py ~/Downloads/rr9_notebook_npj.ipynb
python scripts/replay_notebook.py --biomart data/biomart_mouse_jun2026.tsv --notebook-dir results/notebook --genes
python scripts/check_seed_sensitivity.py --n-jobs 3
python scripts/compare_results.py
python -m pytest -q
ruff check .
```

The comparison script expects the complete seed-2026 suite and all preceding comparison inputs. It rebuilds the CSVs. The authored HTML and PDF describe the checked-in run. The HTML lets you switch metrics and inspect individual seed values. Downloaded inputs, user-supplied files, per-mouse outputs and intermediate artifacts stay local.

## Two prediction procedures

| Step | Supplied notebook and replay | Subject-level analysis |
|---|---|---|
| Unit | Stack RSEM and STAR, two rows per matched animal | One mouse per row. STAR and RSEM evaluated separately |
| Screen | Remove missing rows and low counts, use BioMart coding genes, choose 1,000 by mutual information using all labels | Start with 21,681 coding features. Within training splits discard genes with counts ≤100 in ≥80% of mice, use log₂(CPM + 1), select 3, 5 or 8 by F-test, then standardize |
| Transform | TPM on selected genes. Apply `(x - mean) + 0.01 / (sd + 0.01)` separately to train and test | CPM denominator from the retained library in each sample. Screen and scaling learned only from training mice |
| Validation | Random 70/30 row split, five-fold R² tuning where applicable, choose the best leave-two-out estimator without refitting | Leave one mouse out. Select by mean inner five-fold MAE. Refit on all outer training mice and predict the held-out animal |
| Models | OLS, Ridge, Lasso, Elastic net, linear SVR | Same five families with different grids. Compare with training-mean and condition-only baselines |
| Adjustment | None for the continuous target | Raw or condition-adjusted. Fit flight/ground means in each training split, model residuals from expression, add the two predictions |
| Genes | Test R² >0.9, test permutation importance and test RFE intersected with top signed coefficients. At least three votes within a seed, union across seeds, then first OLS coefficient list at seed 2 | Screened in at least half of outer folds for at least two families. All families share the same screen. Zero coefficients count as screened. Separate counts record nonzero weights |

The additional HNE `sumEC` analysis uses cell count in place of density. Group comparisons use one matched measurement per mouse. The original fixed-prediction bootstrap and rank shuffle are descriptive diagnostics. They do not refit the pipeline, so they cannot establish model significance. Even a leave-one-out mean predictor has perfect negative rank correlation for distinct outcomes.

## Evidence and limits

- [Casaletto et al., npj Microgravity 12, 102 (2026)](https://doi.org/10.1038/s41526-026-00625-w), Figs. 1–5, Tables 1–3. [Transcribed reference](legacy/paper_reference.json) records the paper's model names and exact gene symbols. The notebook's saved output is not assumed to be the run behind the paper.
- The paper describes a threshold of 50 or fewer transcripts in at least 80% of samples and z-scaling. The notebook uses counts below 100, with the gene-ID column included in the denominator, and the offset formula above. Table 3 shows 23,419 genes after missingness filtering and 10,389 after coding restriction. Saved outputs show 56,840 after missingness filtering and 10,390 / 10,426 after coding restriction for HNE / TUNEL.
- The supplied notebook's setup output shows scikit-learn 1.6.1. The paper specifies 1.7.2. With June 2026 BioMart biotypes and release 115 exon-union lengths, both environments reproduced the printed scores, predictions and both final gene sets. For TUNEL at seed 64, Elastic net RFE dropped *Rom1* in both replays. It still qualified at seed 255. The replay uses archived gene symbols in place of MyGene. Convergence warnings occurred in historical regularized fits. The corrected suite logged 24 warnings in non-winning inner candidates and none in selected fits.
- [NASA OSD-255](https://osdr.nasa.gov/bio/repo/data/studies/OSD-255) has 16 retinal RNA profiles. [OSD-557](https://osdr.nasa.gov/bio/repo/data/studies/OSD-557) matches F15–20 and GC15–19. [OSD-568](https://osdr.nasa.gov/bio/repo/data/studies/OSD-568) also matches GC20. [Ensembl archives](https://www.ensembl.org/info/website/archives/index.html) provide the mouse annotation releases. Using GTF 115 alone also for coding status excludes *Zfp660* and reproduces only 84/120 rounded R² values.
- The final notebook lists overlap the printed tables by 6/27 HNE and 11/11 TUNEL symbols. None of the primary mouse-level consensus screens intersect the corresponding published or final notebook lists. The selection rules differ. This comparison does not test the paper’s pathway enrichment or CRISP results, establish causal effects, or validate biomarkers in a new cohort.

## Files and provenance

- `src/corrected_analysis.py` contains alignment, filtering, grids, validation, metrics and output writers. The optimized search reuses transformed inputs only inside one training split and feature count. All 680 predictions and selected settings matched the original XPS commit `de39eec` on the six cached inputs.
- `results/corrected/<assay>__<outcome>__<quantification>__<mode>/` holds outer predictions, model scores, gene stability and consensus, the QA plot, strict JSON and input hashes. The suite defaults to 2,000 paired resamples and 5,000 fixed-prediction shuffles. Resume checks settings, software, code, source hashes and required outputs.
- `results/notebook/`, `results/replay/`, `results/sensitivity/` and `results/comparison/` separate saved outputs, refits, alternate seeds and comparisons. See [replay provenance](results/replay/manifest.json) and the [suite manifest](results/corrected/suite_manifest.json) for hashes and versions.
- [Legacy sources](legacy/README.md) include the pinned Python export and the former modular scripts 02–05 under `legacy/pipeline/`. They are excluded from the default analysis.
