# Published notebook snapshot

`rr9_final_notebook_for_v2.py` is a byte-for-byte snapshot of the Python
notebook supplied by the paper author. It is retained for provenance and for
reproducing the historical analysis, including its known methodological
problems. It is not the repository's recommended analysis.

SHA-256:

```
2e98b35f4a5477066b84756b8a710e9eaa86abe9b939af9934ab2f5b18e03249
```

The exact historical settings are recorded in `published_notebook.json`.
Important legacy behaviors include treating STAR and RSEM quantifications of
the same biological sample as separate rows, selecting features before the
train/test split, and using the test set for RFE and permutation importance.
Those behaviors are preserved here only so the publication-era computation is
auditable. The corrected workflow under `src/corrected_analysis.py` does not
use them.
