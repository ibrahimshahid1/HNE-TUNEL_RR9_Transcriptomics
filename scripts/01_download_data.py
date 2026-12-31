#!/usr/bin/env python3
"""Cache the six RR-9 inputs. Read only the required table from NASA's ISA archive."""

import argparse
import gzip
import io
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from zipfile import ZipFile

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import GTF_FILENAME, GTF_URL, OSDR_BASE_URL  # noqa: E402
from src.corrected_analysis import PHENOTYPE_FILES, RNA_FILES  # noqa: E402


def osdr(study, filename):
    return f"{OSDR_BASE_URL}/OSD-{study}/download?source=datamanager&file={filename}"


MART_FILE = "biomart_mouse_jun2026.tsv"
MART_QUERY = (
    '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>'
    '<Query virtualSchemaName="default" formatter="TSV" header="0" uniqueRows="1" '
    'count="" datasetConfigVersion="0.6"><Dataset name="mmusculus_gene_ensembl" interface="default">'
    '<Attribute name="ensembl_gene_id"/><Attribute name="external_gene_name"/>'
    '<Attribute name="gene_biotype"/></Dataset></Query>'
)
SOURCES = {
    "metadata_255.csv": osdr(255, "OSD-255_metadata_OSD-255-ISA.zip"),
    **{filename: osdr(255, f"GLDS-{filename}") for filename in RNA_FILES.values()},
    PHENOTYPE_FILES["hne"]: osdr(
        557, "LSDS-1_immunostaining_microscopy_HNEtr_Transformed_Reusable_Results.csv"
    ),
    PHENOTYPE_FILES["tunel"]: osdr(568, "LSDS-5_immunostaining_microscopy_TUNELtr_TRANSFORMED.csv"),
    GTF_FILENAME: GTF_URL,
}


def validate(path, name):
    if name == MART_FILE:
        table = pd.read_csv(path, sep="\t", header=None)
        if table.shape[1] != 3 or (table[2] == "protein_coding").sum() < 20000:
            raise ValueError("Incomplete mouse biotypes from BioMart")
        return
    if name == GTF_FILENAME:
        with gzip.open(path, "rb") as handle:
            if b"GRCm39" not in handle.read(4096):
                raise ValueError("Expected GRCm39 mouse GTF")
            while handle.read(1 << 20):
                pass  # Also check the gzip trailer for truncation.
        return
    columns = {
        "metadata_255.csv": {"Source Name", "Sample Name", "Factor Value[Spaceflight]"},
        PHENOTYPE_FILES["hne"]: {"Source Name", "denEC", "sumEC"},
        PHENOTYPE_FILES["tunel"]: {"Sample_Name", "Density_EC"},
    }.get(name, {"GSM3932693", "GSM3932708"})
    table = pd.read_csv(path)
    if not columns.issubset(table) or table.empty:
        raise ValueError(f"Unexpected or empty RR-9 table for {name}")
    if name in RNA_FILES.values() and len(table) != 56840:
        raise ValueError(f"Unexpected OSD-255 gene count for {name}, got {len(table)}")


def download(session, directory, name, url):
    destination = directory / name
    if destination.exists():
        validate(destination, name)
        print(f"Verified cache  {name}", flush=True)
        return
    print(f"Downloading     {name}", flush=True)
    with NamedTemporaryFile(dir=directory, delete=False) as fp:
        tmp = Path(fp.name)
    try:
        with session.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            if name == "metadata_255.csv":
                with ZipFile(io.BytesIO(response.content)) as archive:
                    with archive.open("s_OSD-255.txt") as stream:
                        pd.read_csv(stream, sep="\t").to_csv(tmp, index=False)
            else:
                with tmp.open("wb") as out:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        out.write(chunk)
        validate(tmp, name)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--include-normalized", action="store_true", help="Also get legacy counts")
    parser.add_argument(
        "--with-biomart",
        action="store_true",
        help="Also cache the June 2026 Ensembl mouse biotypes for notebook replay",
    )
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    sources = SOURCES.copy()
    if args.with_biomart:
        sources[MART_FILE] = "https://jun2026.archive.ensembl.org/biomart/martservice?" + urlencode(
            {"query": MART_QUERY}
        )
    if args.include_normalized:
        name = "255_rna_seq_Normalized_Counts.csv"
        sources[name] = osdr(255, "GLDS-" + name)
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for name, url in sources.items():
            download(session, args.data_dir, name, url)


if __name__ == "__main__":
    main()
