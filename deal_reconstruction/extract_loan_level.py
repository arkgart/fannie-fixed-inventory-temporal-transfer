"""Extract one acquisition-time row per loan from the March 2026 MFLPD tape.

The source is a monthly panel.  This script deliberately keeps only fields
that are either acquisition-time covariates, documentary identifiers used for
holdout construction, or the Loss Sharing Type target.  No performance or
termination outcomes are read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent

USECOLS = [
    "Loan Number",
    "Acquisition Date",
    "Note Date",
    "Maturity Date at Acquisition",
    "Loan Acquisition UPB",
    "Amortization Type",
    "Interest Type",
    "Loan Product Type",
    "Original UPB",
    "Amortization Term",
    "Original Interest Rate",
    "Lien Position",
    "Transaction ID ",
    "Issue Date",
    "Loan Acquisition LTV",
    "Underwritten DSCR",
    "Underwritten DSCR Type",
    "Original Term",
    "Original I/O Term",
    "I/O End Date",
    "Loss Sharing Type",
    "Modified Loss Sharing Percentage",
    "Number of Properties at Acquisition",
    "Property Acquisition Total Unit Count",
    "Specific Property Type",
    "Year Built",
    "Property City",
    "Property State",
    "Property Zip Code",
    "Metropolitan Statistical Area",
    "Physical Occupancy %",
    "Prepayment Provision",
    "Prepayment Provision End Date",
    "Affordable Housing Type",
    "MCIRT Deal ID",
    "MCAS Deal ID",
    "Green Bond Indicator",
    "Social Bond Indicator",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to the authorized Fannie MFLPD main CSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT,
        help="Output directory (defaults to this script's directory).",
    )
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    pieces: list[pd.DataFrame] = []
    rows = 0
    for chunk_no, chunk in enumerate(
        pd.read_csv(
            source,
            usecols=USECOLS,
            dtype=str,
            chunksize=250_000,
            low_memory=False,
        ),
        start=1,
    ):
        rows += len(chunk)
        pieces.append(chunk.drop_duplicates("Loan Number", keep="first"))
        if chunk_no % 20 == 0:
            print(f"chunks={chunk_no} source_rows={rows:,}", flush=True)

    loan = pd.concat(pieces, ignore_index=True).drop_duplicates(
        "Loan Number", keep="first"
    )
    loan.columns = [c.strip() for c in loan.columns]
    loan.to_parquet(out / "loan_acquisition_raw_extract.parquet", index=False)
    meta = {
        "source": str(source),
        "source_rows": rows,
        "unique_loans": int(len(loan)),
        "columns": loan.columns.tolist(),
        "loss_sharing_counts": loan["Loss Sharing Type"]
        .fillna("<missing>")
        .value_counts()
        .to_dict(),
    }
    (out / "extraction_metadata.json").write_text(
        json.dumps(meta, indent=2, default=str) + "\n"
    )
    print(json.dumps(meta, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
