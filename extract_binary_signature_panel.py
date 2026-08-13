#!/usr/bin/env python3
"""Extract an anonymous binary monthly path panel from the public Fannie file.

The output contains only sufficient statistics needed by the fixed-inventory
operator.  Loan identifiers and raw monthly records are deliberately omitted.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


USECOLS = [
    "Loan Number",
    "Reporting Period Date",
    "Acquisition Date",
    "Loss Sharing Type",
    "Loan Payment Status",
    "SDQ Indicator",
    "Credit Event Date",
    "Liquidation/Prepayment Code",
]

REGIME = {"Standard DUS": "StandardDUS", "Pari Passu": "PariPassu"}


def longest_run(bits: np.ndarray) -> int:
    best = current = 0
    for bit in bits:
        current = current + 1 if bit else 0
        best = max(best, current)
    return int(best)


def summarize_loan(frame: pd.DataFrame) -> dict | None:
    regimes = [x for x in frame["Loss Sharing Type"].dropna().unique() if x in REGIME]
    if len(regimes) != 1:
        return None

    work = frame.copy()
    work["report_date"] = pd.to_datetime(work["Reporting Period Date"], errors="coerce")
    work["acq_date"] = pd.to_datetime(work["Acquisition Date"], errors="coerce")
    work["credit_date"] = pd.to_datetime(work["Credit Event Date"], errors="coerce")
    work = work.dropna(subset=["report_date"]).sort_values("report_date")
    if work.empty:
        return None

    code = work["Liquidation/Prepayment Code"].fillna("").astype(str).str.lower()
    credit_dates = work["credit_date"].dropna()
    if len(credit_dates):
        endpoint = "F"
        event_date = credit_dates.min()
        after = work.index[work["report_date"].ge(event_date)]
        if len(after):
            cutoff = work.loc[after[0], "report_date"]
            work = work[work["report_date"].le(cutoff)]
    elif code.str.contains(r"fully paid, prepaid|fully paid, refinanc", regex=True).any():
        endpoint = "P"
    elif code.str.contains(
        r"foreclosure|third party sale|dissolution|other liquidation|repurchase",
        regex=True,
    ).any():
        endpoint = "F"
    else:
        endpoint = "R"  # matured, active, or administratively censored

    status = work["Loan Payment Status"].fillna("").astype(str).str.lower()
    sdq = work["SDQ Indicator"].fillna("").astype(str).str.upper().eq("Y")
    work["distressed"] = status.str.contains("delinquent", regex=False) | sdq
    work["month"] = work["report_date"].dt.to_period("M").astype(int)

    # One state per reported calendar month.  Multiple records in a month are
    # combined conservatively: the month is distressed if any record says so.
    monthly = work.groupby("month", sort=True)["distressed"].max().astype(np.int8)
    bits = monthly.to_numpy(np.int8)
    months = monthly.index.to_numpy(int)
    if len(bits) < 3:
        return None
    gaps = np.diff(months)
    max_gap = int(gaps.max()) if len(gaps) else 1

    k = int(bits.sum())
    n11 = int(np.dot(bits[:-1], bits[1:]))
    run_max = longest_run(bits)
    relapse_101 = int(
        sum(bits[i] == 1 and bits[i + 1] == 0 and bits[i + 2] == 1 for i in range(len(bits) - 2))
    )
    acq = work["acq_date"].dropna()
    acq_year = int(acq.iloc[0].year) if len(acq) else -1

    return {
        "acquisition_year": acq_year,
        "regime": REGIME[regimes[0]],
        "endpoint": endpoint,
        "T": int(len(bits)),
        "K": k,
        "first": int(bits[0]),
        "last": int(bits[-1]),
        "N11": n11,
        "max_run": run_max,
        "persistent3": int(run_max >= 3),
        "relapse_101": relapse_101,
        "max_reporting_gap": max_gap,
    }


def extract(source: Path, chunksize: int = 500_000) -> pd.DataFrame:
    rows: list[dict] = []
    carry = pd.DataFrame(columns=USECOLS)
    last_seen = None
    for chunk in pd.read_csv(source, usecols=USECOLS, chunksize=chunksize, low_memory=False):
        if not carry.empty:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        loans = chunk["Loan Number"].to_numpy()
        if last_seen is not None and len(loans):
            assert loans[0] >= last_seen
        assert not np.any(loans[1:] < loans[:-1])
        last_loan = loans[-1]
        complete = chunk[chunk["Loan Number"].ne(last_loan)]
        carry = chunk[chunk["Loan Number"].eq(last_loan)].copy()
        for _, group in complete.groupby("Loan Number", sort=False):
            record = summarize_loan(group)
            if record is not None:
                rows.append(record)
        last_seen = last_loan

    if not carry.empty:
        record = summarize_loan(carry)
        if record is not None:
            rows.append(record)

    out = pd.DataFrame(rows)
    out.insert(0, "anonymous_row", np.arange(1, len(out) + 1))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="path to the public Fannie Mae multifamily monthly servicing CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("binary_signature_panel.csv.gz"),
    )
    args = parser.parse_args()
    panel = extract(args.source)
    # Fix the gzip timestamp so the derived anonymous panel is byte-for-byte
    # reproducible when the public source file is unchanged.
    panel.to_csv(
        args.output,
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"rows={len(panel)}")
    print(f"sha256={digest}")
    print(panel.groupby("regime").size().to_string())
    print(panel.groupby(["endpoint", "regime"]).size().to_string())
    print(panel[["T", "K", "N11", "max_run", "max_reporting_gap"]].describe().to_string())


if __name__ == "__main__":
    main()
