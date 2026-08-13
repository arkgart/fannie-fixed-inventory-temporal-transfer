"""Transaction-bundle robustness check for the fixed-count evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from evaluate_fixed_count import log_elementary_symmetric  # noqa: E402
from run_assignment_audit import prepare  # noqa: E402


def main() -> None:
    raw = pd.read_parquet(ROOT / "loan_acquisition_raw_extract.parquet")
    loans = prepare(raw).reset_index(drop=True)
    loans["row_id"] = np.arange(len(loans))
    pred = pd.read_parquet(ROOT / "chronological_and_deal_predictions.parquet")
    pred = pred[pred["split"] == "linked_deal_forward"].merge(
        loans[["row_id", "Transaction ID"]], on="row_id", how="left"
    )

    base = pred[["row_id", "cluster", "y", "Transaction ID"]].drop_duplicates()
    group_info = (
        base.groupby(["cluster", "Transaction ID"], dropna=False)["y"]
        .agg(["size", "nunique"])
        .reset_index()
    )
    mixed = set(
        zip(
            group_info.loc[group_info["nunique"] > 1, "cluster"],
            group_info.loc[group_info["nunique"] > 1, "Transaction ID"],
        )
    )
    pred["bundle_unit"] = [
        f"loan:{row_id}"
        if pd.isna(tx) or (deal, tx) in mixed
        else f"transaction:{tx}"
        for row_id, deal, tx in zip(
            pred["row_id"], pred["cluster"], pred["Transaction ID"]
        )
    ]

    rows = []
    for model, model_frame in pred.groupby("model"):
        gain = 0.0
        u_total = 0.0
        pair_total = 0.0
        informative_units = 0
        informative_deals = 0
        for _, deal_frame in model_frame.groupby("cluster"):
            deal_frame = deal_frame.copy()
            pp = np.clip(deal_frame["p"].to_numpy(), 1e-12, 1 - 1e-12)
            deal_frame["eta"] = np.log(pp / (1 - pp))
            unit = deal_frame.groupby("bundle_unit").agg(
                y=("y", "first"), eta=("eta", "mean")
            )
            y = unit["y"].to_numpy(dtype=int)
            eta = unit["eta"].to_numpy(dtype=float)
            n = len(y)
            k = int(y.sum())
            if k in (0, n):
                continue
            informative_deals += 1
            informative_units += n
            model_ll = float(
                np.dot(y, eta) - log_elementary_symmetric(eta, k)
            )
            null_ll = float(
                -(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))
            )
            gain += model_ll - null_ll
            ranks = rankdata(eta, method="average")
            u = float(ranks[y == 1].sum() - k * (k + 1) / 2)
            pairs = k * (n - k)
            u_total += u
            pair_total += pairs
        rows.append(
            {
                "model": model,
                "informative_deals": informative_deals,
                "informative_transaction_units": informative_units,
                "conditional_loglik_gain_nats": gain,
                "stratified_within_deal_auc": u_total / pair_total,
            }
        )
    out = pd.DataFrame(rows).sort_values(
        "conditional_loglik_gain_nats", ascending=False
    )
    out.to_csv(ROOT / "fixed_count_transaction_robustness.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
