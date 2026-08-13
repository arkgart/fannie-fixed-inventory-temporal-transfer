"""Exact fixed-count evaluation of forward-held deal predictions.

For deal d with K_d Standard-DUS loans and fixed out-of-sample log-odds eta_i,
the conditional assignment likelihood is Fisher's noncentral
hypergeometric law

    exp(sum_i y_i eta_i) / e_{K_d}(exp(eta_1), ..., exp(eta_n)).

The elementary symmetric polynomial is evaluated by a log-domain dynamic
program.  Deal-level intercepts cancel exactly.  Pure-label deals are
degenerate fixed-count fibers and therefore contribute zero information.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import norm, rankdata


ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "chronological_and_deal_predictions.parquet"


def log_elementary_symmetric(log_weights: np.ndarray, k: int) -> float:
    """Return log e_k(exp(log_weights)) in O(n k), stably."""
    n = len(log_weights)
    if k == 0:
        return 0.0
    if k == n:
        return float(log_weights.sum())
    dp = np.full(k + 1, -np.inf)
    dp[0] = 0.0
    used = 0
    for eta in log_weights:
        used += 1
        hi = min(used, k)
        dp[1 : hi + 1] = np.logaddexp(
            dp[1 : hi + 1], dp[:hi] + eta
        )
    return float(dp[k])


def main() -> None:
    pred = pd.read_parquet(PREDICTIONS)
    pred = pred[pred["split"] == "linked_deal_forward"].copy()
    detail: list[dict] = []

    for (model, deal), g in pred.groupby(["model", "cluster"], sort=True):
        y = g["y"].to_numpy(dtype=int)
        p = np.clip(g["p"].to_numpy(dtype=float), 1e-12, 1 - 1e-12)
        eta = np.log(p / (1 - p))
        n = len(y)
        k = int(y.sum())
        if k in (0, n):
            detail.append(
                {
                    "model": model,
                    "deal": deal,
                    "n": n,
                    "K_standard_dus": k,
                    "informative_fiber": False,
                    "conditional_loglik_gain_nats": 0.0,
                    "within_deal_auc": np.nan,
                    "rank_U": np.nan,
                    "rank_null_mean": np.nan,
                    "rank_null_variance": np.nan,
                }
            )
            continue

        model_ll = float(np.dot(y, eta) - log_elementary_symmetric(eta, k))
        null_ll = float(
            -(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))
        )
        ranks = rankdata(p, method="average")
        u = float(ranks[y == 1].sum() - k * (k + 1) / 2)
        pairs = k * (n - k)
        _, tie_counts = np.unique(p, return_counts=True)
        rank_var = float(
            pairs
            / 12
            * (
                n
                + 1
                - np.sum(tie_counts**3 - tie_counts) / (n * (n - 1))
            )
        )
        detail.append(
            {
                "model": model,
                "deal": deal,
                "n": n,
                "K_standard_dus": k,
                "informative_fiber": True,
                "conditional_loglik_gain_nats": model_ll - null_ll,
                "within_deal_auc": u / pairs,
                "rank_U": u,
                "rank_null_mean": pairs / 2,
                "rank_null_variance": rank_var,
            }
        )

    detail_df = pd.DataFrame(detail)
    detail_df.to_csv(ROOT / "fixed_count_deal_detail.csv", index=False)

    summary = []
    for model, g in detail_df.groupby("model"):
        q = g[g["informative_fiber"]].copy()
        pair_count = 2 * q["rank_null_mean"].sum()
        u_total = q["rank_U"].sum()
        centered_u = (q["rank_U"] - q["rank_null_mean"]).sum()
        rank_variance = q["rank_null_variance"].sum()
        z = centered_u / np.sqrt(rank_variance) if rank_variance > 0 else np.nan
        summary.append(
            {
                "model": model,
                "held_deals_total": int(len(g)),
                "informative_mixed_deals": int(len(q)),
                "informative_loans": int(q["n"].sum()),
                "conditional_loglik_gain_nats": float(
                    q["conditional_loglik_gain_nats"].sum()
                ),
                "gain_nats_per_informative_loan": float(
                    q["conditional_loglik_gain_nats"].sum() / q["n"].sum()
                ),
                "stratified_within_deal_auc": float(u_total / pair_count),
                "conditional_rank_z": float(z),
                "conditional_rank_normal_p_one_sided": float(norm.sf(z))
                if np.isfinite(z)
                else np.nan,
            }
        )

    summary_df = pd.DataFrame(summary).sort_values(
        "conditional_loglik_gain_nats", ascending=False
    )
    summary_df.to_csv(ROOT / "fixed_count_evaluation.csv", index=False)
    metadata = {
        "null": "uniform allocation of K Standard-DUS labels among the n loans in each held deal",
        "alternative": "Fisher noncentral hypergeometric weights exp(out-of-sample model log-odds)",
        "normalizer": "exact log-domain elementary-symmetric-polynomial recurrence",
        "interpretation": "conditions away each deal's label count and every common deal-level odds factor; tests only within-deal allocation",
        "warning": "The normal rank p-value treats loans as the exchangeable units under the fixed-count null. It is not a causal p-value and does not address unobserved loan-specific selection. The exact conditional log likelihood is the preferred reconstruction score.",
    }
    (ROOT / "fixed_count_evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
