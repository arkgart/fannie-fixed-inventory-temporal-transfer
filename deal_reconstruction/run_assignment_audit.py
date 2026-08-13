"""Blinded assignment-reconstruction audit for the March 2026 Fannie MFLPD.

The estimand is deliberately narrow: predict the published binary loss-sharing
label (Standard DUS versus Pari Passu) from information available by loan
acquisition.  Documentary identifiers and all performance outcomes are
excluded from the valid models.  Deal identifiers are used only to construct
holdouts and in an explicitly invalid leakage diagnostic.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "loan_acquisition_raw_extract.parquet"
SEED = 20260813


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype("string").str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.loc[
        raw["Loss Sharing Type"].isin(["Standard DUS", "Pari Passu"])
    ].copy()
    d["y"] = (d["Loss Sharing Type"] == "Standard DUS").astype(int)

    for c in [
        "Acquisition Date",
        "Note Date",
        "Maturity Date at Acquisition",
        "I/O End Date",
        "Prepayment Provision End Date",
        "Issue Date",
    ]:
        d[c] = pd.to_datetime(d[c], errors="coerce")

    d["acq_year"] = d["Acquisition Date"].dt.year
    d["acq_month"] = d["Acquisition Date"].dt.month
    d["acq_quarter"] = d["Acquisition Date"].dt.to_period("Q").astype(str)
    d["note_age_days"] = (d["Acquisition Date"] - d["Note Date"]).dt.days
    d["remaining_months"] = (
        (d["Maturity Date at Acquisition"] - d["Acquisition Date"]).dt.days
        / 30.4375
    )
    d["property_age"] = d["Note Date"].dt.year - numeric(d["Year Built"])
    d["issue_year"] = d["Issue Date"].dt.year
    d["issue_month"] = d["Issue Date"].dt.month
    d["transaction_prefix"] = (
        d["Transaction ID"].astype("string").str.extract(r"^([A-Za-z]+)", expand=False)
    )
    d["deal_group"] = np.where(
        d["MCIRT Deal ID"].notna(),
        "MCIRT:" + d["MCIRT Deal ID"].fillna(""),
        np.where(
            d["MCAS Deal ID"].notna(),
            "MCAS:" + d["MCAS Deal ID"].fillna(""),
            np.nan,
        ),
    )

    rename_numeric = {
        "Loan Acquisition UPB": "acq_upb",
        "Original UPB": "original_upb",
        "Loan Acquisition LTV": "ltv",
        "Underwritten DSCR": "dscr",
        "Number of Properties at Acquisition": "n_properties",
        "Property Acquisition Total Unit Count": "n_units",
        "Physical Occupancy %": "occupancy",
        "Original Interest Rate": "original_rate",
        "Amortization Term": "amortization_term",
        "Original Term": "original_term",
        "Original I/O Term": "original_io_term",
        "Modified Loss Sharing Percentage": "modified_loss_share_pct",
    }
    for source, dest in rename_numeric.items():
        d[dest] = numeric(d[source])
    d["log_acq_upb"] = np.log1p(d["acq_upb"])
    d["log_original_upb"] = np.log1p(d["original_upb"])
    # sklearn's categorical imputer expects ordinary object missing values,
    # not pandas' scalar NA (whose truth value is intentionally undefined).
    for c in d.select_dtypes(include=["object", "string"]).columns:
        d[c] = d[c].astype(object).where(d[c].notna(), np.nan)
    return d


FEATURES = {
    "vintage_only": {
        "num": ["acq_year", "acq_month"],
        "cat": [],
    },
    "collateral_only": {
        "num": [
            "log_acq_upb",
            "log_original_upb",
            "ltv",
            "dscr",
            "n_properties",
            "n_units",
            "occupancy",
            "property_age",
        ],
        "cat": [
            "Specific Property Type",
            "Property State",
            "Metropolitan Statistical Area",
            "Underwritten DSCR Type",
        ],
    },
    "vintage_plus_collateral": {
        "num": [
            "acq_year",
            "acq_month",
            "log_acq_upb",
            "log_original_upb",
            "ltv",
            "dscr",
            "n_properties",
            "n_units",
            "occupancy",
            "property_age",
        ],
        "cat": [
            "Specific Property Type",
            "Property State",
            "Metropolitan Statistical Area",
            "Underwritten DSCR Type",
        ],
    },
    # These terms are known in the loan documents, but can be negotiated
    # jointly with liability structure.  This tier is predictive, not causal.
    "note_terms_diagnostic": {
        "num": [
            "acq_year",
            "acq_month",
            "log_acq_upb",
            "log_original_upb",
            "ltv",
            "dscr",
            "n_properties",
            "n_units",
            "occupancy",
            "property_age",
            "note_age_days",
            "remaining_months",
            "original_rate",
            "amortization_term",
            "original_term",
            "original_io_term",
        ],
        "cat": [
            "Specific Property Type",
            "Property State",
            "Metropolitan Statistical Area",
            "Underwritten DSCR Type",
            "Amortization Type",
            "Interest Type",
            "Loan Product Type",
            "Lien Position",
            "Prepayment Provision",
            "Affordable Housing Type",
        ],
    },
    "note_terms_without_prepayment": {
        "num": [
            "acq_year",
            "acq_month",
            "log_acq_upb",
            "log_original_upb",
            "ltv",
            "dscr",
            "n_properties",
            "n_units",
            "occupancy",
            "property_age",
            "note_age_days",
            "remaining_months",
            "original_rate",
            "amortization_term",
            "original_term",
            "original_io_term",
        ],
        "cat": [
            "Specific Property Type",
            "Property State",
            "Metropolitan Statistical Area",
            "Underwritten DSCR Type",
            "Amortization Type",
            "Interest Type",
            "Loan Product Type",
            "Lien Position",
        ],
    },
    "prepayment_signature_only": {
        "num": [],
        "cat": ["Prepayment Provision"],
    },
    # This is intentionally invalid and is evaluated only to quantify leakage.
    "forbidden_documentary_metadata": {
        "num": [
            "issue_year",
            "issue_month",
            "modified_loss_share_pct",
        ],
        "cat": [
            "MCIRT Deal ID",
            "MCAS Deal ID",
            "transaction_prefix",
            "Green Bond Indicator",
            "Social Bond Indicator",
        ],
    },
}


def pipeline(spec: dict[str, list[str]]) -> Pipeline:
    transformers = []
    if spec["num"]:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                spec["num"],
            )
        )
    if spec["cat"]:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=20,
                            ),
                        ),
                    ]
                ),
                spec["cat"],
            )
        )
    return Pipeline(
        [
            ("prep", ColumnTransformer(transformers)),
            (
                "model",
                LogisticRegression(
                    C=0.3,
                    max_iter=3000,
                    solver="liblinear",
                    random_state=SEED,
                ),
            ),
        ]
    )


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pred = p >= 0.5
    out = {
        "n": int(len(y)),
        "prevalence": float(np.mean(y)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }
    out["roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan
    out["average_precision"] = (
        float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else np.nan
    )
    return out


def fit_predict(
    d: pd.DataFrame,
    train_index: np.ndarray,
    test_index: np.ndarray,
    model_name: str,
) -> np.ndarray:
    spec = FEATURES[model_name]
    m = pipeline(spec)
    cols = spec["num"] + spec["cat"]
    m.fit(d.loc[train_index, cols], d.loc[train_index, "y"])
    return m.predict_proba(d.loc[test_index, cols])[:, 1]


def cluster_bootstrap_loss_difference(
    pred: pd.DataFrame,
    model: str,
    baseline: str,
    cluster: str,
    reps: int = 2000,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    wide = pred.pivot(index="row_id", columns="model", values="p")
    base = pred.drop_duplicates("row_id").set_index("row_id")[["y", cluster]]
    wide = wide.join(base, how="inner").dropna(subset=[model, baseline])
    eps = 1e-12
    y = wide["y"].to_numpy()
    loss_m = -(y * np.log(np.clip(wide[model], eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - wide[model], eps, 1 - eps)))
    loss_b = -(y * np.log(np.clip(wide[baseline], eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - wide[baseline], eps, 1 - eps)))
    delta = loss_b - loss_m
    group_values = wide[cluster].fillna("<missing>").astype(str).to_numpy()
    groups = np.unique(group_values)
    group_delta = {g: delta[group_values == g] for g in groups}
    draws = np.empty(reps)
    for r in range(reps):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        draws[r] = np.concatenate([group_delta[g] for g in sampled]).mean()
    return float(delta.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main() -> None:
    raw = pd.read_parquet(SOURCE)
    d = prepare(raw).reset_index(drop=True)
    d["row_id"] = np.arange(len(d))

    valid_models = [
        "vintage_only",
        "collateral_only",
        "vintage_plus_collateral",
        "note_terms_diagnostic",
        "note_terms_without_prepayment",
        "prepayment_signature_only",
    ]
    results: list[dict] = []
    predictions: list[pd.DataFrame] = []

    # Main frozen chronological test.
    train = d.index[d["acq_year"] <= 2018].to_numpy()
    validation = d.index[d["acq_year"].between(2019, 2021)].to_numpy()
    test = d.index[d["acq_year"] >= 2022].to_numpy()
    train_prevalence = float(d.loc[train, "y"].mean())
    for split_name, ix in [("validation_2019_2021", validation), ("test_2022_2026", test)]:
        p0 = np.repeat(train_prevalence, len(ix))
        results.append({"split": split_name, "model": "train_prevalence", **metrics(d.loc[ix, "y"].to_numpy(), p0)})
        predictions.append(pd.DataFrame({"split": split_name, "row_id": d.loc[ix, "row_id"], "y": d.loc[ix, "y"], "cluster": d.loc[ix, "acq_quarter"], "model": "train_prevalence", "p": p0}))
        for name in valid_models:
            pp = fit_predict(d, train, ix, name)
            results.append({"split": split_name, "model": name, **metrics(d.loc[ix, "y"].to_numpy(), pp)})
            predictions.append(pd.DataFrame({"split": split_name, "row_id": d.loc[ix, "row_id"], "y": d.loc[ix, "y"], "cluster": d.loc[ix, "acq_quarter"], "model": name, "p": pp}))

    # Random loan split is retained only as a diagnostic of how optimistic a
    # non-temporal split can be.
    tr, te = train_test_split(
        d.index.to_numpy(), test_size=0.25, random_state=SEED, stratify=d["y"]
    )
    p0 = np.repeat(float(d.loc[tr, "y"].mean()), len(te))
    results.append({"split": "random_loan_diagnostic", "model": "train_prevalence", **metrics(d.loc[te, "y"].to_numpy(), p0)})
    for name in valid_models:
        pp = fit_predict(d, tr, te, name)
        results.append({"split": "random_loan_diagnostic", "model": name, **metrics(d.loc[te, "y"].to_numpy(), pp)})

    # Linked CRT deals: leave whole deals out.  The documentary IDs are never
    # supplied to the valid model.
    linked = d.loc[d["deal_group"].notna()].copy()
    group_order = linked.groupby("deal_group")["Issue Date"].median().sort_values()
    groups = group_order.index.to_numpy()
    n_splits = min(5, len(groups))
    gkf = GroupKFold(n_splits=n_splits)
    for name in valid_models + ["forbidden_documentary_metadata"]:
        pp = np.full(len(linked), np.nan)
        for fit_ix, held_ix in gkf.split(linked, linked["y"], linked["deal_group"]):
            fit_labels = linked.iloc[fit_ix]["y"]
            if fit_labels.nunique() < 2:
                pp[held_ix] = float(fit_labels.mean())
                continue
            spec = FEATURES[name]
            cols = spec["num"] + spec["cat"]
            m = pipeline(spec)
            m.fit(linked.iloc[fit_ix][cols], fit_labels)
            pp[held_ix] = m.predict_proba(linked.iloc[held_ix][cols])[:, 1]
        results.append({"split": "linked_deal_group_5fold", "model": name, **metrics(linked["y"].to_numpy(), pp)})
        predictions.append(pd.DataFrame({"split": "linked_deal_group_5fold", "row_id": linked["row_id"], "y": linked["y"], "cluster": linked["deal_group"], "model": name, "p": pp}))

    # Hardest public-tape test: walk deals forward in documentary time.  A held
    # deal is predicted only from deals whose median issue date is earlier.
    # The first five deals seed the exercise; all later deals are out of time
    # and out of group simultaneously.
    deal_dates = linked.groupby("deal_group")["Issue Date"].median().sort_values()
    eligible_deals = deal_dates.index[5:]
    forward_frames: dict[str, list[pd.DataFrame]] = {
        name: []
        for name in ["prior_deal_prevalence"]
        + valid_models
        + ["forbidden_documentary_metadata"]
    }
    for held_deal in eligible_deals:
        held_date = deal_dates.loc[held_deal]
        prior_deals = deal_dates.index[deal_dates < held_date]
        fit = linked.index[linked["deal_group"].isin(prior_deals)].to_numpy()
        held = linked.index[linked["deal_group"] == held_deal].to_numpy()
        if len(fit) == 0 or len(held) == 0 or d.loc[fit, "y"].nunique() < 2:
            continue
        prior_p = float(d.loc[fit, "y"].mean())
        base = pd.DataFrame(
            {
                "split": "linked_deal_forward",
                "row_id": d.loc[held, "row_id"],
                "y": d.loc[held, "y"],
                "cluster": held_deal,
                "model": "prior_deal_prevalence",
                "p": prior_p,
            }
        )
        forward_frames["prior_deal_prevalence"].append(base)
        for name in valid_models + ["forbidden_documentary_metadata"]:
            pp = fit_predict(d, fit, held, name)
            forward_frames[name].append(
                pd.DataFrame(
                    {
                        "split": "linked_deal_forward",
                        "row_id": d.loc[held, "row_id"],
                        "y": d.loc[held, "y"],
                        "cluster": held_deal,
                        "model": name,
                        "p": pp,
                    }
                )
            )
    for name, frames in forward_frames.items():
        if not frames:
            continue
        z = pd.concat(frames, ignore_index=True)
        results.append(
            {
                "split": "linked_deal_forward",
                "model": name,
                **metrics(z["y"].to_numpy(), z["p"].to_numpy()),
            }
        )
        predictions.append(z)

    # Invalid within-deal random split: quantifies how documentary metadata can
    # memorize the deal and appear to reconstruct assignment.
    ltr, lte = train_test_split(
        linked.index.to_numpy(),
        test_size=0.25,
        random_state=SEED,
        stratify=linked["y"],
    )
    pp = fit_predict(d, ltr, lte, "forbidden_documentary_metadata")
    results.append({"split": "linked_random_leakage_diagnostic", "model": "forbidden_documentary_metadata", **metrics(d.loc[lte, "y"].to_numpy(), pp)})

    result_df = pd.DataFrame(results)
    result_df.to_csv(ROOT / "assignment_model_metrics.csv", index=False)
    pred_df = pd.concat(predictions, ignore_index=True)
    pred_df.to_parquet(ROOT / "chronological_and_deal_predictions.parquet", index=False)

    cis = []
    for model in valid_models:
        sub = pred_df[pred_df["split"] == "test_2022_2026"]
        estimate, lo, hi = cluster_bootstrap_loss_difference(
            sub, model, "train_prevalence", "cluster"
        )
        cis.append({"split": "test_2022_2026", "model": model, "log_loss_improvement_vs_prevalence": estimate, "cluster_bootstrap_lo": lo, "cluster_bootstrap_hi": hi, "cluster_unit": "acquisition quarter"})
    linked_pred = pred_df[pred_df["split"] == "linked_deal_group_5fold"]
    for model in valid_models + ["forbidden_documentary_metadata"]:
        # Deal predictions lack a prevalence row, so use the overall training-
        # free prevalence as a transparent descriptive reference.
        model_rows = linked_pred[linked_pred["model"] == model].copy()
        model_rows["baseline"] = linked["y"].mean()
        y = model_rows["y"].to_numpy()
        p = model_rows["p"].to_numpy()
        b = model_rows["baseline"].to_numpy()
        delta = -(y * np.log(np.clip(b, 1e-12, 1 - 1e-12)) + (1 - y) * np.log(np.clip(1 - b, 1e-12, 1 - 1e-12))) + (y * np.log(np.clip(p, 1e-12, 1 - 1e-12)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1 - 1e-12)))
        cis.append({"split": "linked_deal_group_5fold", "model": model, "log_loss_improvement_vs_prevalence": float(delta.mean()), "cluster_bootstrap_lo": np.nan, "cluster_bootstrap_hi": np.nan, "cluster_unit": "deal; 20 groups, descriptive only"})
    forward_pred = pred_df[pred_df["split"] == "linked_deal_forward"]
    for model in valid_models + ["forbidden_documentary_metadata"]:
        if model not in set(forward_pred["model"]):
            continue
        estimate, lo, hi = cluster_bootstrap_loss_difference(
            forward_pred,
            model,
            "prior_deal_prevalence",
            "cluster",
        )
        cis.append(
            {
                "split": "linked_deal_forward",
                "model": model,
                "log_loss_improvement_vs_prevalence": estimate,
                "cluster_bootstrap_lo": lo,
                "cluster_bootstrap_hi": hi,
                "cluster_unit": "held-out deal",
            }
        )
    pd.DataFrame(cis).to_csv(ROOT / "loss_improvement_intervals.csv", index=False)

    deal_table = linked.groupby("deal_group", dropna=False).agg(
        n=("y", "size"),
        standard_dus_share=("y", "mean"),
        acquisition_min=("Acquisition Date", "min"),
        acquisition_max=("Acquisition Date", "max"),
        issue_date_median=("Issue Date", "median"),
    ).reset_index().sort_values("issue_date_median")
    deal_table.to_csv(ROOT / "linked_deal_target_audit.csv", index=False)

    forbidden = [
        "Loss Sharing Type",
        "Modified Loss Sharing Percentage",
        "Transaction ID",
        "Issue Date",
        "MCIRT Deal ID",
        "MCAS Deal ID",
        "Green Bond Indicator",
        "Social Bond Indicator",
        "every monthly performance, delinquency, modification, liquidation, prepayment, default, recovery, and loss field",
    ]
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    summary = {
        "source_extract_sha256": source_hash,
        "n_binary_target_loans": int(len(d)),
        "target_counts": d["Loss Sharing Type"].value_counts().to_dict(),
        "target_definition": "Standard DUS=1; Pari Passu=0",
        "prediction_time": "loan acquisition; no later performance permitted",
        "main_split": {"train": "acquisition year <= 2018", "validation": "2019-2021", "test": "2022-2026"},
        "linked_deals": int(linked["deal_group"].nunique()),
        "linked_loans": int(len(linked)),
        "forbidden_fields": forbidden,
        "interpretation_limit": "The public tape labels Loss Sharing Type, not the full executed contract graph. Successful prediction is assignment-label reconstruction, not documentary clause reconstruction or a causal effect.",
    }
    (ROOT / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(result_df.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
