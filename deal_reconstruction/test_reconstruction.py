from __future__ import annotations

from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

from evaluate_fixed_count import log_elementary_symmetric


ROOT = Path(__file__).resolve().parent


def test_elementary_symmetric_recurrence_matches_polynomial() -> None:
    rng = np.random.default_rng(20260813)
    for n in range(1, 10):
        weights = np.exp(rng.normal(size=n))
        coefficients = np.array([1.0])
        for weight in weights:
            coefficients = np.convolve(coefficients, [1.0, weight])
        for k, expected in enumerate(coefficients):
            observed = np.exp(log_elementary_symmetric(np.log(weights), k))
            np.testing.assert_allclose(observed, expected, rtol=2e-13, atol=2e-13)


def test_headline_fixed_count_values() -> None:
    result = pd.read_csv(ROOT / "fixed_count_evaluation.csv").set_index("model")
    np.testing.assert_allclose(
        result.loc["collateral_only", "conditional_loglik_gain_nats"],
        128.64392447746658,
    )
    np.testing.assert_allclose(
        result.loc[
            "note_terms_without_prepayment", "stratified_within_deal_auc"
        ],
        0.6698438078214787,
    )
    np.testing.assert_allclose(
        result.loc[
            "forbidden_documentary_metadata", "conditional_loglik_gain_nats"
        ],
        2.485905341319734,
    )


def test_repository_notebook_has_no_embedded_row_payload() -> None:
    path = ROOT / "fannie_deal_reconstruction_from_loan_tapes.ipynb"
    text = path.read_text()
    notebook = nbformat.read(path, as_version=4)
    assert "PANEL_B64" not in text
    assert "PREDICTIONS_B64" not in text
    assert path.stat().st_size < 1_000_000
    assert not any(
        output.output_type == "error"
        for cell in notebook.cells
        for output in cell.get("outputs", [])
    )
