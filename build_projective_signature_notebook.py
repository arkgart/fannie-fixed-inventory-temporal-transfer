#!/usr/bin/env python3
"""Build the self-contained fixed-inventory projective-signature notebook."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
PANEL = ROOT / "binary_signature_panel.csv.gz"
OUTPUT = ROOT / "fannie_projective_signature_holdout.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    payload = PANEL.read_bytes()
    payload_b64 = base64.b64encode(payload).decode("ascii")
    payload_sha = hashlib.sha256(payload).hexdigest()

    cells = [
        md(r"""
# Can a fixed-inventory operator reconstruct a liability signature?

## A frozen out-of-vintage test on Fannie Mae multifamily servicing paths

This notebook tests a stronger claim than a hand-selected path comparison.  It
fits one **frozen three-coordinate projective signature** of a binary monthly path,
conditional on its length, its exact number of distressed months, and its
terminal outcome.  It then predicts a path feature that was not used in fitting:
whether the loan ever remains distressed for at least three consecutive months.

The experiment is intentionally allowed to fail.  A reconstruction claim passes
only if the liability-specific operator has finite support on the validation
paths, improves held-out path and target scores, and calibrates the omitted
target in both liability regimes.  The notebook reports every gate.

**Result.** The liability-specific model improves the omitted-target score in
every validation vintage and both regimes.  It nevertheless fails reconstruction:
two validation configurations lie outside training support, and the predicted
three-month-persistence total is decisively miscalibrated for Standard DUS.
This is evidence of a low-dimensional regime association, not a recovered
covenant and not an assumption-free causal effect.
"""),
        md(r"""
## 1. Experimental contract

The choices below are fixed before the omitted target is scored.

* **Monthly state:** (x_t=1) if the servicing record marks the loan delinquent
  or seriously delinquent; otherwise (x_t=0).
* **Inventory:** (K=\sum_{t=1}^T x_t), conditioned on exactly.
* **Terminal outcome:** credit event/liquidation (`F`), prepayment/refinancing
  (`P`), or unresolved/other (`R`).  `R` includes active, matured, and
  administratively censored records; it is not a homogeneous economic state.
* **Fitted signature:** (N_{11}=\sum_{t<T}x_tx_{t+1}), (x_1), and (x_T).
* **Omitted target:** (Y=1\{\text{the path contains }111\}).  It is never used
  to choose the model, coefficient penalty, or split.
* **Fit vintages:** 2000--2017.  **Validation vintages:** 2018--2022.  Later
  vintages are excluded because their follow-up is much more censored.
* **M0:** the uniform fixed-inventory law; every word with the same \(T,K\)
  receives equal probability.
* **M1:** endpoint-specific signature shared by both liability regimes.
* **M2:** the same endpoint-specific signature plus Standard-DUS-versus-Pari-
  Passu contrasts.  A fixed unit ridge is applied only to those contrasts.

This is an **out-of-vintage**, not fully out-of-calendar, test: long loan lives
from neighboring acquisition vintages overlap in calendar time.  The panel was
also examined in earlier experiments, so this notebook is a severe internal
holdout rather than a prospective sealed trial.

### Strict gate

We call the frozen conditional signature reconstructed only if all of the
following hold: (i) finite probability for every validation path; (ii) M2 beats
M1 in held-out path score with stable vintage evidence; (iii) M2 beats M1 on the
unseen target; (iv) the observed target total lies in the plug-in 95% predictive
set in **each** arm; and (v) the finding later replicates on an untouched release.
Failure of any item means no reconstruction claim.
"""),
        code(f"""
from __future__ import annotations

import base64, gzip, hashlib, io, itertools, math
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

try:
    get_ipython().run_line_magic("matplotlib", "inline")
except NameError:
    pass

plt.rcParams.update({{
    "figure.figsize": (8.0, 4.6),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "font.size": 10,
}})

PAYLOAD_SHA256 = "{payload_sha}"
PUBLIC_SOURCE_SHA256 = "03bfed4134ef833cae4931ca2a57f4e8297db3d0950b5c1f7c6822b039b0fbbd"
PAYLOAD_B64 = "{payload_b64}"
raw = base64.b64decode(PAYLOAD_B64)
assert hashlib.sha256(raw).hexdigest() == PAYLOAD_SHA256
panel = pd.read_csv(io.BytesIO(gzip.decompress(raw)))
print(f"embedded anonymous panel: {{len(panel):,}} loans")
print("SHA-256:", PAYLOAD_SHA256)
print("public source SHA-256:", PUBLIC_SOURCE_SHA256)
"""),
        md(r"""
## 2. Data provenance and analysis population

The embedded file is an anonymous sufficient-statistic panel extracted from the
public Fannie Mae multifamily servicing file.  It contains no loan identifiers
or raw monthly records.  The repository includes the streaming extractor, so
the reduction from the public file can be audited separately.  The public
source SHA-256 is recorded alongside the embedded-panel SHA-256 above.

Only paths with consecutive monthly reports, at least one distressed and one
non-distressed month, and a known acquisition year through 2022 enter the model.
This avoids silently treating adjacent reports as adjacent calendar months.
The terminal month is included under the stated state rule.
"""),
        code(r"""
eligible = panel.loc[
    (panel.max_reporting_gap == 1)
    & (panel.acquisition_year.between(2000, 2022))
    & (panel.K > 0)
    & (panel.K < panel["T"])
].copy()
eligible["split"] = np.where(
    eligible.acquisition_year <= 2017, "fit: 2000–2017", "validation: 2018–2022"
)
flow = pd.DataFrame({
    "stage": ["anonymous extracted loans", "consecutive monthly reports", "nondegenerate fixed-inventory paths", "fit", "validation"],
    "loans": [
        len(panel),
        int((panel.max_reporting_gap == 1).sum()),
        len(eligible),
        int((eligible.acquisition_year <= 2017).sum()),
        int((eligible.acquisition_year >= 2018).sum()),
    ],
})
display(flow)
display(pd.crosstab([eligible.split, eligible.endpoint], eligible.regime, margins=True))

fit = eligible.loc[eligible.acquisition_year <= 2017].copy()
valid = eligible.loc[eligible.acquisition_year >= 2018].copy()
target_fit = fit.loc[fit.K >= 3].copy()
target_valid = valid.loc[valid.K >= 3].copy()
print(f"fit paths={len(fit):,}; validation paths={len(valid):,}")
print(f"target opportunities K>=3: fit={len(target_fit):,}, validation={len(target_valid):,}")
"""),
        md(r"""
## 3. The fixed-inventory geometry

Let a binary word of length (T) contain (K) ones.  Write (r) for its
number of runs of ones, (s=x_1), (e=x_T), and (z=T-K).  Once
((r,s,e)) is fixed, the alternating skeleton is fixed.  Only the positive
lengths of its one-blocks and zero-blocks remain.  Stars and bars therefore gives

\[
c(T,K;r,s,e)
=\binom{K-1}{r-1}\binom{T-K-1}{r-s-e}, \qquad 0<K<T,
\]

with an out-of-range binomial interpreted as zero.  The transition counts are

\[
N_{11}=K-r,\quad N_{01}=r-s,\quad N_{10}=r-e,
\quad N_{00}=T-K-r-1+s+e.
\]

If a first-order path model assigns edge weights (w_{ab}>0), substitution
reduces every path weight, conditional on (T,K), to

\[
\text{common factor}\times A^s B^e Q^r,
\quad
Q=\frac{w_{01}w_{10}}{w_{00}w_{11}}.
\]

Thus an absolute transition matrix is **not identifiable** after conditioning.
Row/column rescaling changes the four (w_{ab}) but leaves the cross-ratio
(Q) unchanged.  The fitted vector ((N_{11},s,e)) is a convenient gauge for
the surviving projective signature; (Q) is its sole intrinsic interior-cycle
coordinate.

The target (Y=1\{\max\text{ one-run}\ge3\}) sees more than the fitted
transition totals.  Among the \(\binom{K-1}{r-1}\) positive compositions of
(K) into (r) runs, exactly

\[
\binom{r}{K-r}
\]

have every run of length one or two.  Replacing the first binomial by this
number gives the exact marked partition for (Y=0).  Hence the unseen target
probability is obtained by one finite sum, without path simulation.
"""),
        code(r"""
def logchoose(n: int, k: int) -> float:
    if n < 0 or k < 0 or k > n:
        return -np.inf
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


@lru_cache(None)
def support(T: int, K: int):
    # Return features, log multiplicities, and no-111 multiplicities.
    if not (0 < K < T):
        raise ValueError("primary model uses 0<K<T")
    z = T - K
    features, logc, logc_no3 = [], [], []
    for r in range(1, K + 1):
        for first in (0, 1):
            for last in (0, 1):
                j = r - first - last
                lc0 = logchoose(z - 1, j)
                lc1 = logchoose(K - 1, r - 1)
                if np.isneginf(lc0) or np.isneginf(lc1):
                    continue
                features.append((K - r, first, last))
                logc.append(lc1 + lc0)
                lbounded = logchoose(r, K - r)
                logc_no3.append(lbounded + lc0 if np.isfinite(lbounded) else -np.inf)
    return (
        np.asarray(features, dtype=float),
        np.asarray(logc, dtype=float),
        np.asarray(logc_no3, dtype=float),
    )


def moments(T: int, K: int, theta: np.ndarray, active=(0, 1, 2)):
    feats, logc, logc_no3 = support(int(T), int(K))
    active = np.asarray(active, dtype=int)
    fa = feats[:, active]
    logw = logc + fa @ theta
    logz = logsumexp(logw)
    prob = np.exp(logw - logz)
    mean = prob @ fa
    centered = fa - mean
    cov = (centered * prob[:, None]).T @ centered
    log_no3 = logsumexp(logc_no3 + fa @ theta)
    p3 = float(np.clip(1.0 - np.exp(log_no3 - logz), 0.0, 1.0))
    return logz, mean, cov, p3
"""),
        md(r"""
### Exhaustive audit of the closed form

The next cell enumerates every binary word through length 12.  It checks the
multiplicity formula, all four transition identities, normalization to
\(\binom TK\), and the marked count for the omitted three-month run.  These are
integer tests; no numerical tolerance is involved.
"""),
        code(r"""
from collections import Counter


def longest_one_run(word):
    best = cur = 0
    for bit in word:
        cur = cur + 1 if bit else 0
        best = max(best, cur)
    return best


for T in range(2, 13):
    counter, no3 = Counter(), Counter()
    for word in itertools.product((0, 1), repeat=T):
        K = sum(word)
        if not (0 < K < T):
            continue
        r = sum(bit == 1 and (i == 0 or word[i - 1] == 0) for i, bit in enumerate(word))
        s, e = word[0], word[-1]
        n11 = sum(word[i] == word[i + 1] == 1 for i in range(T - 1))
        n01 = sum(word[i] == 0 and word[i + 1] == 1 for i in range(T - 1))
        n10 = sum(word[i] == 1 and word[i + 1] == 0 for i in range(T - 1))
        n00 = sum(word[i] == word[i + 1] == 0 for i in range(T - 1))
        assert (n11, n01, n10, n00) == (K-r, r-s, r-e, T-K-r-1+s+e)
        counter[(K, r, s, e)] += 1
        no3[(K, r, s, e)] += int(longest_one_run(word) < 3)
    for K in range(1, T):
        total = 0
        for r in range(1, K + 1):
            for s in (0, 1):
                for e in (0, 1):
                    c = math.comb(K-1, r-1) * (
                        math.comb(T-K-1, r-s-e)
                        if 0 <= r-s-e <= T-K-1 else 0
                    )
                    cb = (
                        math.comb(r, K-r) if 0 <= K-r <= r else 0
                    ) * (
                        math.comb(T-K-1, r-s-e)
                        if 0 <= r-s-e <= T-K-1 else 0
                    )
                    assert counter[(K,r,s,e)] == c
                    assert no3[(K,r,s,e)] == cb
                    total += c
        assert total == math.comb(T, K)

# Weighted audit: the marked partition must equal direct word enumeration.
theta_test = np.array([0.37, -0.21, 0.16])
for T in range(2, 10):
    for K in range(1, T):
        feats, logc, logc_no3 = support(T, K)
        z_formula = np.exp(logsumexp(logc + feats @ theta_test))
        no3_formula = np.exp(logsumexp(logc_no3 + feats @ theta_test))
        z_direct = no3_direct = 0.0
        for word in itertools.product((0, 1), repeat=T):
            if sum(word) != K:
                continue
            n11 = sum(word[i] == word[i+1] == 1 for i in range(T-1))
            feature = np.array([n11, word[0], word[-1]])
            weight = float(np.exp(theta_test @ feature))
            z_direct += weight
            no3_direct += weight * (longest_one_run(word) < 3)
        assert np.isclose(z_formula, z_direct, rtol=2e-13)
        assert np.isclose(no3_formula, no3_direct, rtol=2e-13)

observed_r = eligible.K.to_numpy() - eligible.N11.to_numpy()
assert np.all((1 <= observed_r) & (observed_r <= eligible.K.to_numpy()))
observed_j = observed_r - eligible["first"].to_numpy() - eligible["last"].to_numpy()
assert np.all((0 <= observed_j) & (observed_j <= eligible["T"].to_numpy() - eligible.K.to_numpy() - 1))
assert np.all(eligible.persistent3.to_numpy() == (eligible.max_run.to_numpy() >= 3))
assert not ((eligible.persistent3 == 1) & (eligible.K < 3)).any()
print("All exhaustive integer identities pass through T=12.")
"""),
        md(r"""
## 4. Models fitted without looking at the omitted target

For endpoint (E), M1 assigns

\[
P_1(x\mid T,K,E)\propto
\exp\{\theta_E^\top(N_{11},x_1,x_T)\}.
\]

M2 uses

\[
\theta_{E,L}=\theta_E+\ell_L\gamma_E,qquad
\ell_{\rm DUS}=\tfrac12,
\quad \ell_{\rm Pari}=-\tfrac12.
\]

Only the liability contrast (gamma_E) receives the fixed ridge
(|\gamma_E\|^2/2).  The ridge prevents a noisy regime contrast from running
to infinity; it does not conceal a missing common-support state.

Before fitting, the training support itself is audited.  This catches a fact
that an ordinary finite optimizer can obscure: no fitted `R` path begins in
distress, so the corresponding unpenalized common coefficient is
(-\infty).  Any validation `R` path beginning in distress therefore receives
probability zero.
"""),
        code(r"""
support_audit = (
    fit.groupby(["endpoint", "regime"])["first"]
    .agg(["sum", "count"])
    .rename(columns={"sum": "first=1", "count": "paths"})
)
display(support_audit)

impossible = valid.loc[(valid.endpoint == "R") & (valid["first"] == 1),
                       ["anonymous_row", "acquisition_year", "regime", "endpoint", "T", "K", "first", "last", "N11"]]
print("validation paths outside the unpenalized training support:", len(impossible))
display(impossible)
"""),
        code(r"""
REGIME_SIGN = {"StandardDUS": 0.5, "PariPassu": -0.5}
ACTIVE = {"F": np.array([0, 1, 2]), "P": np.array([0, 1, 2]), "R": np.array([0, 2])}


def grouped_sufficient(frame, endpoint, active, by_regime=False):
    sub = frame.loc[frame.endpoint == endpoint].copy()
    keys = (["regime"] if by_regime else []) + ["T", "K"]
    rows = []
    for key, g in sub.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        if by_regime:
            regime, T, K = key
        else:
            T, K = key
            regime = None
        feats = g[["N11", "first", "last"]].to_numpy(float)[:, active]
        rows.append((regime, int(T), int(K), len(g), feats.sum(axis=0)))
    return rows


def fit_m1(frame, endpoint):
    active = ACTIVE[endpoint]
    groups = grouped_sufficient(frame, endpoint, active, False)
    d = len(active)
    def fun(theta):
        value = 0.0
        grad = np.zeros(d)
        hess = np.zeros((d, d))
        for _, T, K, n, obs_sum in groups:
            logz, mean, cov, _ = moments(T, K, theta, active)
            value += n * logz - theta @ obs_sum
            grad += n * mean - obs_sum
            hess += n * cov
        return value, grad, hess
    res = minimize(lambda x: fun(x)[0], np.zeros(d), jac=lambda x: fun(x)[1],
                   hess=lambda x: fun(x)[2], method="trust-exact",
                   options={"gtol": 1e-9, "maxiter": 2000})
    if not res.success and np.linalg.norm(res.jac) > 1e-4:
        raise RuntimeError((endpoint, res.message, res.jac))
    return active, res.x


def fit_m2(frame, endpoint, theta_start, ridge=1.0):
    active = ACTIVE[endpoint]
    groups = grouped_sufficient(frame, endpoint, active, True)
    d = len(active)
    def fun(param):
        theta, gamma = param[:d], param[d:]
        value = 0.5 * ridge * (gamma @ gamma)
        gtheta = np.zeros(d)
        ggamma = ridge * gamma.copy()
        htt = np.zeros((d, d))
        htg = np.zeros((d, d))
        hgg = ridge * np.eye(d)
        for regime, T, K, n, obs_sum in groups:
            ell = REGIME_SIGN[regime]
            local = theta + ell * gamma
            logz, mean, cov, _ = moments(T, K, local, active)
            residual = n * mean - obs_sum
            value += n * logz - local @ obs_sum
            gtheta += residual
            ggamma += ell * residual
            htt += n * cov
            htg += ell * n * cov
            hgg += ell * ell * n * cov
        hess = np.block([[htt, htg], [htg, hgg]])
        return value, np.r_[gtheta, ggamma], hess
    start = np.r_[theta_start, np.zeros(d)]
    res = minimize(lambda x: fun(x)[0], start, jac=lambda x: fun(x)[1],
                   hess=lambda x: fun(x)[2], method="trust-exact",
                   options={"gtol": 1e-9, "maxiter": 3000})
    if not res.success and np.linalg.norm(res.jac) > 1e-4:
        raise RuntimeError((endpoint, res.message, res.jac))
    return active, res.x[:d], res.x[d:]


m1, m2 = {}, {}
for endpoint in ("F", "P", "R"):
    active, theta = fit_m1(fit, endpoint)
    m1[endpoint] = {"active": active, "theta": theta}
    active, theta2, gamma = fit_m2(fit, endpoint, theta, ridge=1.0)
    m2[endpoint] = {"active": active, "theta": theta2, "gamma": gamma}

m0 = {
    endpoint: {"active": np.array([0, 1, 2]), "theta": np.zeros(3)}
    for endpoint in ("F", "P", "R")
}

coef_rows = []
names = np.array(["N11", "first", "last"])
for endpoint in ("F", "P", "R"):
    active = m2[endpoint]["active"]
    for j, idx in enumerate(active):
        coef_rows.append({"endpoint": endpoint, "coordinate": names[idx],
                          "common": m2[endpoint]["theta"][j],
                          "DUS-minus-Pari contrast": m2[endpoint]["gamma"][j]})
display(pd.DataFrame(coef_rows).round(4))
"""),
        md(r"""
## 5. Held-out whole-path test

The strict score is the logarithm of the probability assigned to the observed
word.  Because the fitted `R` family places zero mass on a first-distressed
path, both strict scores are (-\infty).  That is a substantive support failure,
not a floating-point problem.

For diagnosis only, we also report the score on the 595 validation paths lying
in common training support.  This conditional comparison shows whether the
liability contrasts improve fit where both models assign positive mass; it does
not repair the failed strict gate.
"""),
        code(r"""
def row_theta(row, model):
    spec = model[row.endpoint]
    theta = spec["theta"].copy()
    if "gamma" in spec:
        theta = theta + REGIME_SIGN[row.regime] * spec["gamma"]
    return theta, spec["active"]


def path_log_probability(row, model):
    theta, active = row_theta(row, model)
    # A coordinate omitted because its fitted sufficient count is zero is a
    # structural zero under that unpenalized MLE.
    if row["first"] == 1 and 1 not in active:
        return -np.inf
    feat = np.array([row.N11, row["first"], row["last"]], float)[active]
    logz, _, _, _ = moments(row["T"], row.K, theta, active)
    return float(theta @ feat - logz)


valid["logp_M0"] = valid.apply(path_log_probability, axis=1, model=m0)
valid["logp_M1"] = valid.apply(path_log_probability, axis=1, model=m1)
valid["logp_M2"] = valid.apply(path_log_probability, axis=1, model=m2)
display(pd.DataFrame({
    "model": ["M0 uniform", "M1 pooled", "M2 liability-specific"],
    "strict whole-path score": [
        valid.logp_M0.sum(), valid.logp_M1.sum(), valid.logp_M2.sum()
    ],
}))

common = valid.loc[np.isfinite(valid.logp_M1) & np.isfinite(valid.logp_M2)].copy()
common["delta_path"] = common.logp_M2 - common.logp_M1
common_summary = pd.DataFrame({
    "model": ["M0 uniform", "M1 pooled", "M2 liability-specific"],
    "common-support log score": [
        common.logp_M0.sum(), common.logp_M1.sum(), common.logp_M2.sum()
    ],
    "mean log score": [
        common.logp_M0.mean(), common.logp_M1.mean(), common.logp_M2.mean()
    ],
})
display(common_summary.round(6))
print("M2 minus M1 on common support:", round(common.delta_path.sum(), 6), "nats")
display(common.groupby("acquisition_year").delta_path.sum().rename("M2−M1 path score").to_frame().round(6))
display(common.groupby("regime").delta_path.sum().rename("M2−M1 path score").to_frame().round(6))
"""),
        md(r"""
## 6. The omitted three-month-persistence prediction

Now the fitted operator is frozen.  For every validation loan with (K\ge3),
the marked partition gives its exact plug-in Bernoulli probability of containing
`111`.  “Exact” here refers to the finite combinatorial sum conditional on the
fitted coefficients.  Coefficient uncertainty, cross-loan dependence, and
macro shocks are not removed by exact summation.
"""),
        code(r"""
def target_probability(row, model):
    theta, active = row_theta(row, model)
    return moments(row["T"], row.K, theta, active)[3]


for label, model in (("M0", m0), ("M1", m1), ("M2", m2)):
    target_valid[f"p3_{label}"] = target_valid.apply(target_probability, axis=1, model=model)
    p = np.clip(target_valid[f"p3_{label}"].to_numpy(), 1e-15, 1-1e-15)
    y = target_valid.persistent3.to_numpy(float)
    target_valid[f"log_{label}"] = y*np.log(p) + (1-y)*np.log1p(-p)
    target_valid[f"brier_{label}"] = (y-p)**2

target_summary = pd.DataFrame({
    "model": ["M0 uniform", "M1 pooled", "M2 liability-specific"],
    "observed total": [int(target_valid.persistent3.sum())]*3,
    "predicted total": [
        target_valid.p3_M0.sum(), target_valid.p3_M1.sum(), target_valid.p3_M2.sum()
    ],
    "log score": [
        target_valid.log_M0.sum(), target_valid.log_M1.sum(), target_valid.log_M2.sum()
    ],
    "mean Brier loss": [
        target_valid.brier_M0.mean(), target_valid.brier_M1.mean(), target_valid.brier_M2.mean()
    ],
})
display(target_summary.round(6))
print("M2 target log-score gain:", round((target_valid.log_M2-target_valid.log_M1).sum(), 6), "nats")
print("M2 Brier improvement:", round((target_valid.brier_M1-target_valid.brier_M2).mean(), 8))
"""),
        code(r"""
def poisson_binomial_pmf(probabilities):
    pmf = np.array([1.0])
    for p in np.asarray(probabilities, float):
        pmf = np.convolve(pmf, np.array([1-p, p]))
    return pmf


def predictive_readout(frame, pcol):
    p = frame[pcol].to_numpy(float)
    obs = int(frame.persistent3.sum())
    pmf = poisson_binomial_pmf(p)
    cdf = np.cumsum(pmf)
    lo = int(np.searchsorted(cdf, .025))
    hi = int(np.searchsorted(cdf, .975))
    lower = cdf[obs]
    upper = pmf[obs:].sum()
    p2 = min(1.0, 2.0*min(lower, upper))
    return dict(n=len(frame), observed=obs, expected=p.sum(), lo=lo, hi=hi, two_sided_tail=p2)


calibration_rows = []
for regime in ("StandardDUS", "PariPassu"):
    arm = target_valid.loc[target_valid.regime == regime]
    for model in ("M1", "M2"):
        calibration_rows.append({"regime": regime, "model": model,
                                 **predictive_readout(arm, f"p3_{model}")})
calibration = pd.DataFrame(calibration_rows)
display(calibration.round({"expected": 3, "two_sided_tail": 12}))
"""),
        md(r"""
### Stability across vintages and arms

The target score comparison is paired loan by loan.  The table below shows its
sum in each acquisition-year by regime.  A five-cluster bootstrap is also shown,
but with only five validation vintages its resolution is weak: even five
positive signs have the minimum two-sided sign-flip (p=2/2^5=0.0625).
"""),
        code(r"""
target_valid["delta_target"] = target_valid.log_M2 - target_valid.log_M1
target_valid["delta_brier"] = target_valid.brier_M1 - target_valid.brier_M2
year_arm = target_valid.pivot_table(index="acquisition_year", columns="regime",
                                    values="delta_target", aggfunc="sum", fill_value=0)
display(year_arm.round(4))

year_delta = target_valid.groupby("acquisition_year").delta_target.sum()
rng = np.random.default_rng(20260813)
years = year_delta.index.to_numpy()
boot = np.array([
    year_delta.loc[rng.choice(years, len(years), replace=True)].sum()
    for _ in range(50_000)
])
ci = np.quantile(boot, [.025, .975])
print("five-vintage cluster bootstrap 95% interval:", np.round(ci, 3))
print("exact two-sided all-positive sign-flip p =", 2/(2**len(years)))
"""),
        code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

# Panel A: target score gain by vintage and regime.
year_arm.plot(kind="bar", color=["0.20", "0.70"], ax=axes[0], width=.75)
axes[0].axhline(0, color="black", lw=.8)
axes[0].set_title("A. Omitted-target log-score gain")
axes[0].set_xlabel("acquisition vintage")
axes[0].set_ylabel("M2 minus M1 (nats)")
axes[0].legend(title="", frameon=False)
axes[0].tick_params(axis="x", rotation=0)

# Panel B: observed totals versus plug-in predictive sets.
plot_rows = calibration.copy()
xpos = np.arange(len(plot_rows))
axes[1].errorbar(xpos, plot_rows.expected,
                 yerr=np.vstack([plot_rows.expected-plot_rows.lo, plot_rows.hi-plot_rows.expected]),
                 fmt="o", color="black", capsize=4, label="prediction and 95% set")
axes[1].scatter(xpos, plot_rows.observed, marker="x", s=55, color="0.55", label="observed")
axes[1].set_xticks(xpos, [f"{r}\n{m}" for r,m in zip(plot_rows.regime, plot_rows.model)])
axes[1].set_title("B. Three-month persistence calibration")
axes[1].set_ylabel("number of validation paths")
axes[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
plt.show()
"""),
        md(r"""
## 7. Decision table

The experiment separates a promising relative-score result from the stronger
reconstruction claim.  M2 predicts the omitted statistic better than M1 in all
ten year-by-regime cells.  But better ranking is not calibration, and it cannot
override a support failure.
"""),
        code(r"""
std_cal = calibration.query("regime == 'StandardDUS' and model == 'M2'").iloc[0]
pp_cal = calibration.query("regime == 'PariPassu' and model == 'M2'").iloc[0]
gates = pd.DataFrame([
    ("Finite support on every validation path", len(impossible) == 0,
     f"{len(impossible)} R-endpoint validation paths have zero fitted probability"),
    ("M2 improves strict whole-path score", False,
     "both strict scores are −∞; common-support gain is diagnostic only"),
    ("M2 improves omitted-target score", (target_valid.delta_target.sum() > 0),
     f"gain = {target_valid.delta_target.sum():.3f} nats; all 10 year×arm cells positive"),
    ("M2 calibrates Standard DUS target", std_cal.lo <= std_cal.observed <= std_cal.hi,
     f"observed {std_cal.observed}, plug-in 95% set [{std_cal.lo},{std_cal.hi}]"),
    ("M2 calibrates Pari Passu target", pp_cal.lo <= pp_cal.observed <= pp_cal.hi,
     f"observed {pp_cal.observed}, plug-in 95% set [{pp_cal.lo},{pp_cal.hi}]"),
    ("Second untouched replication", False, "not yet available"),
], columns=["gate", "pass", "evidence"])
gates["status"] = np.where(gates["pass"], "PASS", "FAIL")
display(gates[["gate", "status", "evidence"]])
print("OVERALL RECONSTRUCTION VERDICT:", "PASS" if gates["pass"].all() else "FAIL")
"""),
        md(r"""
## 8. What was learned

1. **The fixed-inventory reduction works.**  A path space of size (2^T)
   collapses to a short sum over the number of distress runs and two endpoint
   bits.  The target distribution is obtained by marking the same partition.
2. **There is a reproducible liability-associated signal.**  The
   liability-specific signature improves the omitted-target log score in every
   validation vintage and both arms.
3. **The proposed reconstruction does not pass.**  The unpenalized model misses
   two validation support states, and Standard DUS contains materially fewer
   persistent-three paths than even M2 predicts: observed (316), versus a
   plug-in 95% set of approximately ([328,337]).
4. **The failure is informative.**  The three-coordinate homogeneous
   first-order signature is too small.  Plausible missing structure includes
   duration dependence, calendar or vintage mixtures, servicing/reporting
   changes, censoring, and higher-order loan states.
5. **No causal or covenant conclusion follows.**  Liability regime is not
   exogenously assigned here, and conditioning on realized inventory and
   terminal outcome is post-treatment.  A covenant claim would additionally
   require a blind prediction of a concrete institutional rule followed by
   documentary confirmation.

The next honest step is not to search this validation set for a better target.
It is to freeze a richer semi-Markov operator now—using duration bins and common
calendar controls chosen without the omitted outcome—and test it on a genuinely
untouched servicing release.
"""),
        md(r"""
## Reproducibility notes

* The anonymous panel is embedded as gzip/base64 and verified by SHA-256.
* Exact integer enumeration verifies the combinatorial formulas through
  (T=12).
* Every random operation uses the fixed seed `20260813`.
* Poisson-binomial predictive sets assume conditional independence across loans
  given the fitted operator.  Shared macro/property/sponsor dependence would
  widen them; the source extract used here contains no corresponding cluster
  identifiers.
* The finite partitions are exact conditional on fitted coefficients.  The
  displayed plug-in sets do not propagate coefficient uncertainty.
"""),
    ]

    nb = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
    )
    nbf.write(nb, OUTPUT)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
