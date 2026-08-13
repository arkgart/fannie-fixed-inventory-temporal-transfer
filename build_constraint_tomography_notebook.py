from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "fannie_fixed_inventory_temporal_transfer.ipynb"
OUTPUT = ROOT / "fannie_latent_constraint_tomography.ipynb"


def literal_assignment(source: str, name: str):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise KeyError(name)


source_nb = nbformat.read(SOURCE, as_version=4)
payload_cell = next(
    cell.source
    for cell in source_nb.cells
    if cell.cell_type == "code" and "EMBEDDED_CSV_GZIP_B64" in cell.source
)
payload = literal_assignment(payload_cell, "EMBEDDED_CSV_GZIP_B64")
payload_hash = literal_assignment(payload_cell, "EXPECTED_PAYLOAD_SHA256")
payload_rows = literal_assignment(payload_cell, "EXPECTED_ROWS")
payload_bytes = literal_assignment(payload_cell, "EXPECTED_CSV_BYTES")
wrapped_payload = "\n".join(
    f'    "{line}"' for line in textwrap.wrap(payload, width=100)
)


title = r"""# Latent constraint tomography in fixed-inventory mortgage paths

## An exact stress test of the covenant-reconstruction hypothesis

A contract can be viewed as a feasible-set operator: it makes some cash-flow
paths possible, rules out others, and may create binding clocks or thresholds.
This notebook asks whether the matched Fannie Mae paths contain that sharper
geometry after the event inventory is fixed.

We test three increasingly demanding claims:

1. **Hard support restriction.** Does either regime exclude a nontrivial range
   of delinquency-to-default lags?
2. **Binding clock.** Is probability mass locally concentrated at a particular
   integer month such as 6, 12, or 24?
3. **Regime-specific timing deformation.** After conditioning away one shared
   within-window odds factor, is an additional Standard-DUS factor detected?

### Result in one sentence

The cohort strongly rejects uniform within-loan event timing in **both**
regimes. Observed qualifying episodes contradict the proposed 6-, 12-, and
24-month hard gates, and the exact conditional tests detect no liability-arm
difference in the chosen within-window odds family.

This is a useful negative result. It separates ordinary mortgage-state dynamics
from evidence that could reasonably be called a recovered contractual
constraint.

### Scope

The analysis is self-contained and starts from the same embedded anonymized
6,242-loan cohort as the main experiment. Its finite distributions come from
coefficient extraction, not simulation. Liability assignment remains
observational; all regime comparisons are diagnostics of conditional
association, not estimates of $\operatorname{do}(L)$. Conditioning on event
inventory, endpoint identity, and endpoint date is post-treatment conditioning:
it targets a within-fiber comparison, not the total effect of the liability.
"""


imports = r'''from __future__ import annotations

import base64
import gzip
import hashlib
import io
import math
import platform
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

try:
    get_ipython().run_line_magic("matplotlib", "inline")
except NameError:
    pass

SEED = 20260813
HORIZON = 120

mpl.rcParams.update(
    {
        "figure.figsize": (8.0, 4.6),
        "figure.dpi": 120,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
    }
)
'''


data_markdown = r"""## 1. Embedded cohort and event alphabet

The payload contains only the matched cell, liability arm, frozen acquisition
covariates, event ages, and eventual recovery mark. It has no loan identifier.
Its SHA-256 digest is verified before parsing.

The event alphabet is:

- `D`: entry into serious delinquency;
- `C`: return from serious delinquency to current;
- `P`: voluntary prepayment;
- `F`: severe credit event;
- `O`: every other eligible preterminal month.

`P` and `F` are absorbing by construction. Zeros after those events are
therefore extraction rules, not inferred covenants.
"""


data_code = f'''EMBEDDED_CSV_GZIP_B64 = (\n{wrapped_payload}\n)\n\nEXPECTED_PAYLOAD_SHA256 = "{payload_hash}"\nEXPECTED_ROWS = {payload_rows}\nEXPECTED_CSV_BYTES = {payload_bytes}\n\ncsv_payload = gzip.decompress(base64.b64decode(EMBEDDED_CSV_GZIP_B64))\nassert len(csv_payload) == EXPECTED_CSV_BYTES\nassert hashlib.sha256(csv_payload).hexdigest() == EXPECTED_PAYLOAD_SHA256\ncohort = pd.read_csv(io.BytesIO(csv_payload))\nassert len(cohort) == EXPECTED_ROWS\n\n\ndef parse_ages(value):\n    if pd.isna(value) or str(value).strip() == "":\n        return tuple()\n    return tuple(int(float(x)) for x in str(value).split(";") if x != "")\n\n\nfor atom in ["D", "C", "P", "F"]:\n    cohort[f"{{atom}}_ages"] = cohort[f"{{atom}}_ages"].map(parse_ages)\n    cohort[f"K_{{atom}}"] = cohort[f"{{atom}}_ages"].map(len).astype(int)\n\n\ndef terminal_age(row):\n    endpoint = tuple(row.P_ages) + tuple(row.F_ages)\n    return int(endpoint[0]) if endpoint else HORIZON\n\n\ncohort["active_preterminal_months"] = [terminal_age(row) for row in cohort.itertuples(index=False)]\nparts = cohort["block_id"].str.split("|", regex=False)\ncohort["acquisition_year"] = parts.str[0].astype(int)\ncohort["acquisition_quarter"] = parts.str[1].astype(int)\ncohort["vintage_quarter"] = (\n    cohort["acquisition_year"].astype(str) + "Q" + cohort["acquisition_quarter"].astype(str)\n)\n\nassert cohort["row_id"].is_unique\nassert set(cohort["L"]) == {{"StandardDUS", "PariPassu"}}\nassert cohort.groupby("L").size().to_dict() == {{"PariPassu": 3121, "StandardDUS": 3121}}\nassert cohort["block_id"].nunique() == 2314\nassert cohort[["K_P", "K_F"]].sum(axis=1).le(1).all()\nfor row in cohort.itertuples(index=False):\n    for ages in (row.D_ages, row.C_ages, row.P_ages, row.F_ages):\n        assert ages == tuple(sorted(set(ages)))\n    assert all(0 <= age < row.active_preterminal_months for age in row.D_ages + row.C_ages)\n    assert all(0 <= age < HORIZON for age in row.P_ages + row.F_ages)\n\ndisplay(\n    pd.DataFrame(\n        {{\n            "quantity": ["loans", "loans per arm", "matched cells", "payload SHA-256"],\n            "value": [len(cohort), len(cohort) // 2, cohort.block_id.nunique(), EXPECTED_PAYLOAD_SHA256],\n        }}\n    )\n)\ndisplay(cohort.groupby("L")[["K_D", "K_C", "K_P", "K_F"]].sum().astype(int))\n'''


math_markdown = r"""## 2. Exact fixed-loan-inventory laws

Consider one stratum and one liability arm. For loan $i$, let

\[
T_i=\text{eligible preterminal months},
\qquad K_i=\text{observed delinquency entries}.
\]

For the cumulative $D$-before-$F$ proximity window $1\le F-D\le h$, put

\[
S_i(h)=\mathbf 1_{\{F_i=1\}}\min(h,T_i).
\]

Under uniform placement of that loan's fixed $D$ inventory,

\[
X_i(h)\mid T_i,S_i(h),K_i
\sim \operatorname{Hypergeom}(T_i,S_i(h),K_i),
\]

so

\[
\Pr\{X_i=x\}
=\frac{\binom{S_i}{x}\binom{T_i-S_i}{K_i-x}}{\binom{T_i}{K_i}}.
\]

Convolving the loan laws gives an arm law $a_L(x)$. This conditioning keeps
each delinquency token on its observed loan, so the remaining comparison is
about timing within loans rather than reassignment across names. Numerical
probabilities are evaluated in log space.

### Removing one shared timing enrichment

Uniform placement is intentionally severe: mortgage defaults naturally follow
distress. To isolate a liability-specific deformation, allow both arms in a
chosen stratum to share one constant within-window versus outside-window odds
$\omega_h$. If Standard DUS has an additional factor $e^\gamma$, then

\[
\Pr(X_D=x,X_P=R-x)
\propto
a_D(x)a_P(R-x)\,\omega_h^R e^{\gamma x}.
\]

Conditioning on the total $R=X_D+X_P$ cancels $\omega_h$ exactly. Under the
regime-neutral null $\gamma=0$,

\[
\Pr(X_D=x\mid R)
\propto a_D(x)a_P(R-x).
\]

This removes that common one-parameter *mass contraction* into the chosen
window. It does not remove duration dependence, name-specific weights,
calendar effects within a stratum, or contract-by-risk interactions.

Throughout, an ``exact two-sided'' value is the null probability of outcomes
at least as far from the null mean as the observation. This convention is
fixed in advance and used consistently for every finite probability law below.
"""


math_code = r'''def log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hypergeom_pmf(m: int, s: int, k: int) -> np.ndarray:
    lo = max(0, k - (m - s))
    hi = min(k, s)
    out = np.zeros(hi + 1, dtype=float)
    if hi < lo:
        return out
    values = np.arange(lo, hi + 1)
    logs = np.array(
        [log_comb(s, x) + log_comb(m - s, k - x) - log_comb(m, k) for x in values]
    )
    weights = np.exp(logs - logs.max())
    weights /= weights.sum()
    out[lo : hi + 1] = weights
    return out


def convolve_all(pmfs) -> np.ndarray:
    out = np.array([1.0])
    for pmf in pmfs:
        if len(pmf) > 1:
            out = np.convolve(out, pmf)
    out /= out.sum()
    return out


def finite_two_sided(observed: int, pmf: np.ndarray) -> float:
    """Exact mass at outcomes at least as far from the null mean."""
    values = np.arange(len(pmf))
    mean = float(values @ pmf)
    value = float(pmf[np.abs(values - mean) >= abs(observed - mean) - 1e-12].sum())
    return min(1.0, max(0.0, value))


def observed_pair_count(frame: pd.DataFrame, source: str, endpoint: str, h: int, exact=False) -> int:
    total = 0
    for left, right in zip(frame[f"{source}_ages"], frame[f"{endpoint}_ages"]):
        for a in left:
            for b in right:
                lag = int(b - a)
                total += int(lag == h if exact else 1 <= lag <= h)
    return total


def loan_window_slots(row, h: int, exact=False, endpoint="F") -> int:
    if int(getattr(row, f"K_{endpoint}")) != 1:
        return 0
    t = int(row.active_preterminal_months)
    return int(t >= h) if exact else min(h, t)


def arm_timing_base(frame: pd.DataFrame, regime: str, h: int, exact=False):
    """Fixed-loan-inventory timing law for one arm of one stratum."""
    arm = frame[frame["L"].eq(regime)]
    pmfs = []
    expected = 0.0
    for row in arm.itertuples(index=False):
        t = int(row.active_preterminal_months)
        k = int(row.K_D)
        s = loan_window_slots(row, h, exact=exact, endpoint="F")
        if k and s:
            pmfs.append(hypergeom_pmf(t, s, k))
            expected += k * s / t
    observed = observed_pair_count(arm, "D", "F", h, exact=exact)
    return observed, convolve_all(pmfs), expected


def uniform_arm_distribution(frame: pd.DataFrame, regime: str, h: int, exact=False):
    observed, pmf, _ = arm_timing_base(frame, regime, h, exact=exact)
    return observed, pmf


def one_common_enrichment_stratum(frame: pd.DataFrame, h: int, exact=False):
    x_dus, base_dus, expected_dus = arm_timing_base(
        frame, "StandardDUS", h, exact=exact
    )
    x_pari, base_pari, expected_pari = arm_timing_base(
        frame, "PariPassu", h, exact=exact
    )
    r = x_dus + x_pari
    lo = max(0, r - (len(base_pari) - 1))
    hi = min(len(base_dus) - 1, r)
    values = np.arange(lo, hi + 1)
    weights = np.array([base_dus[x] * base_pari[r - x] for x in values])
    if not np.any(weights > 0):
        raise ValueError("observed conditional total is outside the fixed-inventory support")
    weights /= weights.sum()
    pmf = np.zeros(hi + 1)
    pmf[lo : hi + 1] = weights
    diagnostics = {
        "observed DUS": x_dus,
        "observed Pari": x_pari,
        "uniform DUS expectation": expected_dus,
        "uniform Pari expectation": expected_pari,
    }
    return x_dus, pmf, diagnostics


def common_enrichment_distribution(frame: pd.DataFrame, h: int, strata=None, exact=False):
    groups = [("all", frame)] if strata is None else frame.groupby(strata, observed=True)
    observed = 0
    pmfs = []
    n_strata = 0
    for _, group in groups:
        if set(group["L"]) != {"StandardDUS", "PariPassu"}:
            continue
        x, pmf, _ = one_common_enrichment_stratum(group, h, exact=exact)
        observed += x
        pmfs.append(pmf)
        n_strata += 1
    return observed, convolve_all(pmfs), n_strata


def tilted_pmf(base_pmf: np.ndarray, gamma: float) -> np.ndarray:
    values = np.arange(len(base_pmf))
    log_base = np.full(len(base_pmf), -math.inf)
    positive = base_pmf > 0
    log_base[positive] = np.log(base_pmf[positive])
    z = log_base + gamma * values
    z -= np.max(z)
    out = np.exp(z)
    return out / out.sum()


def bisect_root(function, left=-60.0, right=60.0, iterations=240) -> float:
    f_left = function(left)
    f_right = function(right)
    if f_left == 0:
        return left
    if f_right == 0:
        return right
    if f_left * f_right > 0:
        return -math.inf if f_left > 0 and f_right > 0 else math.inf
    for _ in range(iterations):
        middle = (left + right) / 2
        f_middle = function(middle)
        if f_left * f_middle <= 0:
            right = middle
        else:
            left, f_left = middle, f_middle
    return (left + right) / 2


def odds_ratio_interval(observed: int, base_pmf: np.ndarray, alpha=0.05):
    values = np.arange(len(base_pmf))
    support = values[base_pmf > 0]
    if observed <= support.min():
        mle = -math.inf
    elif observed >= support.max():
        mle = math.inf
    else:
        mle = bisect_root(lambda g: float(values @ tilted_pmf(base_pmf, g)) - observed)
    lower = bisect_root(
        lambda g: float(tilted_pmf(base_pmf, g)[values >= observed].sum()) - alpha / 2
    )
    upper = bisect_root(
        lambda g: float(tilted_pmf(base_pmf, g)[values <= observed].sum()) - alpha / 2
    )
    return mle, lower, upper
'''


support_markdown = r"""## 3. Support audit: hard gates are directly falsifiable

A hard lower gate $F-D\ge m$ is rejected by one reliable qualifying episode
below $m$. A hard upper gate $F-D\le m$ is rejected by one above it. We define
the episode conservatively as the most recent $D$ before $F$ with no intervening
$C$. This test needs no probability model, but it does require that monthly
reporting, event definitions, and episode linkage are accurate.

The table first enumerates every positive-lag pair, then audits qualifying
$D\to F$ episodes separately. It distinguishes genuine observed support from
zeros imposed by the extraction rule.
"""


support_code = r'''def all_lags(frame: pd.DataFrame, source: str, target: str):
    return [
        int(b - a)
        for left, right in zip(frame[f"{source}_ages"], frame[f"{target}_ages"])
        for a in left
        for b in right
        if b > a
    ]


def qualifying_d_to_f_lags(frame: pd.DataFrame):
    """Latest D before F, excluding a candidate followed by an intervening C."""
    out = []
    for row in frame.itertuples(index=False):
        for f in row.F_ages:
            candidates = [
                d
                for d in row.D_ages
                if d < f and not any(d < c < f for c in row.C_ages)
            ]
            if candidates:
                out.append(int(f - max(candidates)))
    return out


paths = [("D", "F"), ("D", "C"), ("C", "P"), ("D", "P"), ("C", "F")]
support_rows = []
for regime in ["StandardDUS", "PariPassu"]:
    arm = cohort[cohort["L"].eq(regime)]
    for source, target in paths:
        lags = all_lags(arm, source, target)
        support_rows.append(
            {
                "regime": regime,
                "path": f"{source}→{target}",
                "positive-lag pairs": len(lags),
                "minimum lag": min(lags) if lags else np.nan,
                "maximum lag": max(lags) if lags else np.nan,
                "pairs within 24 months": sum(x <= 24 for x in lags),
            }
        )
support_table = pd.DataFrame(support_rows)
display(support_table)

episode_rows = []
for regime in ["StandardDUS", "PariPassu"]:
    lags = qualifying_d_to_f_lags(cohort[cohort["L"].eq(regime)])
    episode_rows.append(
        {
            "regime": regime,
            "qualifying episodes": len(lags),
            "minimum lag": min(lags),
            "maximum lag": max(lags),
            "episodes within 24 months": sum(x <= 24 for x in lags),
        }
    )
episode_table = pd.DataFrame(episode_rows)
display(Markdown("#### Conservatively linked $D\\to F$ episodes"))
display(episode_table)

gate_rows = []
for regime in ["StandardDUS", "PariPassu"]:
    lags = qualifying_d_to_f_lags(cohort[cohort["L"].eq(regime)])
    for gate in [2, 6, 12, 24]:
        gate_rows.append(
            {
                "regime": regime,
                "candidate lower gate": gate,
                "violations": sum(lag < gate for lag in lags),
                "status": "falsified" if any(lag < gate for lag in lags) else "not falsified",
            }
        )
gate_table = pd.DataFrame(gate_rows)
display(Markdown("#### Direct lower-gate tests"))
display(gate_table)

assert episode_table.query("regime == 'StandardDUS'")["minimum lag"].iloc[0] == 1
assert episode_table.query("regime == 'PariPassu'")["minimum lag"].iloc[0] == 2
assert episode_table["maximum lag"].gt(24).all()
'''


uniform_markdown = r"""## 4. Both regimes reject uniform delinquency timing within loans

We now compare observed cumulative $D$-before-$F$ pairs with the exact
fixed-loan-inventory expectation. Exactness here means exact under the stated
uniform-placement reference law; conditioning alone does not make real mortgage
months exchangeable. Rejection can reflect ordinary state dependence,
seasoning, or calendar hazards and cannot by itself identify a covenant.

A binding clock should also create a local spike. For each candidate month
$m$, we therefore compare the exact-lag count at $m$ with the two adjacent
lags, conditioning on their combined count. This cancels a constant enrichment
of the entire three-month band. It is an exact test of local flatness under the
fixed-loan-inventory reference law, not a test against every possible smooth
duration model.
"""


uniform_code = r'''uniform_rows = []
for h in [3, 6, 12, 24]:
    for regime in ["StandardDUS", "PariPassu"]:
        observed, pmf = uniform_arm_distribution(cohort, regime, h)
        values = np.arange(len(pmf))
        uniform_rows.append(
            {
                "window h": h,
                "regime": regime,
                "observed": observed,
                "exact expectation": float(values @ pmf),
                "exact two-sided p": finite_two_sided(observed, pmf),
            }
        )
uniform_table = pd.DataFrame(uniform_rows)
display(uniform_table)

horizons = np.arange(1, 37)
curves = {}
for regime in ["StandardDUS", "PariPassu"]:
    observed_curve = []
    expected_curve = []
    for h in horizons:
        observed, _, expected = arm_timing_base(cohort, regime, int(h))
        observed_curve.append(observed)
        expected_curve.append(expected)
    curves[regime] = (np.array(observed_curve), np.array(expected_curve))

fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), sharey=True)
for ax, regime, title in zip(
    axes,
    ["StandardDUS", "PariPassu"],
    ["Standard DUS", "Pari Passu"],
):
    observed_curve, expected_curve = curves[regime]
    ax.step(horizons, observed_curve, where="post", color="black", label="observed")
    ax.plot(horizons, expected_curve, color="0.55", ls="--", label="fixed-inventory expectation")
    ax.set_title(title)
    ax.set_xlabel("maximum D→F lag h (months)")
    ax.legend(frameon=False)
axes[0].set_ylabel("cumulative D-before-F pairs")
fig.suptitle("Both regimes concentrate delinquency before severe credit events")
fig.tight_layout()
plt.show()

assert uniform_table["exact expectation"].ge(0).all()
assert uniform_table["exact two-sided p"].between(0, 1).all()


def convolve_joint(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    out = np.zeros(
        (left.shape[0] + right.shape[0] - 1, left.shape[1] + right.shape[1] - 1)
    )
    for i, j in np.argwhere(left > 0):
        out[i : i + right.shape[0], j : j + right.shape[1]] += left[i, j] * right
    return out


def local_clock_distribution(frame: pd.DataFrame, regime: str, month: int):
    """Center-versus-adjacent-lags law, conditional on the local three-month total."""
    arm = frame[frame["L"].eq(regime)]
    joint = np.ones((1, 1))
    observed_center = 0
    observed_shoulders = 0
    for row in arm.itertuples(index=False):
        if int(row.K_F) != 1:
            continue
        t = int(row.active_preterminal_months)
        k = int(row.K_D)
        center_slots = int(1 <= month <= t)
        shoulder_slots = int(1 <= month - 1 <= t) + int(1 <= month + 1 <= t)
        outside_slots = t - center_slots - shoulder_slots
        local = np.zeros((center_slots + 1, shoulder_slots + 1))
        for c in range(center_slots + 1):
            for s in range(shoulder_slots + 1):
                outside_events = k - c - s
                if 0 <= outside_events <= outside_slots:
                    log_weight = (
                        log_comb(center_slots, c)
                        + log_comb(shoulder_slots, s)
                        + log_comb(outside_slots, outside_events)
                        - log_comb(t, k)
                    )
                    local[c, s] = math.exp(log_weight)
        local /= local.sum()
        joint = convolve_joint(joint, local)
        lags = [int(f - d) for d in row.D_ages for f in row.F_ages if f > d]
        observed_center += sum(lag == month for lag in lags)
        observed_shoulders += sum(lag in {month - 1, month + 1} for lag in lags)

    local_total = observed_center + observed_shoulders
    pmf = np.zeros(joint.shape[0])
    for c in range(joint.shape[0]):
        s = local_total - c
        if 0 <= s < joint.shape[1]:
            pmf[c] = joint[c, s]
    if pmf.sum() == 0:
        raise ValueError("observed local total is outside the fixed-inventory support")
    pmf /= pmf.sum()
    return observed_center, observed_shoulders, pmf


# A binding clock should create a local spike, not merely a broad cumulative
# excess. Conditioning on the total number of D events in {m-1,m,m+1} cancels
# any constant enrichment of that entire three-month band.
clock_rows = []
for month in [6, 12, 24]:
    for regime in ["StandardDUS", "PariPassu"]:
        center, shoulders, pmf = local_clock_distribution(cohort, regime, month)
        values = np.arange(len(pmf))
        clock_rows.append(
            {
                "candidate month": month,
                "regime": regime,
                "center count": center,
                "adjacent count": shoulders,
                "conditional center expectation": float(values @ pmf),
                "exact mean-distance p": finite_two_sided(center, pmf),
            }
        )
clock_table = pd.DataFrame(clock_rows)
display(Markdown("#### Exact local clock audit"))
display(clock_table)

clock_scan_rows = []
for regime in ["StandardDUS", "PariPassu"]:
    for month in range(2, HORIZON - 1):
        center, shoulders, pmf = local_clock_distribution(cohort, regime, month)
        clock_scan_rows.append(
            {
                "regime": regime,
                "month": month,
                "center count": center,
                "adjacent count": shoulders,
                "p": finite_two_sided(center, pmf),
            }
        )
clock_scan = pd.DataFrame(clock_scan_rows)
clock_scan_summary = (
    clock_scan.sort_values(["regime", "p", "month"])
    .groupby("regime", as_index=False)
    .first()
    .rename(columns={"p": "minimum unadjusted p"})
)
clock_scan_summary["Bonferroni upper bound"] = np.minimum(
    1.0, (HORIZON - 3) * clock_scan_summary["minimum unadjusted p"]
)
display(Markdown("#### Exploratory local-clock scan"))
display(clock_scan_summary)
assert clock_table["exact mean-distance p"].between(0, 1).all()
'''


regime_markdown = r"""## 5. Does liability structure change the conditional window odds?

The uniform-null result is strong in both arms, so the sharper question is
whether their within-versus-outside-window odds differ. We condition away one
common constant window-odds factor and repeat the comparison at four levels:

- one pooled stratum;
- acquisition year;
- acquisition year-quarter;
- the original exact matching cell.

Finer strata remove more common heterogeneity but need overlap of rare events
in both arms. Exact-cell conditioning is therefore included as a power audit:
when its support collapses to one point, it contains no comparative timing
information. These tests do not compare arbitrary timing laws; they test the
specified conditional window-odds family.
"""


regime_code = r'''stratifications = [
    ("pooled", None),
    ("acquisition year", "acquisition_year"),
    ("acquisition year-quarter", "vintage_quarter"),
    ("exact matching cell", "block_id"),
]
comparison_rows = []
comparison_pmfs = {}
for label, key in stratifications:
    observed, pmf, n_strata = common_enrichment_distribution(cohort, 24, strata=key)
    values = np.arange(len(pmf))
    support = values[pmf > 1e-15]
    row = {
        "stratification": label,
        "strata": n_strata,
        "observed DUS hits": observed,
        "null expected DUS hits": float(values @ pmf),
        "exact two-sided p": finite_two_sided(observed, pmf),
        "effective support": f"{support.min()}–{support.max()}",
    }
    if len(support) > 1:
        mle, lower, upper = odds_ratio_interval(observed, pmf)
        row.update(
            {
                "conditional odds ratio": math.exp(mle),
                "95% CI lower": math.exp(lower),
                "95% CI upper": math.exp(upper),
            }
        )
    else:
        row.update(
            {
                "conditional odds ratio": np.nan,
                "95% CI lower": np.nan,
                "95% CI upper": np.nan,
            }
        )
    comparison_rows.append(row)
    comparison_pmfs[label] = (observed, pmf)
comparison_table = pd.DataFrame(comparison_rows)
display(comparison_table)

# Pooled cumulative and exact-lag scans. These are exploratory families, so the
# minimum pointwise p-value is reported with a conservative Bonferroni bound.
cumulative_scan = []
lag_scan = []
for h in range(1, HORIZON):
    observed, pmf, _ = common_enrichment_distribution(cohort, h, strata=None, exact=False)
    cumulative_scan.append((h, observed, float(np.arange(len(pmf)) @ pmf), finite_two_sided(observed, pmf)))
    observed_lag, pmf_lag, _ = common_enrichment_distribution(cohort, h, strata=None, exact=True)
    lag_scan.append((h, observed_lag, float(np.arange(len(pmf_lag)) @ pmf_lag), finite_two_sided(observed_lag, pmf_lag)))

cumulative_scan = pd.DataFrame(
    cumulative_scan, columns=["h", "observed DUS", "expected DUS", "p"]
)
lag_scan = pd.DataFrame(lag_scan, columns=["lag", "observed DUS", "expected DUS", "p"])
best_cumulative = cumulative_scan.loc[cumulative_scan["p"].idxmin()]
best_lag = lag_scan.loc[lag_scan["p"].idxmin()]
scan_summary = pd.DataFrame(
    [
        {
            "family": "cumulative windows 1:h",
            "selected month": int(best_cumulative.h),
            "minimum unadjusted p": best_cumulative.p,
            "Bonferroni upper bound": min(1.0, (HORIZON - 1) * best_cumulative.p),
        },
        {
            "family": "exact lag bins",
            "selected month": int(best_lag.lag),
            "minimum unadjusted p": best_lag.p,
            "Bonferroni upper bound": min(1.0, (HORIZON - 1) * best_lag.p),
        },
    ]
)
display(Markdown("#### Exploratory clock scan"))
display(scan_summary)

fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
axes[0].plot(cumulative_scan.h, cumulative_scan.p, color="black", lw=1.0)
axes[0].axhline(0.05, color="0.6", ls="--", lw=0.8)
for clock in [6, 12, 24]:
    axes[0].axvline(clock, color="0.82", lw=0.7)
axes[0].set_xlabel("cumulative horizon h (months)")
axes[0].set_ylabel("exact two-sided p-value")
axes[0].set_title("Arm difference after a shared window factor")

max_lag_plot = 36
dus_lags = all_lags(cohort[cohort["L"].eq("StandardDUS")], "D", "F")
pari_lags = all_lags(cohort[cohort["L"].eq("PariPassu")], "D", "F")
bins = np.arange(0.5, max_lag_plot + 1.5)
axes[1].hist(
    [dus_lags, pari_lags],
    bins=bins,
    histtype="step",
    color=["black", "0.55"],
    label=["Standard DUS", "Pari Passu"],
)
for clock in [6, 12, 24]:
    axes[1].axvline(clock, color="0.82", lw=0.7)
axes[1].set_xlim(0.5, max_lag_plot + 0.5)
axes[1].set_xlabel("exact D-before-F lag (months)")
axes[1].set_ylabel("observed pairs")
axes[1].set_title("No sharp 6-, 12-, or 24-month clock")
axes[1].legend(frameon=False)
fig.tight_layout()
plt.show()

pooled_row = comparison_table.query("stratification == 'pooled'").iloc[0]
assert 0 <= pooled_row["exact two-sided p"] <= 1
assert cumulative_scan["p"].between(0, 1).all()
assert lag_scan["p"].between(0, 1).all()
'''


holdout_markdown = r"""## 6. Pseudo-holdout stability

To illustrate the proper discovery/validation workflow, matched blocks are split
by a fixed hash that uses no outcome. We scan horizons in one half, freeze the
smallest-$p$ horizon, and test that single horizon in the other half.

Because this analysis was designed after seeing the full experiment, this is a
**pseudo-holdout diagnostic**, not a prospective validation. Its purpose is to
show whether a candidate clock is stable enough to justify external testing.
"""


holdout_code = r'''def discovery_block(block_id: str) -> bool:
    digest = hashlib.blake2b(
        (str(block_id) + f"|{SEED}|constraint-tomography").encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") < 2**63


cohort["pseudo_split"] = np.where(
    cohort["block_id"].map(discovery_block), "discovery", "validation"
)

split_rows = []
for split in ["discovery", "validation"]:
    frame = cohort[cohort["pseudo_split"].eq(split)]
    for h in range(1, HORIZON):
        observed, pmf, _ = common_enrichment_distribution(frame, h, strata=None)
        split_rows.append(
            {
                "split": split,
                "h": h,
                "observed DUS": observed,
                "expected DUS": float(np.arange(len(pmf)) @ pmf),
                "p": finite_two_sided(observed, pmf),
            }
        )
split_scan = pd.DataFrame(split_rows)
discovery_best = split_scan[split_scan.split.eq("discovery")].sort_values(["p", "h"]).iloc[0]
selected_h = int(discovery_best.h)
validation_result = split_scan[
    split_scan.split.eq("validation") & split_scan.h.eq(selected_h)
].iloc[0]

holdout_rows = []
for stage, split, scan_row in [
    ("discovery scan", "discovery", discovery_best),
    ("validation at frozen horizon", "validation", validation_result),
]:
    frame = cohort[cohort["pseudo_split"].eq(split)]
    observed, pmf, _ = common_enrichment_distribution(frame, selected_h, strata=None)
    support = np.flatnonzero(pmf > 1e-15)
    if len(support) > 1:
        mle, lower, upper = odds_ratio_interval(observed, pmf)
        odds, odds_lower, odds_upper = math.exp(mle), math.exp(lower), math.exp(upper)
    else:
        odds = odds_lower = odds_upper = np.nan
    holdout_rows.append(
        {
            "stage": stage,
            "frozen horizon": selected_h,
            "unadjusted p": scan_row.p,
            "observed DUS hits": scan_row["observed DUS"],
            "expected DUS hits": scan_row["expected DUS"],
            "conditional odds ratio": odds,
            "95% CI lower": odds_lower,
            "95% CI upper": odds_upper,
            "support width": int(support[-1] - support[0]),
        }
    )
holdout_table = pd.DataFrame(holdout_rows)
display(holdout_table)
assert 1 <= selected_h < HORIZON
assert holdout_table["unadjusted p"].between(0, 1).all()
'''


zero_markdown = r"""## 7. Zeros are evidence only when exposure is large

The observed $D\to C\to P$ count is zero in both regimes. That looks like an
excluded path until its exact fixed-inventory expectation is computed.

For a prepayment endpoint at age $T$, the number of admissible $(D,C)$ slot
pairs satisfying $1\le C-D\le6$ and $1\le P-C\le24$ is

\[
G(T)=\sum_{c=\max(0,T-24)}^{T-1}\min(6,c).
\]

Inside a cell-arm with pooled preterminal slots $M$,

\[
E_0A_{DCP}
=G\frac{K_DK_C}{(M)_2}.
\]

If $A$ is a nonnegative integer count, Markov's inequality gives

\[
\Pr_0(A=0)=1-\Pr_0(A\ge1)\ge1-E_0A.
\]

Thus a zero is not a structural-zero signal when its expected exposure is far
below one.
"""


zero_code = r'''def falling(n: int, r: int) -> int:
    out = 1
    for j in range(r):
        out *= n - j
    return out


def dcp_terminal_geometry(t: int, cure=6, prepay=24) -> int:
    return int(sum(min(cure, c) for c in range(max(0, t - prepay), t)))


dcp_rows = []
for regime in ["StandardDUS", "PariPassu"]:
    expected = 0.0
    observed = 0
    for _, block in cohort[cohort["L"].eq(regime)].groupby("block_id", observed=True):
        m = int(block["active_preterminal_months"].sum())
        kd = int(block["K_D"].sum())
        kc = int(block["K_C"].sum())
        geometry = sum(
            dcp_terminal_geometry(int(row.active_preterminal_months))
            for row in block.itertuples(index=False)
            if int(row.K_P) == 1
        )
        if m >= 2:
            expected += geometry * kd * kc / falling(m, 2)
        for row in block.itertuples(index=False):
            observed += sum(
                1
                for d in row.D_ages
                for c in row.C_ages
                for p in row.P_ages
                if 1 <= c - d <= 6 and 1 <= p - c <= 24
            )
    dcp_rows.append(
        {"regime": regime, "observed": observed, "exact expectation": expected}
    )
dcp_table = pd.DataFrame(dcp_rows)
combined_expectation = float(dcp_table["exact expectation"].sum())
zero_lower_bound = max(0.0, 1.0 - combined_expectation)
display(dcp_table)
display(
    pd.DataFrame(
        {
            "quantity": ["combined expectation", "rigorous lower bound on P(A=0)"],
            "value": [combined_expectation, zero_lower_bound],
        }
    )
)

assert int(dcp_table.observed.sum()) == 0
assert math.isclose(combined_expectation, 0.3821732207501791, abs_tol=1e-12)
assert zero_lower_bound > 0.61
'''


conclusion = r"""## 8. What the test establishes

The proposed feasible-set interpretation produces genuinely falsifiable
predictions, but this cohort does not pass the evidentiary threshold for
covenant reconstruction.

1. **The tested hard gates fail.** Conservatively linked Standard DUS episodes
   begin at one month and Pari Passu episodes at two months. Both extend beyond
   24 months, contradicting lower gates at 6, 12, or 24 months and an upper gate
   at 24 months, subject to the accuracy of the monthly event definitions.
2. **Uniform timing fails in both arms.** Within 24 months, Standard records 43
   $D$-before-$F$ pairs against an exact fixed-loan-inventory expectation of
   22.455; Pari records 18 against 8.022. This is strong evidence of ordinary
   state dependence, not by itself of a contractual restriction.
3. **No arm difference is detected in the specified conditional family.**
   After conditioning away one common 24-month window-odds factor, the pooled
   comparison has $p=1.000$ and odds ratio $0.929$ with a wide 95% interval
   $[0.015,19.455]$. Finer vintage strata likewise do not reject, while exact
   matching removes all remaining variation.
4. **No binding clock survives a search.** At 6, 12, and 24 months, none of the
   exact center-versus-adjacent tests rejects. Across all possible centers, the
   smallest unadjusted values are $0.104$ (Standard, month 12) and $0.331$
   (Pari, month 2), both with Bonferroni bound one. The differential cumulative
   and exact-lag scans are also not multiplicity-robust. A pseudo-holdout picks
   month 11 in discovery, but its point estimate changes from odds ratio
   $0.209$ to $1.067$ in validation, with wide overlapping intervals.
5. **The triple-path zero is underpowered.** Its exact combined expectation is
   only about $0.382$, so the null probability of zero is at least $0.618$.

The appropriate conclusion is therefore:

\[
\boxed{
\text{strong common temporal dynamics, but no detected liability-specific
hard constraint or binding clock in the tested families.}
}
\]

### What would be needed next

A credible next-stage experiment should freeze a particular path, inequality,
integer threshold, and direction before observing a new cohort; verify the
prediction out of sample; and then compare the frozen numerical threshold with
contemporaneous contract or servicing documentation. Only that final
institutional match would justify calling a latent statistical constraint a
covenant.

The payload contains no independently specified assignment score $g(X)$ or
contractual cutoff $c$. An assignment-boundary discontinuity therefore cannot
be tested here without choosing the boundary after seeing outcomes. That part
of the proposed tomography requires a separate, frozen assignment design.

These are fiber associations, not total causal effects: endpoint identity,
endpoint date, and event inventory are all conditioned on after liability
assignment. KKT multipliers or covenant shadow prices are not identified here.
Without an independently specified objective, normalized constraints, and
exogenous boundary variation, infinitely many objective/constraint pairs
rationalize the same paths.
"""


final_code = r'''uniform_24 = uniform_table[uniform_table["window h"].eq(24)].set_index("regime")
pooled_common = comparison_table.query("stratification == 'pooled'").iloc[0]
lower_gate_status = {
    f"{row['regime']}:{int(row['candidate lower gate'])}m": row["status"]
    for _, row in gate_table.iterrows()
}
upper_gate_24_status = {
    row["regime"]: "falsified" if int(row["maximum lag"]) > 24 else "not falsified"
    for _, row in episode_table.iterrows()
}
local_clock_minima = {
    row["regime"]: {
        "month": int(row["month"]),
        "minimum_unadjusted_p": float(row["minimum unadjusted p"]),
        "bonferroni_upper_bound": float(row["Bonferroni upper bound"]),
    }
    for _, row in clock_scan_summary.iterrows()
}

result = {
    "tested_lower_gate_status": lower_gate_status,
    "tested_upper_gate_24m_status": upper_gate_24_status,
    "uniform_within_loan_timing_24m": {
        regime: {
            "observed": int(uniform_24.loc[regime, "observed"]),
            "expectation": float(uniform_24.loc[regime, "exact expectation"]),
            "p": float(uniform_24.loc[regime, "exact two-sided p"]),
        }
        for regime in ["StandardDUS", "PariPassu"]
    },
    "conditional_window_odds_24m_pooled": {
        "observed_DUS": int(pooled_common["observed DUS hits"]),
        "null_expected_DUS": float(pooled_common["null expected DUS hits"]),
        "mean_distance_p": float(pooled_common["exact two-sided p"]),
        "odds_ratio": float(pooled_common["conditional odds ratio"]),
        "ci95": [float(pooled_common["95% CI lower"]), float(pooled_common["95% CI upper"])],
    },
    "local_clock_scan_minima": local_clock_minima,
    "differential_cumulative_scan": {
        "selected_h": int(best_cumulative.h),
        "minimum_unadjusted_p": float(best_cumulative.p),
        "bonferroni_upper_bound": min(1.0, (HORIZON - 1) * float(best_cumulative.p)),
    },
    "differential_exact_lag_scan": {
        "selected_lag": int(best_lag.lag),
        "minimum_unadjusted_p": float(best_lag.p),
        "bonferroni_upper_bound": min(1.0, (HORIZON - 1) * float(best_lag.p)),
    },
    "dcp_zero_expectation": combined_expectation,
    "dcp_zero_probability_lower_bound": zero_lower_bound,
    "pseudo_holdout": {
        "selected_h": selected_h,
        "discovery_odds_ratio": float(holdout_table.iloc[0]["conditional odds ratio"]),
        "validation_odds_ratio": float(holdout_table.iloc[1]["conditional odds ratio"]),
        "validation_p": float(validation_result.p),
    },
    "interpretation": (
        "Strong common temporal state dynamics, but no detected liability-specific "
        "hard constraint or binding clock in the tested families."
    ),
    "versions": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": mpl.__version__,
        "platform": platform.platform(),
    },
}
display(result)
'''


nb = nbformat.v4.new_notebook()
nb.metadata = source_nb.metadata
nb.cells = [
    nbformat.v4.new_markdown_cell(title),
    nbformat.v4.new_code_cell(imports),
    nbformat.v4.new_markdown_cell(data_markdown),
    nbformat.v4.new_code_cell(data_code),
    nbformat.v4.new_markdown_cell(math_markdown),
    nbformat.v4.new_code_cell(math_code),
    nbformat.v4.new_markdown_cell(support_markdown),
    nbformat.v4.new_code_cell(support_code),
    nbformat.v4.new_markdown_cell(uniform_markdown),
    nbformat.v4.new_code_cell(uniform_code),
    nbformat.v4.new_markdown_cell(regime_markdown),
    nbformat.v4.new_code_cell(regime_code),
    nbformat.v4.new_markdown_cell(holdout_markdown),
    nbformat.v4.new_code_cell(holdout_code),
    nbformat.v4.new_markdown_cell(zero_markdown),
    nbformat.v4.new_code_cell(zero_code),
    nbformat.v4.new_markdown_cell(conclusion),
    nbformat.v4.new_code_cell(final_code),
]
nb.metadata.setdefault("kernelspec", {})
nb.metadata["kernelspec"].update(
    {"display_name": "Python 3", "language": "python", "name": "python3"}
)
nbformat.write(nb, OUTPUT)
print(OUTPUT)
