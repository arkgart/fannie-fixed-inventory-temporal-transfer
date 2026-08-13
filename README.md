# Fannie fixed-inventory temporal transfer

This repository contains fully executed, self-contained fixed-inventory
temporal-path experiments for matched Fannie Mae multifamily loans.

## Notebook

[`fannie_fixed_inventory_temporal_transfer.ipynb`](fannie_fixed_inventory_temporal_transfer.ipynb)
contains:

- an embedded, anonymized 6,242-loan matched cohort;
- exact finite-inventory coefficient extraction;
- lifecycle-valid transfer counts for delinquency, cure, prepayment, default,
  and recovery-mark paths;
- nested conditioning that separates within-loan timing from allocation across
  loans;
- balanced-cell liability-regime contrasts;
- literal same-inventory sensitivity analysis;
- deterministic checks and Monte Carlo convergence figures.

The notebook has no raw-data paths, network calls, loan identifiers, or Parquet
dependency. It verifies the embedded CSV payload by SHA-256 before analysis.

[`fannie_latent_constraint_tomography.ipynb`](fannie_latent_constraint_tomography.ipynb)
tests the stronger hypothesis that liability structure can be reconstructed
from hard exclusions, binding clocks, and regime-specific path geometry. It
contains:

- a conservative support audit based on the latest delinquency before default
  with no intervening cure;
- exact fixed-loan-inventory timing laws;
- an exact center-versus-adjacent-month clock test;
- a conditional comparison that cancels one shared within-window odds factor;
- multiplicity-aware scans and a deterministic pseudo-holdout;
- an exact exposure calculation showing why the observed zero count for the
  delinquency-to-cure-to-prepayment path is underpowered.

[`build_constraint_tomography_notebook.py`](build_constraint_tomography_notebook.py)
rebuilds that second notebook while copying the frozen payload and digest from
the primary notebook.

## Run

```bash
python -m pip install -r requirements.txt
jupyter lab fannie_fixed_inventory_temporal_transfer.ipynb
jupyter lab fannie_latent_constraint_tomography.ipynb
```

To execute noninteractively:

```bash
jupyter nbconvert \
  --to notebook \
  --execute \
  --inplace \
  --ExecutePreprocessor.timeout=1200 \
  fannie_fixed_inventory_temporal_transfer.ipynb
```

Replace the final filename with `fannie_latent_constraint_tomography.ipynb` to
execute the constraint experiment.

## Main readout

The matched sample contains 6,242 loans in 2,314 balanced cells. After exact
conditioning on the fixed preterminal event inventory and absorbing endpoints:

- the Standard-DUS-minus-Pari-Passu residual for
  delinquency-to-cure-to-prepayment is -0.064 per 1,000 matched loans;
- the corresponding residual for delinquency-to-severe-credit-event is +3.135
  per 1,000 matched loans.

These are exact inventory-conditioned associations. The public records do not
provide exogenous assignment of liability structure, so the notebook does not
interpret them as assumption-free causal effects.

## Constraint-tomography readout

The concrete gate and clock hypotheses tested here are not supported in this
cohort:

- qualifying Standard-DUS delinquency-to-default episodes range from 1 to 66
  months, and Pari-Passu episodes from 2 to 30 months, contradicting proposed
  lower gates at 6, 12, and 24 months and an upper gate at 24 months;
- both arms strongly reject uniform within-loan delinquency timing, consistent
  with ordinary mortgage-state dependence;
- after conditioning away a common 24-month window-odds factor, the pooled arm
  comparison has exact mean-distance `p = 1.000` and conditional odds ratio
  `0.929` with a very wide 95% interval `[0.015, 19.455]`;
- no candidate local clock is multiplicity-robust, and the discovery choice is
  not stable in the deterministic pseudo-holdout;
- the zero triple-path count has exact reference expectation `0.382`, so its
  null probability of zero is at least `0.618`.

This is a conditional within-fiber diagnostic, not a total causal effect.
Endpoint identity, endpoint date, and event inventory are conditioned on after
liability assignment. Recovering an actual covenant would require a frozen
out-of-sample prediction and subsequent institutional or documentary
confirmation.

## Reproducibility boundary

The notebook reproduces the reported analysis from the frozen matched cohort.
It does not reproduce the separate extraction and matching pipeline from the
roughly 5.4 million original monthly servicing rows. Hashes for those source
artifacts and for the embedded analysis payload are recorded inside the
notebook.
