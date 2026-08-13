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

[fannie_projective_signature_holdout.ipynb](fannie_projective_signature_holdout.ipynb)
tests the stronger reconstruction proposal on an anonymous 68,428-loan panel.
It contains:

- an exact stars-and-bars reduction of every binary fixed-inventory path to
  its distress-run count and two endpoint bits;
- a proof that only a projective transition cross-ratio is intrinsically
  identifiable after conditioning on the inventory;
- exhaustive integer audits through path length 12;
- a 2000--2017 fit and 2018--2022 out-of-vintage validation split;
- pooled and liability-specific projective operators;
- a genuinely omitted target: the presence of a run of at least three
  distressed months, evaluated by an exact marked partition;
- whole-path, proper-score, Poisson-binomial calibration, and vintage-stability
  diagnostics; and
- a prespecified pass/fail table that reports a failed reconstruction rather
  than converting partial score improvement into a covenant claim.

[extract_binary_signature_panel.py](extract_binary_signature_panel.py)
streams the public servicing file and rebuilds the anonymous
sufficient-statistic panel.
[build_projective_signature_notebook.py](build_projective_signature_notebook.py)
embeds that panel in the notebook with a SHA-256 check.
Pass the public monthly servicing CSV explicitly with the extractor's
--source option; no machine-specific raw-data path is stored in the script.
The public source used for the executed notebook has SHA-256
03bfed4134ef833cae4931ca2a57f4e8297db3d0950b5c1f7c6822b039b0fbbd.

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

Replace it with fannie_projective_signature_holdout.ipynb to execute the
projective-signature experiment.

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

## Projective-signature holdout readout

The stronger reconstruction test does **not** pass:

- 2 of 597 validation paths occupy a state absent from the fit sample, so the
  strict unpenalized M1 and M2 whole-path scores are both negative infinity;
- on their 595-path common support, M2 improves on M1 by 28.494 nats, but the
  gain is concentrated in Standard DUS;
- on 444 eligible omitted-target paths, M2 improves on M1 by 8.451 nats and
  does so in every one of the ten acquisition-year-by-regime cells;
- Standard DUS nevertheless records only 316 persistent-three paths against
  an M2 plug-in 95% predictive set of 328--337; and
- Pari Passu is calibrated, with 106 observed against a set of 102--106.

The defensible conclusion is therefore narrower: the three-coordinate
liability-associated signature has predictive information, but it is not a
complete reconstruction. The result cannot by itself identify a covenant or a
causal liability effect.

## Reproducibility boundary

The first two notebooks reproduce their reported analyses from the frozen
matched cohort; they do not reproduce the separate matching pipeline from the
roughly 5.4 million original monthly servicing rows. The third notebook embeds
an independently extracted anonymous path-statistic panel, and its streaming
extractor is included. Hashes for the embedded payloads are recorded inside the
notebooks.
