# Fannie fixed-inventory temporal transfer

This repository contains a single-file, fully executed reproduction of the
fixed-inventory temporal-path experiment for matched Fannie Mae multifamily
loans.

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

## Run

```bash
python -m pip install -r requirements.txt
jupyter lab fannie_fixed_inventory_temporal_transfer.ipynb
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

## Reproducibility boundary

The notebook reproduces the reported analysis from the frozen matched cohort.
It does not reproduce the separate extraction and matching pipeline from the
roughly 5.4 million original monthly servicing rows. Hashes for those source
artifacts and for the embedded analysis payload are recorded inside the
notebook.
