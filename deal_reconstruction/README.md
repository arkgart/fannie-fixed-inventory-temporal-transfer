# Fannie deal reconstruction from loan tapes

The main artifact is
[`fannie_deal_reconstruction_from_loan_tapes.ipynb`](fannie_deal_reconstruction_from_loan_tapes.ipynb),
an executed reconstruction report built from the March 2026 Fannie Mae
Multifamily Loan Performance Data.

The rendered aggregate outputs are committed, but the loan-level acquisition
extract and frozen row-level predictions are intentionally not.  Re-execution
requires an authorized local copy of the source tape.  External redistribution
remains subject to Fannie Mae's data terms.

Source documentation:

- [Fannie Mae Multifamily Loan Performance Data](https://capitalmarkets.fanniemae.com/credit-risk-transfer/multifamily-credit-risk-transfer/multifamily-loan-performance-data)
- [MCAS transaction archive](https://capitalmarkets.fanniemae.com/credit-risk-transfer/multifamily-credit-risk-transfer/multifamily-connecticut-avenue-securities/multifamily-connecticut-avenue-securities-transactions)
- [MCIRT transaction archive](https://capitalmarkets.fanniemae.com/credit-risk-transfer/multifamily-credit-risk-transfer/multifamily-credit-insurance-risk-transfer/multifamily-cirt-transactions)

It contains two related tests:

1. out-of-time reconstruction of later MCAS and MCIRT reference-pool
   membership under published pool-size constraints; and
2. exact fixed-count reconstruction of Standard-DUS versus Pari-Passu
   assignments inside forward-held CRT deals.

The second test conditions on the exact assignment count in every deal and
evaluates Fisher's noncentral hypergeometric likelihood with an exact
elementary-symmetric-polynomial recurrence. This removes all common deal-level
odds and tests only the within-deal loan allocation.

## Main findings

- Collateral-only predictions on nine informative forward-held deals attain
  within-deal AUC 0.623 and gain 128.6 conditional-likelihood nats.
- Note terms excluding prepayment language attain AUC 0.670 and gain 253.8
  nats.
- Forbidden documentary metadata collapses to AUC 0.515 and 2.5 nats after
  the fixed deal count is imposed.
- Whole-pool membership is strongly reconstructible for later MCAS pools,
  partially reconstructible for ordinary MCIRT pools, and not reconstructible
  for MCIRT 2024-CF1 beyond its public Credit-Facility eligibility rule.

These are retrospective reconstruction results, not causal liability effects
or recovery of complete contract waterfalls.

## Pipeline

- `extract_loan_level.py` streams the raw monthly tape into one
  acquisition-time row per loan.
- `run_assignment_audit.py` produces frozen chronological and forward-deal
  predictions.
- `evaluate_fixed_count.py` performs the exact conditional evaluation.
- `evaluate_fixed_count_transaction.py` repeats it after collapsing repeated
  transaction-ID bundles.
- `reference_pool_family_metrics.csv` and
  `reference_pool_reconstruction.csv` contain the whole-pool holdout readouts.
- `AUDIT_REPORT.md` is the full claim-and-limit ledger.

Rebuild the uncommitted local inputs, then run the notebook:

```bash
python extract_loan_level.py --source /path/to/FNMA_MF_Loan_Performance_Data.csv
python run_assignment_audit.py
python evaluate_fixed_count.py
python evaluate_fixed_count_transaction.py

MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-cache \
  jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 \
  fannie_deal_reconstruction_from_loan_tapes.ipynb
```
