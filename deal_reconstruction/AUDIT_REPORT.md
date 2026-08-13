# Fannie deal-assignment reconstruction audit

## Scope

This audit starts from the March 2026 Fannie Multifamily Loan Performance
Data monthly tape and asks a deliberately narrow question:

> Can the published loan-level assignment `Standard DUS` versus `Pari Passu`
> be predicted out of sample from information available by loan acquisition?

This is not yet reconstruction of an executed contract graph.  The public tape
contains the loss-sharing label and deal identifiers, but not the complete
clause graph, lender identity, negotiation record, or assignment timestamp.

The executed notebook also asks whether acquisition-time collateral can
reconstruct membership in later MCAS and MCIRT reference pools after the deal
identifiers are hidden.

Raw source SHA-256:

`03bfed4134ef833cae4931ca2a57f4e8297db3d0950b5c1f7c6822b039b0fbbd`

The 5,392,800 monthly records reduce to 73,048 unique loans.  The binary target
contains 68,723 loans: 33,910 Standard DUS and 34,813 Pari Passu.  A previously
sealed full-file scan found no within-loan changes in Loss Sharing Type, so the
public data cannot identify a treatment switch.

## Prediction-time and leakage rules

The valid feature tiers never use monthly performance, delinquency,
modification, liquidation, prepayment, default, recovery, or loss information.
They also exclude the target and documentary fields that reveal the subsequent
securitization or risk-transfer structure:

- Loss Sharing Type;
- Modified Loss Sharing Percentage;
- Transaction ID and Issue Date;
- MCIRT and MCAS Deal IDs;
- Green Bond and Social Bond flags.

The strict collateral tier uses acquisition UPB, original UPB, acquisition
LTV, underwritten DSCR, property and unit counts, occupancy, property age,
property type, state, MSA, and DSCR type.  The note-terms tier additionally
uses note rate, amortization, term, interest type, product, lien, I/O, and
prepayment language.  The latter is a reconstruction signature, not a valid
causal treatment antecedent: note terms may be negotiated jointly with the
loss-sharing structure.

## Holdouts

The main whole-population split is chronological:

- train: acquisition year through 2018;
- validation: 2019--2021;
- sealed test: 2022--2026.

The more relevant deal test uses the 15,726 loans linked to 15 MCIRT and five
MCAS deals.  After five seed deals, each remaining deal is predicted only from
deals with an earlier median issue date.  It is therefore both out of time and
out of deal.  Deal IDs are used only to make this split.

## Ordinary prediction results

On all 12,789 loans acquired in 2022--2026, discrimination is modest and
probability forecasts are unstable across the policy shift:

| Model | ROC AUC | Log loss |
|---|---:|---:|
| train prevalence | 0.500 | 0.6999 |
| vintage only | 0.498 | 0.6915 |
| collateral only | 0.574 | 0.6979 |
| vintage + collateral | 0.573 | 0.6942 |
| note terms | 0.590 | 0.7019 |

The note-terms model ranks loans somewhat better but is less well calibrated
than a constant historical prevalence.  This does not support a claim that a
stable population-wide assignment rule has been recovered.

On the forward-held CRT deals, aggregate AUC is higher (0.808 for note terms),
but this includes a large between-deal policy shift: through 2021 the linked
deals contain both labels, whereas the 2022--2025 linked deals are almost
entirely Pari Passu.  Aggregate AUC therefore cannot answer the within-deal
assignment question.

## Whole reference-pool reconstruction

A separate pseudo-blind experiment trains on acquisition vintages 2013--2022
and holds out every loan acquired in 2023 and 2024.  The hidden multiclass label
is `NONE`, `MCIRT`, or `MCAS`.  No valid model sees a loan number, transaction
ID, issue date, deal ID, loss-sharing field, exact geography, bond flag, or
performance outcome.  A deterministic transportation program assigns exactly
the published number of loans to each later pool.  Its constraint matrix is
totally unimodular, so the linear-program solution is integral.

On the combined 5,409-loan holdout, a calendar-only model has MCAS average
precision 0.079 and MCIRT average precision 0.416.  A collateral-only model,
with no acquisition date, raises these to 0.502 and 0.493; its MCAS and MCIRT
AUCs are 0.961 and 0.674.  Adding calendar improves the scores further, but the
collateral-only result is the cleaner evidence of a selection signature.

| Held deal | Public pool size | Correct loans | Precision = recall | Jaccard | Lift over uniform eligible selection |
|---|---:|---:|---:|---:|---:|
| MCAS 2024-01 | 147 | 69 | 0.469 | 0.307 | 8.98 |
| MCIRT 2024-01 | 934 | 459 | 0.491 | 0.326 | 1.43 |
| MCIRT 2024-CF1 | 59 | 39 | 0.661 | 0.494 | 0.96 |
| MCAS 2025-01 | 222 | 111 | 0.500 | 0.333 | 5.85 |
| MCIRT 2025-01 | 887 | 419 | 0.472 | 0.309 | 1.34 |

The MCAS result is strong and robust.  A transparent one-hot multinomial
logistic model, with no nonlinear interactions, still recovers 68 of 147 and
127 of 222 MCAS loans.  Ordinary MCIRT membership is only partially recovered,
and its stronger tree-model score depends on nonlinear interactions.  The CF1
row is a negative control: 39 of 59 looks large until the candidate set is
restricted to the 86 Credit-Facility loans.  Uniform eligible selection then
expects a 0.686 recovery rate, greater than the observed 0.661.  The tape
recovers the product eligibility wall, not the exact CF1 subset.

This membership experiment is retrospective and uses public reference-pool
sizes as capacities.  It reconstructs executed pool membership, not Fannie
Mae's full latent selection policy; lender and counterparty constraints are
absent from the public tape.

## Exact fixed-count evaluation

For held deal \(d\), condition on its realized Standard-DUS count \(K_d\).
Let \(\eta_{di}\) be the log-odds predicted for loan \(i\), using only earlier
deals.  The conditional likelihood is

\[
 \Pr(Y_d=y_d\mid K_d,\eta_d)
 =\frac{\exp(\sum_i y_{di}\eta_{di})}
 {e_{K_d}(e^{\eta_{d1}},\ldots,e^{\eta_{dn_d}})},
\]

where \(e_K\) is the elementary symmetric polynomial.  Its normalizer is
evaluated by a log-domain dynamic program.  Any common deal-level odds factor
cancels exactly.  Pure-label deals are degenerate fibers and contribute zero;
nine forward-held deals with 7,323 loans remain informative.

| Out-of-time model | Fixed-count log-likelihood gain (nats) | Stratified within-deal AUC |
|---|---:|---:|
| prior deal prevalence | 0.0 | 0.500 |
| vintage only | 4.1 | 0.513 |
| forbidden documentary metadata | 2.5 | 0.515 |
| collateral only | 128.6 | 0.623 |
| vintage + collateral | 130.9 | 0.623 |
| note terms excluding prepayment language | 253.8 | 0.670 |
| prepayment language only | 24.9 | 0.544 |
| all note terms | 272.1 | 0.677 |

This is the central result.  The very fields that appear powerful because they
identify the deal lose almost all value after the deal count is fixed.  In
contrast, loan-specific collateral and note terms retain substantial
out-of-time within-deal information.  Prepayment language explains only a
minor part of the note-term signal; removing it leaves AUC 0.670 and 253.8
nats of conditional gain.

Transaction clustering does not explain the result.  In the nine informative
deals, 606 of 7,323 loans belong to a repeated Transaction ID.  Collapsing
same-label transaction bundles to one unit leaves 6,932 units.  The
prepayment-excluded note model then has within-deal AUC 0.669 and gains 238.9
nats; collateral alone has AUC 0.623 and gains 121.4 nats.

The gain is not uniform.  It is positive and large on the five mixed MCIRT
deals from 2019 through 2021, while both mixed MCAS deals have slightly
negative conditional gain.  The experiment therefore reconstructs a recurring
MCIRT allocation signature, not a universal rule across every program.

The reported conditional rank Z-scores are useful diagnostics under uniform
fixed-count allocation, but they are not causal p-values.  The exact
conditional log likelihood is the preferred reconstruction score.

## What may be claimed

The public-tape evidence supports this statement:

> In forward-held CRT deals, acquisition-time loan attributes predict which
> loans receive Standard-DUS versus Pari-Passu loss sharing even after the
> exact number of each assignment in every deal is held fixed.  Common
> deal-level policy and prevalence explain the count, but not the observed
> within-deal allocation.

It does not establish that liability structure caused later servicing paths,
nor that the complete executed contract can be recovered.  The assignment
model was not preregistered before these data were inspected and requires a
fresh future-deal replication.

## Contract-graph extension

The next documentary experiment should replace the binary target with a
canonical contract signature extracted from SEC/Fannie documents: trigger,
comparator, threshold, cure clock, action, cash destination, and priority.
The graph for a held deal must remain sealed until predictions from earlier
deals are frozen.  The same fixed-count likelihood can then test loan-level
assignment into graph-defined contract classes.  Only after that adjudication
should servicing paths, including guarded `until` outcomes, be revealed.

## Reproducibility files

- `extract_loan_level.py`: streams the raw monthly tape without reading any
  performance outcome and creates the loan-level acquisition extract.
- `run_assignment_audit.py`: creates chronological, grouped, and forward-deal
  predictions.
- `evaluate_fixed_count.py`: evaluates Fisher fixed-count likelihoods by exact
  elementary-symmetric-polynomial recurrence.
- `assignment_model_metrics.csv`: ordinary test metrics.
- `fixed_count_evaluation.csv`: headline conditioned metrics.
- `fixed_count_deal_detail.csv`: every held-deal contribution.
- `fixed_count_transaction_robustness.csv`: robustness after collapsing
  repeated Transaction-ID bundles.
- `chronological_and_deal_predictions.parquet`: loan-level frozen predictions.
- `linked_deal_target_audit.csv`: deal sizes, dates, and target shares.
