# Computational methods encoded in the pipeline

## Cohort and feature lineage

The loader reads the two-row header of the supplied `.xls` workbook, creates de-identified sequential study IDs, and asserts 89 records with a 75/14 case-control split. Four center-specific case/control counts and the 9-record LPD-background sensitivity set are also asserted. Direct HLH-2004/HScore variables, deterministic descendants, cytopenia constituents, and time from diagnosis to treatment are excluded from the predictive candidate space. The retained space contains 16 source variables plus AST/ALT.

## Conditional validation

The fixed six-feature panel and 17-candidate elastic-net comparator use ten complete repetitions of stratified five-fold outer validation. Each outer-training set contains a three-fold inner loop. Hyperparameters minimize Brier score subject to a one-standard-error rule favoring stronger regularization. Median imputation and P10–P90 robust scaling are fit only in training data. Training-only out-of-fold probabilities fit an unpenalized logistic recalibrator. The high-sensitivity threshold is the legacy positive-class quantile that preserves at least 90% sensitivity in training data.

## End-to-end validation and stability

The end-to-end branch repeats representative-feature ranking inside every inner and outer training partition and chooses panel size 3–10 jointly with `C`. This estimates the performance of the discovery procedure, rather than treating the six-feature panel as already known. Separately, stability combines selection frequencies from 50 outer-training sets and 500 stratified 80% subsamples in both the full and LPD-excluded cohorts.

## Secondary analyses

The package implements case-control Mann–Whitney/Fisher tests, Benjamini–Hochberg correction, pairwise-complete Spearman correlations, CSS, bedside rules with Wilson intervals, pathology-subtype profiles, paired two-week Wilcoxon/McNemar analyses, fixed domain decomposition, Beijing-only validation, leave-one-center-out prediction, prevalence-dependent predictive values, restricted spline sensitivity for TB and LDH, assay-boundary sensitivity, and precision-based validation sample-size planning.

## Study-level metadata

Every patient-level result is generated from the workbook. The two aggregate ECOG counts required for the corresponding row of Table 1 are stored as study-level metadata because the reduced workbook does not contain a patient-level ECOG field.
