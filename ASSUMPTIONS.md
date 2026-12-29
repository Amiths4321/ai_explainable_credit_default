
# Explainable Credit Default Prediction

## Research Question

Which borrower characteristics are most influential in predicting loan default, and do the explanations remain consistent across different groups of borrowers?

## Target Label

- 1 = Borrower defaulted.
- 0 = Borrower did not default.

## Prediction Objective

Estimate the likelihood of loan default for educational and analytical purposes.

## Data Source

A documented educational borrower dataset. The source and label-generation method will be recorded before model training.

## Input Features

- Applicant income
- Loan amount
- Credit score
- Debt-to-income ratio
- Employment years

## Fairness Constraints

- Do not use protected characteristics as model inputs.
- Examine differences in prediction errors across suitable borrower groups.
- Do not assume that excluding protected attributes eliminates bias.

## Limitations

- Historical labels may contain bias.
- Correlation does not establish causation.
- Model explanations describe model behavior, not necessarily real-world causes.
- Predictions are not actual lending decisions.
