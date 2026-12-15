# AlgoMetric model

From the repository root with Python 3.12 and the requirements installed, run
`python train.py` to retrain and replace `models/difficulty.joblib`.
Run `python -m unittest test_app` to check the form and raw score.
The original notebook and four pickle files describe the previous model.

The current classifier combines balanced logistic regression on word and
character TF-IDF plus numeric features (70%) with extra trees (15%) and
histogram gradient boosting (15%) on numeric features. The score comes
independently from ridge regression, rounded to one decimal only for display.
Class and score may disagree. The score is an estimate on the training scale,
not a probability or a value forced into a specific range.

## Evaluation

The original stratified split uses seed 42. We excluded blank statements,
duplicate URLs and repeated normalized full texts, prioritizing training rows.
The initial 2,833 training and 598 validation examples were used to compare
feature weights, regularization and classifier blends. The final model and
vocabulary were fit on those 3,431 examples together. Results below use the
remaining 599 Kattis problems. The old app was run with the same input fields
and saved artifacts. Its notebook fit the vocabulary before splitting.

| Inputs | Model | Accuracy | Macro F1 | Mean absolute score error |
| --- | --- | ---: | ---: | ---: |
| All | Previous | 50.75% | 0.442 | 2.45 adjusted, 1.72 raw |
| All | Current | 52.92% | 0.468 | 1.62 |
| Statement only | Previous | 48.91% | 0.418 | 2.66 adjusted, 1.81 raw |
| Statement only | Current | 51.92% | 0.447 | 1.73 |

These are single-split results. They do not establish accuracy on LeetCode.
The model uses text patterns and structural cues and can miss problems that
are easy to describe but hard to solve.
