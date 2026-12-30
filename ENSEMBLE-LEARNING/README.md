# Ensemble Learning

Simple, hands-on notebooks showing how **combining multiple models** beats a single model — built in **pure Python** (with `scikit-learn` / `XGBoost` side-by-side snippets).

## Quick Comparison

| Method | How Models Combine | Reduces... | Famous Example |
| :--- | :--- | :--- | :--- |
| **Voting** | Multiple different models vote (hard/soft) | Variance & model bias | `VotingClassifier` |
| **Bagging** | Parallel models on bootstrap samples, averaged | **Variance** (overfitting) | **Random Forest** |
| **Boosting** | Sequential models fix previous mistakes | **Bias** (underfitting) | **AdaBoost, XGBoost, LightGBM** |
| **Stacking** | Meta-model learns how to blend base predictions | Both (often best!) | `StackingClassifier` |

## Notebooks

| # | Folder | Topic |
| :---: | :--- | :--- |
| **01** | [`01-Voting-Classifier/`](./01-Voting-Classifier/voting_classifier.ipynb) | Hard & Soft Voting across 3 base models |
| **02** | [`02-Bagging-Random-Forest/`](./02-Bagging-Random-Forest/bagging_random_forest.ipynb) | Bootstrap sampling + mini Random Forest + OOB accuracy |
| **03** | [`03-Boosting-AdaBoost/`](./03-Boosting-AdaBoost/adaboost_from_scratch.ipynb) | Sequential boosting with sample weights & alpha voting |
| **04** | [`04-Stacking-Ensemble/`](./04-Stacking-Ensemble/stacking_from_scratch.ipynb) | Level-0 base models + Level-1 meta-learner |
