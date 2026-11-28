# Predicting LLM refusal from numerical features

Can numerical features predict whether a language model refuses a prompt?
I explored this classification task through model comparisons, feature selection
and a Gaussian Soft Parzen implementation. My final model is a scaled k-NN
classifier using four anonymized features.

The target is refusal behavior (`refus = 1`), **not whether a prompt is unsafe or
unacceptable**. The teaching team supplied 1800 training examples, 1198 test
examples and nine numerical features. Original prompts were not available.

## Results at a glance

| Final configuration | Value |
|---|---|
| Model | StandardScaler + k-NN |
| Features | `v1`, `v2`, `v3`, `v4` |
| Parameters | `k=35`, distance weights, Euclidean distance |
| Classification threshold | 0.5 |
| Mean five-fold cross-validation macro F1, seed 66 | 0.890887 |
| Mean five-fold cross-validation macro F1, seed 99 | 0.890916 |
| Historical Kaggle Public macro F1 | **0.897** |

The Public score comes from my original competition submission. Cross-validation
(CV) uses held-out folds from the training set; the Public score uses Kaggle's
hidden evaluation labels. Other k-NN configurations tied the selected model on
local validation.

## What changed the results

### From initial models to the final configuration

![Representative model comparisons](figures/model_comparison.png)

*Mean macro F1 over five stratified folds, seed 66. Feature sets and model
settings differ across rows; this summarizes experiment stages rather than
isolating the effect of the algorithm alone.*

The initial k-NN outperformed the two logistic models. After feature and parameter
experiments, k-NN and Soft Parzen reached similar scores. Soft Parzen did not
consistently improve on k-NN across both partitions, so I kept k-NN.

### Comparing feature groups with the same classifier

![Feature group comparisons](figures/feature_comparison.png)

*All groups use StandardScaler + k-NN with `k=9`, distance weights and Euclidean
distance on the same five folds, seed 66. Text features are numerical counts and
a ratio, not raw text or embeddings.*

Using four anonymized features raised mean CV macro F1 from 0.794890 with all nine
features to 0.886404. Feature selection provided the main gain. This comparison
does not show that textual features are useless for other classifiers, and the
unknown meanings of the anonymized features limit interpretation.

The figures summarize results from notebooks 02 and 03.

## My work and methods

- Checked data quality, class balance, feature scales and submission ordering.
- Compared logistic regression, degree-two polynomial logistic regression and
  k-NN on shared stratified cross-validation folds.
- Compared five feature groups, an initial 14-configuration k-NN search and a
  later 20-configuration search on the four anonymized features.
- Checked feature removal, standardization, shared errors, nearest-neighbor
  disagreements and later polynomial models.
- Implemented Gaussian Soft Parzen with numerically stable probability
  calculations and nine data-independent tests.
- Checked representative candidates with a second seed and compared OOF
  classification thresholds.
- Trained the selected Pipeline on all labeled data and validated the prediction
  file format.

**Tools:** Python, NumPy, pandas, Matplotlib, seaborn, SciPy and scikit-learn.

Soft Parzen is a standard Gaussian-kernel method, not a new algorithm. Its custom
implementation is in [`soft_parzen.py`](soft_parzen.py); scaling stays inside each
cross-validation training fold through a Pipeline.

## Project workflow

I kept the four notebooks from my project so the experiments and decisions can
be followed in order:

| Notebook | My work |
|---|---|
| [01 — Data exploration](notebooks/01_data_exploration.ipynb) | File checks, distributions, correlations and grouped refusal rates |
| [02 — Initial model selection](notebooks/02_initial_model_selection.ipynb) | Three initial models on shared folds, OOF probabilities and thresholds |
| [03 — Model optimization](notebooks/03_model_optimization.ipynb) | Parameter searches, feature groups, second-seed checks, Soft Parzen, feature removal, scaling, error analysis and later polynomial models |
| [04 — Final predictions](notebooks/04_final_submission.ipynb) | Earlier candidates, final k=35 predictions and historical submission scores |

I retained unsuccessful experiments as well as the final choice. This repository
includes experiment code and aggregate results, but not raw data or row-level
outputs. Export filenames keep their original experiment dates.

I also provide `soft_parzen.py`, an extracted version of my notebook classifier
with added input checks, and nine synthetic-data tests. Notebook 03 retains the
original implementation used in the experiments.

## Limitations

The same observations were reused for model selection and diagnostics. Seed 99
checks sensitivity to the partition; it is not an independent final test. Pooled
OOF F1 and mean fold F1 are different calculations, and neither provides an
unbiased post-selection estimate here. An untouched holdout or nested CV would
provide a stronger assessment.

Labels came from an automatic judge, with one response per prompt. Label noise,
response variability and unknown feature meanings limit the conclusions.
Predictive usefulness does not establish causal meaning or prompt harmfulness.
The Soft Parzen implementation uses a dense query-by-training distance matrix,
so it is intended for small datasets.

## Repository structure

```text
notebooks/
    01_data_exploration.ipynb
    02_initial_model_selection.ipynb
    03_model_optimization.ipynb
    04_final_submission.ipynb
soft_parzen.py                Extracted classifier with added input checks
tests/test_soft_parzen.py     Nine synthetic-data tests
figures/                     Result plots shown above
requirements.txt              Verified dependency versions
data/README.md                Dataset schema and access instructions
```

Competition data, row-level predictions, course handouts, reports, environments
and caches are excluded. The executed notebooks contain aggregate results and
can be reviewed without downloading the dataset.

## Installation

The project was verified using Python **3.14.7** on CPU. The dependencies in
`requirements.txt` record the installed versions used for that verification.
Other Python or library versions have not been checked for this repository.

From this folder, create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, replace the activation command with `.venv\Scripts\activate`.

## Run the classifier tests without competition data

```bash
python -m unittest discover -s tests -v
```

The tests check manually computed kernel probabilities, normalization, nearby
predictions and ties, multiclass labels, numerical stability for a small bandwidth,
invalid input, copied training inputs, cloning and Pipeline cross-validation.
They use synthetic examples only; these are not used for reported project scores.

## Reproduce the project

Competition data are not included. Full reproduction requires authorized access
to the three original CSV files described in [data/README.md](data/README.md).

1. Place `train.csv`, `test.csv` and `sample_submission.csv` in `data/`.
2. Register the environment and launch JupyterLab from the repository folder:

```bash
python -m ipykernel install --user --name llm-refusal-project --display-name "LLM refusal project"
python -m jupyterlab
```

3. Select that kernel and run notebooks 01, 02, 03 and 04 in order, restarting
   the kernel for each notebook. For final predictions only, run notebook 04.

Each notebook resolves the project folder from either the repository root or its
`notebooks/` directory and uses CPU execution with `n_jobs=1`. Notebook 03 creates
its own k=9 prediction reference; no previous submission download is needed.

Generated tables, per-row diagnostics, plots and prediction CSVs stay in the
Git-ignored `outputs/` directory. The main prediction file is:

```text
outputs/submissions/submission_knn_k35_distance_p2_anon4_t0.5_2026-10-28.csv
```

It contains 1198 rows with `id` and `refus`, preserving the test order. Dates in
filenames identify original experiments, not the date of rerunning the code.

## Source

Task and dataset: IFT3395 teaching team,
[The LLM Safety Mandate](https://www.kaggle.com/competitions/the-llm-safety-mandate).
This repository presents my individual course-project work.
