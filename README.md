# Blog Post 10: Predicting Football Injuries Before the Season Starts

**Author:** Yixin Yang  
**Course:** Computational Methods for Economists  
**Topic:** Applied Machine Learning

## Project overview

This project investigates whether player characteristics, training history, physical fitness, and lifestyle indicators can help predict the next-season injury label in a university football dataset. My interest in the question comes from my experience playing university football and seeing how injuries interrupt training and affect team participation.

The analysis compares two machine-learning algorithms—regularized logistic regression and a support vector machine (SVM)—with a simple prevalence-only benchmark. The emphasis is on a complete, reproducible workflow: inspect the data, separate training and test observations, preprocess features within cross-validation, tune hyperparameters using training data only, evaluate fixed models on the test sample, and interpret the selected model.

**Main finding:** Both learned models substantially outperform the benchmark on the supplied dataset. Logistic regression is the final choice because it has slightly higher training cross-validation ROC-AUC and is easier to interpret. Its test accuracy is 96.875%, and it identifies 77 of the 80 injury-labelled observations in the test sample.

This is a revised analysis of my earlier undergraduate project. The final results below come from the revised code, rather than the original report or its saved model outputs.

## 1. Data source and prediction target

### Source and local file

The dataset was obtained from **Kaggle** for the original project. The corresponding dataset page is:

[University Football Injury Prediction Dataset — Kaggle](https://www.kaggle.com/datasets/yuanchunhong/university-football-injury-prediction-dataset/data)

The analysis uses the supplied Excel file, originally named `data 3.xlsx` and distributed with the revised code as `data.xlsx`. The copy used in the revised workflow preserves the supplied data values. The script reads this local file with `pandas.read_excel()`; it does not scrape Kaggle or automatically download the dataset.

The project analyzes secondary data. I did not collect the underlying medical or training records. The dataset is presented as containing Chinese university football players, but this reanalysis has not independently verified the collection process, the identities of the participants, or whether every record represents a distinct individual. The Excel file alone cannot establish those facts. The original publisher's documentation should be consulted for measurement definitions and provenance.

### Structure and outcome

| Item | Value in the supplied file |
|---|---|
| Observations | 800 |
| Columns | 19 |
| Predictor variables | 18 |
| Target | `Injury_Next_Season` |
| Target coding used in this analysis | 0 = no injury label; 1 = injury label |
| Class counts | 400 observations in each class |
| Observed age range | 18–24 |

The intended task is to predict the next-season injury label using information available before that outcome. The current data file does not contain observation dates, so the temporal ordering of individual measurements cannot be independently checked here. The analysis does not infer a clinical injury definition or diagnosis from the column name alone.

### Predictors

The following table lists all 18 input columns. Descriptions follow their column names; ambiguous score definitions and units require the source documentation.

| Group | Columns |
|---|---|
| Physical characteristics | `Age`, `Height_cm`, `Weight_kg`, `BMI` |
| Playing position | `Position` |
| Training and participation history | `Training_Hours_Per_Week`, `Matches_Played_Past_Season`, `Previous_Injury_Count` |
| Physical fitness measures | `Knee_Strength_Score`, `Hamstring_Flexibility`, `Reaction_Time_ms`, `Balance_Test_Score`, `Sprint_Speed_10m_s`, `Agility_Score` |
| Lifestyle indicators | `Sleep_Hours_Per_Night`, `Stress_Level_Score`, `Nutrition_Quality_Score` |
| Warm-up adherence | `Warmup_Routine_Adherence` |

For example, `Sprint_Speed_10m_s` is retained under its original name; the analysis does not assume that its values can be interpreted as a verified physical speed or sprint time without consulting the source.

## 2. Data inspection and preprocessing

### Checks performed

Before modelling, the script checks the dataset dimensions, target coding, missing cells, complete duplicate rows, selected variable ranges, and categorical values. It also checks whether the recorded BMI agrees with the value calculated from height and weight.

| Check | Result |
|---|---|
| Missing cells | 0 |
| Fully duplicated rows | 0 |
| Height range | 154–200 cm |
| Weight range | 45–105 kg |
| Positive height and weight | All observations pass |
| Position categories | Defender, Forward, Goalkeeper, Midfielder |
| Warm-up adherence values | 0 and 1 |
| Target values | 0 and 1, with no missing labels |
| BMI consistency | Maximum absolute difference from weight / height-in-metres squared is approximately `3.55e-15` |

These checks found no missing or duplicate records requiring correction. **No observations were dropped, no missing values were actually imputed, and no artificial noise or missingness was introduced.** No winsorization, outlier trimming, oversampling, undersampling, or SMOTE was used. Checking clean data and documenting that no correction is needed is part of the preparation workflow.

The BMI check verifies arithmetic consistency only. It does not validate the underlying measurements or justify removing unusual but potentially valid observations. BMI is retained as a supplied predictor, alongside height and weight; their related information is considered when interpreting importance.

### Transformations used for modelling

The target is separated from the feature matrix before fitting any estimator. The 17 numeric input columns are processed through a numerical pipeline, and `Position` is processed through a categorical pipeline:

1. **Numerical columns:** A median imputer is included for reproducibility if missing values are encountered, followed by `StandardScaler`. In this dataset, the imputer has no missing cells to fill. All numerical columns, including binary warm-up adherence, follow this branch.
2. **Position:** A most-frequent-value imputer is followed by `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`. All four position categories are retained. This avoids treating positions as ordered numbers or assigning artificial distances between them.
3. **Combined estimator:** A `ColumnTransformer` joins the transformed features, and a scikit-learn `Pipeline` connects preprocessing to the classifier.

With the categories in this file, 17 numeric predictors and four position indicators produce 21 model-input columns. Scaling does not change the original Excel data; it transforms inputs inside the estimator.

**Preprocessing is fitted separately within each training fold.** The validation fold does not determine scaling means, scaling standard deviations, imputation values, or fitted category mappings. After tuning, the selected pipeline is refitted on the full training sample before predicting the test sample.

## 3. Training, validation, and test design

### Reproducible holdout split

The revised analysis retains the original project's stratified split:

```python
train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
```

| Sample | Observations | Label 0 | Label 1 |
|---|---:|---:|---:|
| Training | 640 | 320 | 320 |
| Test | 160 | 80 | 80 |

Stratification preserves class proportions. All three models use the same row assignments. The workflow saves those assignments in `results/split_assignment.csv`.

### Training-only cross-validation

Hyperparameter search uses the same five shuffled stratified folds for both machine-learning algorithms:

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

`GridSearchCV` is fitted to `X_train` and `y_train` only. Mean validation ROC-AUC is the primary tuning criterion through `refit="roc_auc"`. Accuracy, precision, recall, and F1 are also recorded, but they do not determine the winning parameter configuration. The benchmark is evaluated with the same cross-validation design.

ROC-AUC measures how well a model ranks positive observations above negative observations across thresholds. It is useful for comparing risk rankings without selecting an intervention threshold. Recall remains practically relevant because false negatives represent injury-labelled players the classifier misses, but this workflow does **not** optimize a high-recall operational policy.

## 4. Models and hyperparameter search

### Model A: Simple prevalence benchmark

`DummyClassifier(strategy="prior")` ignores player characteristics and assigns every observation the injury prevalence estimated from the training labels. Here, both class probabilities are 0.5.

The model's default hard prediction breaks that tie in favour of class 0. Consequently, it predicts every test observation as non-injured, giving 50% accuracy and zero injury-class recall. Precision is reported as zero using the explicit zero-division convention. ROC-AUC and average precision are both 0.5 because everyone receives the same score.

This benchmark answers whether the learned models improve on using the overall class proportion alone.

### Model B: Regularized logistic regression

The pipeline fits L2-regularized logistic regression using `solver="lbfgs"`, `max_iter=5000`, and `random_state=42`.

The search considers:

```python
C = [0.001, 0.01, 0.1, 1, 10, 100]
```

`C` is the inverse regularization-strength parameter; smaller values impose stronger regularization. The selected value is **`C=0.01`**.

Logistic regression provides a comparatively simple decision function and signed coefficients that can be examined after scaling.

### Model C: Support vector machine

The pipeline fits `SVC(probability=False, random_state=42)` and compares two kernel families:

| Kernel | `C` candidates | `gamma` candidates |
|---|---|---|
| Linear | 0.01, 0.1, 1, 10, 100 | Not tuned; irrelevant for the linear kernel |
| RBF | 0.01, 0.1, 1, 10, 100 | `"scale"`, 0.01, 0.1, 1 |

This produces 25 SVM parameter configurations: five linear and twenty RBF candidates. The best configuration is **RBF, `C=0.1`, `gamma=0.01`**.

SVM ROC-AUC and precision–recall curves use `decision_function()` scores. Those margins are ranking scores, **not calibrated injury probabilities**. No probability-calibration procedure is fitted.

### Selection rule

The revised code specifies the following rule before its test-evaluation stage:

> Prefer logistic regression if its best mean training cross-validation ROC-AUC is within 0.01 of the best algorithm; otherwise choose the algorithm with the higher cross-validation ROC-AUC.

The tolerance represents a preference for interpretability when ranking performance is close. It is not a statistical test or evidence that two models are equivalent.

| Model | Mean CV ROC-AUC | SD across CV folds | Mean CV accuracy |
|---|---:|---:|---:|
| Benchmark | 0.500000 | 0.000000 | 50.0000% |
| Logistic regression | 0.991064 | 0.005625 | 94.5313% |
| SVM | 0.990674 | 0.006538 | 94.5313% |

Logistic regression is selected. It has slightly higher mean CV ROC-AUC and satisfies the simplicity preference. The small difference is not interpreted as statistically significant. The reported fold SDs describe variation among the selected candidate's fold scores; they are not confidence intervals. Best-candidate CV scores can also be optimistic because they were used for tuning.

## 5. Final test evaluation

The tuned models are evaluated on the same 160 test observations without further hyperparameter adjustment. Hard predictions use each estimator's default decision boundary. There is no test-set threshold search.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Benchmark | 50.00% | 0.00% | 0.00% | 0.0000 | 0.500000 | 0.500000 |
| Logistic regression | 96.88% | 97.47% | 96.25% | 0.9686 | 0.998281 | 0.998347 |
| SVM | 97.50% | 98.72% | 96.25% | 0.9747 | 0.998281 | 0.998347 |

All precision, recall, and F1 values concern the positive injury class. Average precision summarizes the precision–recall curve; it is distinct from precision at the default decision boundary.

The confusion matrices provide a more concrete comparison:

| Model | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| Benchmark | 80 | 0 | 80 | 0 |
| Logistic regression | 78 | 2 | 3 | 77 |
| SVM | 79 | 1 | 3 | 77 |

Both learned models identify 77 of the 80 positive observations. SVM correctly classifies one additional negative observation, so its accuracy advantage corresponds to one player. This test difference does not change the training-based final choice. No statistical claim is made from that one-observation difference.

## 6. Model interpretation

### Permutation importance

After model selection, the workflow applies `permutation_importance()` to the selected logistic-regression pipeline using the test sample, ROC-AUC scoring, 30 repeats, and random seed 42.

For each original input feature, its values are shuffled across test observations while the fitted model remains fixed. The change in ROC-AUC measures how much the model's ranking relies on the information disrupted by that shuffle. Shuffling `Position` occurs before the fitted preprocessing pipeline, so its indicators are evaluated together as one original variable.

The largest mean AUC decreases are:

| Feature | Mean decrease in test ROC-AUC |
|---|---:|
| `Stress_Level_Score` | 0.018719 |
| `Reaction_Time_ms` | 0.014927 |
| `Sleep_Hours_Per_Night` | 0.014099 |
| `Sprint_Speed_10m_s` | 0.010688 |
| `Knee_Strength_Score` | 0.009760 |

The figure's error bars show standard deviations across permutations, not sampling confidence intervals. Correlated predictors may substitute for one another, so individual importance need not measure all of a variable's information. This test-sample interpretation is descriptive: its results are not used to remove features, retune models, or revise the selection rule.

### Signed logistic-regression coefficients

A second interpretation figure presents the ten numerical predictors with the largest absolute fitted coefficients, preserving their signs. Numeric inputs share training-standard-deviation units. Positive coefficients correspond to higher fitted log-odds of the injury label, conditional on the remaining predictors; negative coefficients correspond to lower fitted log-odds.

For example, stress and reaction time have positive coefficients, while sleep duration and balance score have negative coefficients. These are associations learned by the model, not proof that changing a predictor will change injury outcomes. Coefficients are not contribution percentages. One-hot position coefficients are retained in the CSV but excluded from the numerical-coefficient ranking figure because their units differ.

## 7. Relationship to the original undergraduate project

The original project explored KNN, a decision tree, SVM, an MLP, and logistic regression. The final Blog 10 workflow focuses on a benchmark plus two algorithms to make the validation and interpretation procedures easier to follow.

Important revisions include:

- Adding an explicit prevalence-only benchmark.
- Replacing integer position labels with one-hot encoding.
- Using a shared preprocessing structure and shared shuffled CV folds.
- Using CV ROC-AUC, rather than accuracy, as the tuning criterion.
- Recording an explicit training-based model-selection rule.
- Reporting a consistent set of final metrics and saved test predictions.
- Using valid permutation importance and signed logistic coefficients. The original KNN plot based on standardized feature standard deviations is not used as model importance.

The final parameter choices and metrics may differ from the original saved outputs because this is a revised workflow. The Blog 10 tables and figures should be read together with `blog10_analysis.py`, not substituted with numbers from the earlier report.

## 8. Reproducing the analysis

### Requirements

The recorded run used Python **3.12.16** and the following packages:

```text
numpy==2.3.5
pandas==2.2.3
scikit-learn==1.8.0
matplotlib==3.10.8
openpyxl==3.1.5
```

### Run the Python script

Keep `blog10_analysis.py`, `data.xlsx`, and `requirements.txt` in the same directory. From that directory, run:

```bash
python -m pip install -r requirements.txt
python blog10_analysis.py
```

The script creates a `results/` directory and regenerates the model searches, metrics, predictions, audit files, and figures. It uses fixed random seeds and contains an assertion for the expected 800-by-19 dataset shape. It is intended to reproduce this particular dataset version; substituting a different version requires reviewing that assertion and the associated assumptions.

An executed notebook, `blog10_executed.ipynb`, is included in the earlier complete analysis package. It presents the same revised workflow in cells with saved outputs and figures. To rerun it, keep `data.xlsx` in the notebook's working directory. Notebook front-end software is separate from the script's package requirements.

### File guide

The analysis and publishing packages have different purposes:

| File or group | Purpose |
|---|---|
| `blog10.qmd` | Approximately 750-word blog article with four figures, a result table, and download links |
| `blog10_analysis.py` | Reproducible Python analysis |
| `data.xlsx` | Supplied dataset used in the final analysis |
| `requirements.txt` | Pinned analysis dependencies |
| `blog10_executed.ipynb` | Executed notebook in the complete analysis package |
| `results/cross_validation_results.csv` | CV summaries for the benchmark and selected candidates |
| `results/logistic_regression_grid_search.csv` | Results for every logistic-regression candidate |
| `results/svm_grid_search.csv` | Results for every SVM candidate |
| `results/test_results.csv` | Final test metrics and confusion-matrix counts |
| `results/test_predictions.csv` | Observation-level test labels, predictions, and scores |
| `results/split_assignment.csv` | Original row-index assignments to training and test samples |
| `results/data_audit.json` | Data checks and input-file SHA-256 hash |
| `results/model_selection.json` | Selected model, primary metric, and selection-rule information |
| `results/permutation_importance.csv` | Mean and SD of feature permutation effects |
| `results/logistic_coefficients.csv` | Signed fitted logistic-regression coefficients |
| `results/environment.json` | Recorded runtime versions |
| `results/execution_log.txt` | Captured output from the executed workflow |
| `results/results_notes.md` | Detailed analytical notes and limitations |

The publishing package also includes a root-level copy of `test_results.csv` and these four images:

| Image | Content |
|---|---|
| `figure1_test_curves.png` | Test ROC and precision–recall curves |
| `figure2_confusion_matrices.png` | Confusion matrices for all three models |
| `figure3_permutation_importance.png` | Selected model's test permutation importance |
| `figure4_logistic_coefficients.png` | Signed standardized numerical coefficients |

### Render the blog

Place the publishing package's files in the same article directory of the Quarto website. The QMD uses relative paths to the images and downloadable Python file, dataset, dependency list, and result CSV. Preserve those filenames and relative locations.

The QMD displays saved images and a Markdown table; rendering the website does not execute or retrain the models. Its `resources` entry includes the downloadable attachments. If the analysis is rerun and the blog should reflect the new outputs, copy the regenerated PNGs and test-results CSV from `results/` into the article directory and update any changed numbers in the text and table before rendering.

## 9. Evaluation limitations

1. **The holdout was previously inspected.** This reanalysis reuses the original project's test split. The new code tunes on training data only and selects a model before its own test-evaluation stage, but the sample is not a fresh, previously unseen independent validation dataset. Reassigning the same inspected records with another random seed would not resolve that limitation.
2. **The file does not verify provenance or timing.** Data consistency checks cannot establish how measurements were collected or whether each predictor truly preceded its associated outcome. No player, team, or season identifiers are available for auditing grouped dependence or temporal validation.
3. **The sample is small and exactly balanced.** A real deployment population may have a different injury prevalence. Precision and probability interpretation can change under that shift, so the observed metrics should not be assumed to transfer unchanged.
4. **Strong scores are dataset-specific.** ROC-AUC near 1 in this sample is not sufficient evidence of performance on other teams, universities, or future seasons. New external observations are needed to assess that generalization.
5. **Ranking is not an intervention policy.** The workflow does not calibrate SVM probabilities, optimize treatment costs, or choose a high-recall threshold using an independent validation process.
6. **Prediction is not causation.** Neither a coefficient nor permutation importance proves that changing stress, sleep, or a fitness score will prevent injuries. The analysis should not be interpreted as an individual clinical recommendation.

## 10. Mapping to the assignment requirements

| Assignment requirement | Where this project addresses it |
|---|---|
| Practically useful prediction problem | Predict the supplied next-season football injury label |
| At least two machine-learning algorithms | Regularized logistic regression and SVM |
| Simple benchmark | Prior-only `DummyClassifier` |
| Appropriate training/test procedure | Shared stratified holdout plus five-fold training CV, with the reused-holdout limitation disclosed |
| Hyperparameter tuning without using test data | `GridSearchCV.fit(X_train, y_train)` with preprocessing inside each fold |
| Out-of-sample evaluation | Test accuracy, precision, recall, F1, ROC-AUC, average precision, and confusion matrices |
| Model interpretation | Test permutation importance and signed standardized logistic coefficients |
| Explain final model choice | Training-CV selection rule plus preference for interpretability |
| Reproducibility | Python script, dataset copy, dependency versions, saved splits, predictions, tables, and figures |

The project demonstrates an end-to-end machine-learning workflow while distinguishing what the supplied dataset supports from what would require additional validation.
