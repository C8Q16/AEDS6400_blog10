# %% Setup
"""Blog 10: reproducible football injury classification workflow.
Run: python blog10_analysis.py
Place data.xlsx beside this script. Notebook users: run from the extracted folder.
This reanalysis reuses a previously inspected test split; it is not new validation.
"""
from pathlib import Path
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, RocCurveDisplay,
    PrecisionRecallDisplay, ConfusionMatrixDisplay, confusion_matrix, make_scorer)
from sklearn.model_selection import (train_test_split, StratifiedKFold,
    GridSearchCV, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEED = 42
plt.rcParams.update({'font.size': 11, 'figure.dpi': 130,
    'axes.spines.top': False, 'axes.spines.right': False})
COLORS = {'Baseline': '#9099a2', 'Logistic regression': '#167d9a', 'SVM': '#dc7936'}
versions = {'python': platform.python_version(), 'numpy': np.__version__,
    'pandas': pd.__version__, 'scikit-learn': sklearn.__version__,
    'matplotlib': matplotlib.__version__}
print('Versions:', versions)

# %% Data audit and locked evaluation design
df = pd.read_excel(ROOT / 'data.xlsx')
TARGET = 'Injury_Next_Season'
assert df[TARGET].notna().all() and set(df[TARGET].unique()) == {0, 1}
assert df.shape == (800, 19), 'Check whether a different dataset version is being used.'
audit = {
    'rows': len(df), 'predictors': len(df.columns)-1,
    'missing_cells': int(df.isna().sum().sum()),
    'duplicate_rows': int(df.duplicated().sum()),
    'target_counts': {str(k): int(v) for k,v in df[TARGET].value_counts().items()},
    'age_range': [int(df.Age.min()), int(df.Age.max())],
    'height_range_cm': [float(df.Height_cm.min()),float(df.Height_cm.max())],
    'weight_range_kg': [float(df.Weight_kg.min()),float(df.Weight_kg.max())],
    'bmi_max_absolute_error': float(np.max(np.abs(df.BMI-df.Weight_kg/(df.Height_cm/100)**2))),
    'sha256': hashlib.sha256((ROOT/'data.xlsx').read_bytes()).hexdigest(),
    'note': 'Checks do not verify real-world provenance, units, or prospective measurement timing.'
}
assert (df[['Height_cm','Weight_kg']] > 0).all().all()
assert set(df.Warmup_Routine_Adherence.unique()) <= {0,1}
assert set(df.Position.unique()) == {'Defender','Forward','Goalkeeper','Midfielder'}
print(json.dumps(audit, indent=2))
(OUT/'data_audit.json').write_text(json.dumps(audit,indent=2))
X, y = df.drop(columns=TARGET), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,stratify=y,random_state=SEED)
pd.DataFrame({'row_index': df.index,
    'split': np.where(df.index.isin(X_train.index),'train','test')}).to_csv(OUT/'split_assignment.csv',index=False)
print(f'Train: {len(y_train)}; test: {len(y_test)}. No rows removed or imputed in this dataset.')
# These choices are fixed before this reanalysis looks at test performance:
# - CV ROC-AUC is the primary selection metric; recall/precision at fixed threshold are secondary.
# - Five shared shuffled stratified folds, all preprocessing fitted inside each fold.
# - Prefer logistic regression if its best CV AUC is within 0.01 of the best algorithm.
#   This is a simplicity preference, NOT a statistical significance test.
# - No test-set threshold search; predict() uses the estimators' default decision boundary.
# - Old test data have already been viewed in the original project.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {'roc_auc':'roc_auc','accuracy':'accuracy',
    'precision':make_scorer(precision_score,zero_division=0),'recall':'recall','f1':'f1'}
numeric = X.select_dtypes(include='number').columns.tolist()
categorical = ['Position']
preprocess = ColumnTransformer([
    ('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),
        ('scaler',StandardScaler())]),numeric),
    ('position',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
        ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),categorical)
])

# %% Fit benchmark and tune two algorithms using training data only
baseline = DummyClassifier(strategy='prior')
base_cv = cross_validate(baseline,X_train,y_train,cv=cv,scoring=scoring)
models = {'Baseline': baseline.fit(X_train,y_train)}
searches = {}
grids = {
    'Logistic regression': {'model__C':[0.001,0.01,0.1,1,10,100]},
    'SVM': [
        {'model__kernel':['linear'],'model__C':[0.01,0.1,1,10,100]},
        {'model__kernel':['rbf'],'model__C':[0.01,0.1,1,10,100],
            'model__gamma':['scale',0.01,0.1,1]}
    ]
}
estimators = {
    'Logistic regression': LogisticRegression(solver='lbfgs',max_iter=5000,random_state=SEED),
    'SVM': SVC(probability=False,random_state=SEED)
}
cv_rows = []
cv_rows.append({'model':'Baseline',**{
    f'cv_{m}_mean':float(base_cv['test_'+m].mean()) for m in scoring},
    'cv_roc_auc_sd':float(base_cv['test_roc_auc'].std(ddof=1)),
    'best_parameters':'strategy=prior'})
for name, estimator in estimators.items():
    start = time.perf_counter()
    search = GridSearchCV(Pipeline([('preprocess',clone(preprocess)),('model',estimator)]),
        grids[name], scoring=scoring, refit='roc_auc',cv=cv,n_jobs=2,
        return_train_score=False,error_score='raise')
    search.fit(X_train,y_train)
    searches[name] = search
    models[name] = search.best_estimator_
    r, i = search.cv_results_, search.best_index_
    cv_rows.append({'model':name,**{f'cv_{m}_mean':float(r['mean_test_'+m][i]) for m in scoring},
        'cv_roc_auc_sd':float(r['std_test_roc_auc'][i]*np.sqrt(5/4)),
        'best_parameters':json.dumps(search.best_params_),
        'search_seconds':time.perf_counter()-start})
    pd.DataFrame(r).to_csv(OUT/(name.lower().replace(' ','_')+'_grid_search.csv'),index=False)
    print(name,search.best_params_,'CV AUC:',round(search.best_score_,6),flush=True)
cv_results = pd.DataFrame(cv_rows)
cv_results.to_csv(OUT/'cross_validation_results.csv',index=False)
best_cv = max(s.best_score_ for s in searches.values())
selected_name = ('Logistic regression' if searches['Logistic regression'].best_score_ >= best_cv-0.01
    else max(searches,key=lambda k: searches[k].best_score_))
selection = {'selected_model':selected_name,'primary_metric':'mean training CV ROC-AUC',
    'simplicity_tolerance':0.01,'decision_threshold':'default predict() boundary; no threshold search',
    'test_split_previously_inspected':True}
(OUT/'model_selection.json').write_text(json.dumps(selection,indent=2))
print('Selected BEFORE final evaluation:',selected_name)

# %% Fixed test evaluation and performance figures
def score_values(model, data):
    if hasattr(model,'decision_function'):
        return model.decision_function(data)
    return model.predict_proba(data)[:,1]

rows, prediction_frames = [], []
for name, model in models.items():
    pred, score = model.predict(X_test), score_values(model,X_test)
    tn,fp,fn,tp = confusion_matrix(y_test,pred,labels=[0,1]).ravel()
    rows.append({'model':name,'accuracy':accuracy_score(y_test,pred),
        'precision':precision_score(y_test,pred,zero_division=0),
        'recall':recall_score(y_test,pred),'f1':f1_score(y_test,pred),
        'roc_auc':roc_auc_score(y_test,score),
        'average_precision':average_precision_score(y_test,score),
        'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)})
    prediction_frames.append(pd.DataFrame({'row_index':X_test.index,'model':name,
        'actual':y_test.to_numpy(),'predicted':pred,'score':score}))
test_results = pd.DataFrame(rows)
test_results.to_csv(OUT/'test_results.csv',index=False)
pd.concat(prediction_frames).to_csv(OUT/'test_predictions.csv',index=False)
print(test_results.to_string(index=False))
print('The constant baseline predicts 0 on this tied training distribution, so precision/recall/F1 are 0.')
fig,axes=plt.subplots(1,2,figsize=(12,4.8))
for name,model in models.items():
    score=score_values(model,X_test)
    style = {'color':COLORS[name],'linestyle':'--' if name=='SVM' else '-',
        'linewidth':1.7}
    RocCurveDisplay.from_predictions(y_test,score,name=name,ax=axes[0],curve_kwargs=style)
    PrecisionRecallDisplay.from_predictions(y_test,score,name=name,ax=axes[1],**style)
axes[0].legend(labels=[f'{name} (AUC = {roc_auc_score(y_test,score_values(model,X_test)):.4f})'
    for name,model in models.items()],loc='lower right')
axes[1].legend(labels=[f'{name} (AP = {average_precision_score(y_test,score_values(model,X_test)):.4f})'
    for name,model in models.items()],loc='lower left')
axes[0].plot([0,1],[0,1],'--',color='#aaaaaa',linewidth=1)
axes[1].axhline(y_test.mean(),linestyle='--',color='#aaaaaa',linewidth=1)
axes[0].set_title('Test ROC curves')
axes[1].set_title('Test precision–recall curves (AP in legend)')
fig.tight_layout();fig.savefig(OUT/'figure1_test_curves.png',bbox_inches='tight');plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(12,3.6))
for ax,(name,model) in zip(axes,models.items()):
    ConfusionMatrixDisplay.from_predictions(y_test,model.predict(X_test),
        labels=[0,1],display_labels=['No injury','Injury'],ax=ax,colorbar=False,cmap='Blues')
    ax.set_title(name)
fig.suptitle('Fixed test set: 160 players; default classification boundaries',y=1.03)
fig.tight_layout();fig.savefig(OUT/'figure2_confusion_matrices.png',bbox_inches='tight');plt.close(fig)

# %% Interpret the selected model without changing selection or tuning
# Test permutation importance is descriptive post-selection analysis, not feature selection.
# Correlated features can share importance; SD bars reflect permutations, not population CIs.
selected_model=models[selected_name]
perm=permutation_importance(selected_model,X_test,y_test,scoring='roc_auc',
    n_repeats=30,random_state=SEED,n_jobs=2)
importance=pd.DataFrame({'feature':X.columns,'auc_decrease_mean':perm.importances_mean,
    'auc_decrease_sd':perm.importances_std}).sort_values('auc_decrease_mean',ascending=False)
importance.to_csv(OUT/'permutation_importance.csv',index=False)
print('Top permutation predictors:\n',importance.head(8).to_string(index=False))
top=importance.head(10).iloc[::-1]
fig,ax=plt.subplots(figsize=(9,5.7))
ax.barh(top.feature,top.auc_decrease_mean,xerr=top.auc_decrease_sd,
    color=COLORS[selected_name],alpha=0.9,capsize=3)
ax.axvline(0,color='#666666',linewidth=0.7)
ax.set_xlabel('Decrease in test ROC-AUC after shuffling one feature')
ax.set_title(f'What {selected_name.lower()} uses to rank injury risk')
ax.text(0,-0.19,'30 permutations; error bars show shuffle SD. Predictive associations, not causal effects.',
    transform=ax.transAxes,fontsize=9)
fig.tight_layout();fig.savefig(OUT/'figure3_permutation_importance.png',bbox_inches='tight');plt.close(fig)

lr=models['Logistic regression']
names=lr.named_steps['preprocess'].get_feature_names_out()
coefs=pd.DataFrame({'feature':names,'coefficient':lr.named_steps['model'].coef_[0]})
coefs['absolute_coefficient']=coefs.coefficient.abs()
coefs.sort_values('absolute_coefficient',ascending=False).to_csv(OUT/'logistic_coefficients.csv',index=False)
# Numeric predictors share standard-deviation units; do not rank one-hot coefficients with them.
num_coefs=coefs[coefs.feature.str.startswith('numeric__')].nlargest(10,'absolute_coefficient').iloc[::-1]
fig,ax=plt.subplots(figsize=(9,5.7))
ax.barh(num_coefs.feature.str.replace('numeric__','',regex=False),num_coefs.coefficient,
    color=['#dc7936' if x>0 else '#167d9a' for x in num_coefs.coefficient])
ax.axvline(0,color='#555555',linewidth=0.8)
ax.set_xlabel('Log-odds coefficient per training-set standard deviation')
ax.set_title('Logistic regression: direction of predictive associations')
ax.text(0,-0.19,'Positive: higher fitted risk; negative: lower fitted risk. Conditional associations, not causation.',
    transform=ax.transAxes,fontsize=9)
fig.tight_layout();fig.savefig(OUT/'figure4_logistic_coefficients.png',bbox_inches='tight');plt.close(fig)

# %% Save a concise report and reproducibility metadata
def markdown_table(frame):
    headers=list(frame.columns)
    body=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    for row in frame.itertuples(index=False,name=None):
        body.append('| '+' | '.join(f'{x:.4f}' if isinstance(x,(float,np.floating)) else str(x) for x in row)+' |')
    return '\n'.join(body)

report=f'''# Blog 10: Football Injury Prediction — Reanalysis Results

## Dataset and audit
The supplied Excel file has {len(df)} observations, 18 predictors and a binary Injury_Next_Season target (400 cases in each class). There are no missing cells or fully duplicated rows. No observations were removed or imputed. BMI agrees with weight/(height in metres)^2 to a maximum absolute difference of {audit['bmi_max_absolute_error']:.3g}. This consistency check does not establish measurement validity.

Candidate source: https://www.kaggle.com/datasets/yuanchunhong/university-football-injury-prediction-dataset/data
The user reports obtaining the data from Kaggle. The original page body and collection methodology have not been independently verified. Do not claim that the student collected the data or verified medical records. Confirm the label definition and all feature measurement times from source documentation before writing them as facts. Sprint_Speed_10m_s and score units also require source confirmation.

## Reproducible procedure
- Reuse the original stratified 80/20 split, random seed 42: 640 training and 160 test records. Save row assignments.
- One-hot encode position; impute numeric/categorical data if needed; standardize numeric variables. All learned preprocessing occurs inside the training folds through a ColumnTransformer and Pipeline.
- Tune L2 logistic regression C; tune linear/RBF SVM C and RBF gamma. Use identical five shuffled stratified folds, seed 42, and mean CV ROC-AUC as the primary tuning criterion. Recall, precision, F1 and accuracy at default boundaries are secondary summaries. AUC evaluates ranking; this workflow does not optimize a high-recall intervention policy.
- Prefer logistic regression if its best training CV ROC-AUC is within 0.01 of the best algorithm; otherwise choose the higher-CV-AUC algorithm. This tolerance is a declared simplicity preference, not evidence of statistical equivalence. Selected model: **{selected_name}**.
- Evaluate the fixed models on the test data. Do not choose thresholds or features from test performance. SVM scores are decision margins, not calibrated injury probabilities.
- Explain the selected model using 30-repeat test permutation importance; report signed standardized numerical coefficients for logistic regression. Do not feed this test interpretation back into model changes.

## Training cross-validation results
{markdown_table(cv_results[['model','cv_roc_auc_mean','cv_roc_auc_sd','cv_accuracy_mean','cv_recall_mean','best_parameters']])}

CV SD describes variation across the five folds of the selected candidate; it is not a confidence interval. Best CV scores are also subject to tuning optimism.

## Fixed test results
{markdown_table(test_results)}

The prior-only baseline assigns every player the training prevalence (0.5). For hard classification, the tied class probabilities produce class 0, hence precision, recall and F1 are zero (zero-division convention). Its ROC-AUC and average precision are both 0.5. Average precision summarizes the precision–recall curve; it is not precision at the default threshold.

## Interpretation
The largest mean test AUC decreases after shuffling are:
{markdown_table(importance.head(8))}

Permutation error bars show standard deviation across shuffles, not sampling confidence intervals. Correlated variables may substitute for each other, so individual importance can be understated. Coefficients and permutation importance describe the model's predictive associations, not causal injury mechanisms or guaranteed benefits of intervention. Coefficients are not contribution percentages. Full one-hot position coding uses regularization; do not interpret those coefficients as unregularized reference-category contrasts.

## Limits to state in the blog
This is a reanalysis of an existing student project, and the original test set has already been inspected. It is a reused holdout, not a fresh untouched validation sample. A new random split of the same already inspected dataset would not create genuinely new independent validation. Generalization to other teams, seasons, or universities requires new data. The balanced sample prevalence need not equal the actual prevalence in a target team. Strong discrimination in this small supplied dataset alone does not establish readiness for athlete-care decisions. Prediction is not causation.

## Figures
![Test curves](figure1_test_curves.png)
![Confusion matrices](figure2_confusion_matrices.png)
![Permutation importance](figure3_permutation_importance.png)
![Signed logistic coefficients](figure4_logistic_coefficients.png)

## Execution environment
{json.dumps(versions,indent=2)}
'''
(OUT/'results_notes.md').write_text(report,encoding='utf-8')
(OUT/'environment.json').write_text(json.dumps(versions,indent=2))
print('Saved tables, figures, predictions, audit, and notes in',OUT)
