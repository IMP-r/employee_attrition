"""训练脚本：产出可直接部署的模型包 models/attrition_pipeline.joblib
模型：逻辑回归(不加权)，来自 notebook 第九步 CV 网格搜索结果（PR-AUC 最高）
环境：scikit-learn==1.9.1 / pandas / joblib
"""
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import (train_test_split, StratifiedKFold, GridSearchCV,
                                     cross_val_predict)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, precision_score, recall_score, average_precision_score,
                             roc_auc_score, classification_report)

SEED = 42
DATA_PATH = "data/HR-Employee-Attrition.csv"
OUT_PATH = "models/attrition_pipeline.joblib"

# ---------- 1. 读数据与清洗 ----------
df = pd.read_csv(DATA_PATH)
df = df.drop(columns=['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours'])

X = df.drop(columns=['Attrition'])
y = df['Attrition'].map({'Yes': 1, 'No': 0})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

# ---------- 2. 预处理流水线（与 notebook 第七步完全一致） ----------
num_cols = X_train.select_dtypes(include='number').columns.tolist()
cat_cols = X_train.select_dtypes(exclude='number').columns.tolist()

pre = ColumnTransformer([
    ('数值列', Pipeline([('填补', SimpleImputer(strategy='median')),
                       ('标准化', StandardScaler())]), num_cols),
    ('类别列', Pipeline([('填补', SimpleImputer(strategy='most_frequent')),
                       ('独热', OneHotEncoder(handle_unknown='ignore', drop='if_binary',
                                            sparse_output=False))]), cat_cols),
], verbose_feature_names_out=False)

pipe = Pipeline([('预处理', pre),
                 ('模型', LogisticRegression(max_iter=3000, random_state=SEED))])

# ---------- 3. 网格搜索（主指标 PR-AUC） ----------
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
gs = GridSearchCV(pipe, {'模型__C': [0.1, 1, 3, 10]},
                  scoring={'pr_auc': 'average_precision'}, refit='pr_auc',
                  cv=CV, n_jobs=-1)
gs.fit(X_train, y_train)
best_pipe = gs.best_estimator_
best_pipe.fit(X_train, y_train)

print(f'最优参数: {gs.best_params_} | CV PR-AUC {gs.best_score_:.4f}')

# ---------- 4. 阈值调优（notebook 第十二步） ----------
oof = cross_val_predict(best_pipe, X_train, y_train, cv=CV,
                        method='predict_proba', n_jobs=-1)[:, 1]
ths = np.arange(0.05, 0.96, 0.01)
f1s = [f1_score(y_train, (oof >= t).astype(int)) for t in ths]
THRESHOLD = float(round(ths[int(np.argmax(f1s))], 2))
print(f'训练集折外概率选出的阈值 = {THRESHOLD:.2f}')

# ---------- 5. 测试集评估 ----------
proba = best_pipe.predict_proba(X_test)[:, 1]
pred = (proba >= THRESHOLD).astype(int)
print(classification_report(y_test, pred, target_names=['留任', '离职'], digits=4))
print(f'阈值 {THRESHOLD:.2f} | PR-AUC {average_precision_score(y_test, proba):.4f} | '
      f'ROC-AUC {roc_auc_score(y_test, proba):.4f}')

# ---------- 6. 打包产物（模型 + 阈值 + 元信息） ----------
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
bundle = {
    'pipeline': best_pipe,
    'threshold': THRESHOLD,
    'model_name': 'LogisticRegression',
    'best_params': gs.best_params_,
    'cv_pr_auc': float(gs.best_score_),
    'test_pr_auc': float(average_precision_score(y_test, proba)),
    'test_roc_auc': float(roc_auc_score(y_test, proba)),
    'test_f1': float(f1_score(y_test, pred)),
    'test_precision': float(precision_score(y_test, pred)),
    'test_recall': float(recall_score(y_test, pred)),
    'features': X.columns.tolist(),
    'n_train': int(len(X_train)),
    'sklearn_version': __import__('sklearn').__version__,
}
joblib.dump(bundle, OUT_PATH)
print(f'已保存 {OUT_PATH}（sklearn {bundle["sklearn_version"]}）')
