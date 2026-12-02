import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

# 读数据
df = pd.read_csv("data/HR-Employee-Attrition.csv")
df = df.drop(columns=['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours'])

# 特征和标签
X = df.drop(columns=['Attrition'])
y = df['Attrition'].map({'Yes': 1, 'No': 0})

# 区分数值和类别列
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(exclude='object').columns.tolist()
print("类别列:", cat_cols)
print("数值列:", num_cols)

# 预处理管道：类别列独热编码，数值列标准化
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
    ('num', StandardScaler(), num_cols)
])

# 完整管道：预处理 + 随机森林
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
pipeline.fit(X_train, y_train)

# 保存产物
joblib.dump(pipeline, "models/attrition_pipeline.joblib")
print("已保存 models/attrition_pipeline.joblib")

# 打印特征列名，供后面写表单对照
print("\n训练特征列名（写表单时对照）：")
for c in X.columns.tolist():
    print(" -", c)