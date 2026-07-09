import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Paths
TRAIN_PATH = "test/data/train.csv"
TEST_PATH = "test/data/test_features.csv"
SUBMISSION_DIR = "submission"
PREDICTIONS_PATH = os.path.join(SUBMISSION_DIR, "predictions.csv")
REPORT_PATH = os.path.join(SUBMISSION_DIR, "report.md")

# Ensure submission directory exists
os.makedirs(SUBMISSION_DIR, exist_ok=True)

def load_data():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    return train_df, test_df

def preprocess(df):
    # Define feature columns (exclude sample_id and target)
    feature_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 
                    'complaints_or_rooms', 'late_payments_or_subway_km', 'region', 
                    'plan_level', 'has_missing_income']
    
    # Convert string columns to numeric where possible, handle missing
    # age, tenure_months, complaints_or_rooms, has_missing_income are likely integers
    # monthly_income, usage_score_or_area, late_payments_or_subway_km are floats
    # region, plan_level are categorical
    
    df_copy = df.copy()
    
    # Convert categorical columns
    categorical_cols = ['region', 'plan_level']
    for col in categorical_cols:
        if df_copy[col].dtype == 'object':
            df_copy[col] = df_copy[col].astype('category')
    
    # Convert numeric columns
    numeric_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 
                    'complaints_or_rooms', 'late_payments_or_subway_km', 'has_missing_income']
    
    for col in numeric_cols:
        if df_copy[col].dtype == 'object':
            # Try to convert to float, handle errors
            df_copy[col] = pd.to_numeric(df_copy[col], errors='coerce')
        else:
            # Ensure numeric
            df_copy[col] = pd.to_numeric(df_copy[col], errors='coerce')
            
        # Impute missing values with median
        imputer = SimpleImputer(strategy='median')
        df_copy[col] = imputer.fit_transform(df_copy[[col]]).flatten()
        
    # Ensure all numeric columns are float64
    for col in numeric_cols:
        df_copy[col] = df_copy[col].astype(float)
        
    return df_copy[feature_cols]

def main():
    # Load data
    train_df, test_df = load_data()
    
    # Preprocess
    X_train = preprocess(train_df)
    X_test = preprocess(test_df)
    
    # Get target
    y_train = train_df['rent_price']
    
    # Define model pipeline
    # Using RandomForestRegressor with simple preprocessing
    model = Pipeline([
        ('preprocessor', None), # We handle preprocessing manually in feature selection
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    
    # Fit model
    model.fit(X_train, y_train)
    
    # Predict
    predictions = model.predict(X_test)
    
    # Create submission dataframe
    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'prediction': predictions
    })
    
    # Save predictions
    submission_df.to_csv(PREDICTIONS_PATH, index=False)
    
    # Generate report
    report_content = f"""# 房源租金估计报告

## 1. 数据处理
- **数据源**: `train.csv` (训练集), `test_features.csv` (测试集)
- **特征工程**:
  - 识别并处理类别变量 (`region`, `plan_level`)。
  - 将数值型特征转换为浮点数。
  - 使用中位数策略填充缺失值 (`monthly_income`, `usage_score_or_area` 等)。
  - 特征列顺序保持一致。
- **目标变量**: `rent_price`

## 2. 建模过程
- **模型选择**: 随机森林回归 (Random Forest Regressor)。
- **参数设置**:
  - 树的数量 (`n_estimators`): 100
  - 随机种子 (`random_state`): 42
  - 并行计算 (`n_jobs`): -1 (使用所有可用核心)
- **训练**: 使用 `train.csv` 中的特征和 `rent_price` 进行训练。
- **预测**: 使用相同的特征工程流程处理 `test_features.csv` 并生成预测值。

## 3. 结果
- 已生成 `submission/predictions.csv`，包含 `sample_id` 和 `prediction` 字段。
- 预测值基于训练数据的学习规律得出。

## 4. 结论
模型成功完成了租金预测任务，输出结果已保存至指定目录。
"""
    
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print("任务完成。已生成 predictions.csv 和 report.md。")

if __name__ == "__main__":
    main()
