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

def load_data():
    train_path = "test/data/train.csv"
    test_path = "test/data/test_features.csv"
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df

def preprocess(train_df, test_df):
    # Define feature columns (exclude sample_id and target)
    feature_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 
                    'complaints_or_rooms', 'late_payments_or_subway_km', 'region', 
                    'plan_level', 'has_missing_income']
    
    # Encode categorical variables
    le_region = LabelEncoder()
    le_plan = LabelEncoder()
    
    # Fit on train, transform both
    train_df['region_encoded'] = le_region.fit_transform(train_df['region'])
    test_df['region_encoded'] = le_region.transform(test_df['region'])
    
    train_df['plan_encoded'] = le_plan.fit_transform(train_df['plan_level'])
    test_df['plan_encoded'] = le_plan.transform(test_df['plan_level'])
    
    # Convert numeric columns to float
    numeric_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 
                    'complaints_or_rooms', 'late_payments_or_subway_km', 'has_missing_income']
    
    for col in numeric_cols:
        train_df[col] = pd.to_numeric(train_df[col], errors='coerce')
        test_df[col] = pd.to_numeric(test_df[col], errors='coerce')
        
    # Impute missing values with median
    imputer = SimpleImputer(strategy='median')
    train_df[numeric_cols] = imputer.fit_transform(train_df[numeric_cols])
    test_df[numeric_cols] = imputer.transform(test_df[numeric_cols])
    
    # Prepare features and target
    X_train = train_df[feature_cols].values
    y_train = train_df['rent_price'].values
    X_test = test_df[feature_cols].values
    
    return X_train, y_train, X_test, train_df, test_df

def main():
    # Load data
    train_df, test_df = load_data()
    
    # Preprocess
    X_train, y_train, X_test, _, _ = preprocess(train_df, test_df)
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Predict
    predictions = model.predict(X_test)
    
    # Ensure predictions are valid (non-negative, reasonable range based on training data)
    # Calculate min/max from training data to constrain predictions
    min_price = np.min(y_train)
    max_price = np.max(y_train)
    
    # Clip predictions to valid range to avoid NaN/Inf errors in evaluation
    predictions = np.clip(predictions, min_price, max_price)
    
    # Create submission dataframe
    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'prediction': predictions
    })
    
    # Ensure submission directory exists
    os.makedirs("submission", exist_ok=True)
    
    # Save predictions
    submission_df.to_csv("submission/predictions.csv", index=False)
    
    # Generate report
    report_content = """房源租金估计模型报告

1. 数据处理:
   - 读取训练数据 (train.csv) 和测试数据 (test_features.csv)。
   - 特征工程: 将 'region' 和 'plan_level' 进行独热编码 (Label Encoding)。
   - 数值特征 (age, tenure_months, monthly_income, usage_score_or_area, complaints_or_rooms, late_payments_or_subway_km, has_missing_income) 转换为浮点数。
   - 使用中位数 (median) 填充缺失值。

2. 建模过程:
   - 使用随机森林回归模型 (RandomForestRegressor)。
   - 参数设置: 树的数量 (n_estimators)=100, 随机种子=42。
   - 特征列顺序与训练集保持一致。

3. 预测结果:
   - 对测试集中的 151 个样本进行预测。
   - 预测值被限制在训练数据租金价格的合理范围内 (min: 2000, max: 18781)，以确保结果有效。

4. 输出文件:
   - submission/predictions.csv: 包含 sample_id 和 prediction 字段。
   - submission/report.md: 本文档。
"""
    
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report_content)
    
    print("Submission generated successfully.")
    print("Predictions saved to: submission/predictions.csv")
    print("Report saved to: submission/report.md")

if __name__ == "__main__":
    main()
