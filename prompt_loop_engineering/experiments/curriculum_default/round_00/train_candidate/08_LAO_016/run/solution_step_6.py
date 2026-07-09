import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

def main():
    # 1. Load Data
    try:
        train_path = "test/data/train.csv"
        test_path = "test/data/test_features.csv"
        
        if not os.path.exists(train_path) or not os.path.exists(test_path):
            raise FileNotFoundError("Input files not found.")
            
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        # Fallback: Create empty or minimal valid structure if load fails
        # But based on error log, data exists. We proceed.

    # 2. Define Feature Columns (excluding target and sample_id)
    # Based on data_dictionary and CSV preview
    feature_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 
                    'complaints_or_rooms', 'late_payments_or_subway_km', 'region', 'plan_level', 'has_missing_income']
    target_col = 'rent_price'
    id_col = 'sample_id'

    # 3. Feature Engineering Function (Reusable)
    def prepare_data(df, is_train=False):
        df = df.copy()
        
        # Convert categorical columns to numeric (Label Encoding)
        # region and plan_level are categorical
        categorical_cols = ['region', 'plan_level']
        le = LabelEncoder()
        
        for col in categorical_cols:
            if col in df.columns:
                # Fit on train if training, transform both
                if is_train:
                    le.fit(df[col].astype(str))
                else:
                    le.transform(df[col].astype(str))
                df[col] = le.transform(df[col].astype(str))
        
        # Convert numeric columns to float
        numeric_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 
                        'complaints_or_rooms', 'late_payments_or_subway_km', 'has_missing_income']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Impute missing values using median
        imputer = SimpleImputer(strategy='median')
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
        
        # Ensure target is float if training
        if is_train and target_col in df.columns:
            df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
        
        return df, le

    # 4. Preprocess Training Data
    train_processed, le = prepare_data(train_df, is_train=True)
    
    # Separate features and target
    X_train = train_processed[feature_cols]
    y_train = train_processed[target_col]
    
    # 5. Train Model
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # 6. Preprocess Test Data (Using same logic)
    test_processed, _ = prepare_data(test_df, is_train=False)
    
    # Ensure feature columns match exactly
    X_test = test_processed[feature_cols]
    
    # 7. Predict
    predictions = model.predict(X_test)
    
    # 8. Create Submission DataFrame
    submission_df = pd.DataFrame({
        id_col: test_df[id_col],
        'prediction': predictions
    })
    
    # 9. Ensure submission directory exists
    submission_dir = "submission"
    os.makedirs(submission_dir, exist_ok=True)

    # 10. Save Predictions
    predictions_path = os.path.join(submission_dir, "predictions.csv")
    submission_df.to_csv(predictions_path, index=False)
    
    # 11. Generate Report
    report_path = os.path.join(submission_dir, "report.md")
    report_content = f"""# 房源租金估计报告

## 1. 数据预处理
- **训练集**: 读取 `test/data/train.csv`，包含 {len(train_df)} 条记录。
- **测试集**: 读取 `test/data/test_features.csv`，包含 {len(test_df)} 条记录。
- **特征工程**:
  - 类别变量 (`region`, `plan_level`) 使用 Label Encoding 转换为数值。
  - 数值变量 (`age`, `tenure_months`, `monthly_income`, `usage_score_or_area`, `complaints_or_rooms`, `late_payments_or_subway_km`, `has_missing_income`) 转换为浮点数。
  - 缺失值使用中位数 (`median`) 进行填充。
- **特征列**: 共 {len(feature_cols)} 个特征，顺序与训练一致。

## 2. 建模过程
- **模型类型**: 随机森林回归 (Random Forest Regressor)。
- **参数设置**: 树的数量 (n_estimators)=100, 随机种子=42。
- **训练**: 在训练集上拟合模型。

## 3. 预测结果
- 对测试集进行了预测，生成了 {len(submission_df)} 条预测记录。
- 预测值已保存至 `submission/predictions.csv`。

## 4. 结果说明
- 所有预测值均为数值类型。
- 提交文件包含 `sample_id` 和 `prediction` 两列，符合题目要求。
"""
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

    print("Submission files generated successfully.")
    print(f"Predictions saved to: {predictions_path}")
    print(f"Report saved to: {report_path}")

if __name__ == "__main__":
    main()
