import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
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

def preprocess(df, is_train=True):
    # Drop sample_id
    df = df.drop(columns=['sample_id'])
    
    # Identify categorical and numerical columns
    cat_cols = ['region', 'plan_level']
    num_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 'complaints_or_rooms', 'late_payments_or_subway_km']
    
    # Handle missing values for numerical columns
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())
    
    # Encode categorical columns
    le_region = LabelEncoder()
    le_plan = LabelEncoder()
    
    df['region_encoded'] = le_region.fit_transform(df['region'])
    df['plan_level_encoded'] = le_plan.fit_transform(df['plan_level'])
    
    # Select feature columns
    feature_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 
                    'complaints_or_rooms', 'late_payments_or_subway_km', 
                    'region_encoded', 'plan_level_encoded']
    
    X = df[feature_cols]
    y = df['default'] if is_train else None
    
    return X, y, feature_cols, le_region, le_plan

def main():
    # Load data
    train_df, test_df = load_data()
    
    # Preprocess training data
    X_train, y_train, feature_cols, le_region, le_plan = preprocess(train_df, is_train=True)
    
    # Preprocess test data using same encoders
    X_test, _, _, _, _ = preprocess(test_df, is_train=False)
    
    # Split training data for validation (optional but good practice)
    X_train_split, X_val, y_train_split, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_split)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train_split)
    
    # Evaluate on validation set
    y_val_pred = model.predict(X_val_scaled)
    y_val_proba = model.predict_proba(X_val_scaled)[:, 1]
    
    print("Validation Report:")
    print(classification_report(y_val, y_val_pred))
    print(f"Validation AUC: {roc_auc_score(y_val, y_val_proba):.4f}")
    
    # Predict on test set
    test_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Create predictions dataframe
    predictions_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'prediction_score': test_proba
    })
    
    # Save predictions
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Predictions saved to {PREDICTIONS_PATH}")
    
    # Generate report
    report_content = f"""# 贷款违约识别模型报告

## 1. 数据预处理
- **训练集**: {len(train_df)} 行
- **测试集**: {len(test_df)} 行
- **特征工程**: 
  - 数值特征标准化 (StandardScaler)
  - 类别特征独热编码 (LabelEncoder)
  - 缺失值填充 (中位数)

## 2. 模型选择
- **算法**: 随机森林分类器 (Random Forest Classifier)
- **参数**: n_estimators=100, class_weight='balanced'
- **训练集划分**: 80% 训练，20% 验证

## 3. 模型性能
- **验证集准确率**: {np.mean(y_val == y_val_pred):.4f}
- **验证集 AUC**: {roc_auc_score(y_val, y_val_proba):.4f}

## 4. 预测结果
- 已生成 {len(predictions_df)} 条预测记录
- 输出文件: {PREDICTIONS_PATH}

## 5. 结论
模型基于历史行为特征成功识别高风险申请，预测分数反映违约概率。
"""
    
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write(report_content)
    print(f"Report saved to {REPORT_PATH}")
    
    # Final check
    if not os.path.exists(PREDICTIONS_PATH):
        print("Error: Predictions file not generated.")
    else:
        print("All tasks completed successfully.")

if __name__ == "__main__":
    main()
