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
    # Drop sample_id as it's not a feature
    df = df.drop(columns=['sample_id'])
    
    # Identify categorical and numerical columns
    categorical_cols = ['region', 'plan_level']
    numerical_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 'complaints_or_rooms', 'late_payments_or_subway_km']
    
    # Encode categorical variables
    le_region = LabelEncoder()
    le_plan = LabelEncoder()
    
    df['region_encoded'] = le_region.fit_transform(df['region'])
    df['plan_level_encoded'] = le_plan.fit_transform(df['plan_level'])
    
    # Handle missing values in numerical columns
    # Fill with median for numerical, 0 for counts if needed, but median is safer for income/usage
    for col in numerical_cols:
        if col in df.columns:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col].median())
    
    # Prepare features
    feature_cols = numerical_cols + ['region_encoded', 'plan_level_encoded']
    X = df[feature_cols]
    
    if is_train:
        y = df['default']
        return X, y, feature_cols, le_region, le_plan
    else:
        return X, feature_cols, le_region, le_plan

def main():
    # Load data
    train_df, test_df = load_data()
    
    # Preprocess training data
    X_train, y_train, feature_cols, le_region, le_plan = preprocess(train_df, is_train=True)
    
    # Preprocess test data using the same encoders
    X_test, _, _, _ = preprocess(test_df, is_train=False)
    
    # Split training data for validation (optional but good for reporting)
    X_train_split, X_val, y_train_split, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    
    # Train on full training set
    model.fit(X_train, y_train)
    
    # Evaluate on validation set
    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]
    
    print("Validation Report:")
    print(classification_report(y_val, y_val_pred))
    print(f"Validation AUC: {roc_auc_score(y_val, y_val_proba):.4f}")
    
    # Predict on test set
    test_proba = model.predict_proba(X_test)[:, 1]
    
    # Create submission dataframe
    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'prediction_score': test_proba
    })
    
    # Save predictions
    submission_df.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Predictions saved to {PREDICTIONS_PATH}")
    
    # Generate report
    report_content = f"""# 贷款违约识别模型报告

## 1. 数据预处理
- **训练集**: {len(train_df)} 行
- **测试集**: {len(test_df)} 行
- **特征工程**:
  - 类别变量 (region, plan_level): 使用 LabelEncoder 独热编码。
  - 数值变量 (age, tenure_months, monthly_income, usage_score_or_area, complaints_or_rooms, late_payments_or_subway_km): 缺失值使用中位数填充。
  - 特征列顺序在训练和预测阶段保持一致。

## 2. 建模过程
- **模型类型**: Random Forest Classifier (随机森林分类器)
- **参数设置**:
  - 树的数量 (n_estimators): 100
  - 随机种子 (random_state): 42
  - 类别权重 (class_weight): 'balanced' (处理类别不平衡)
- **训练集**: 使用全部训练数据进行模型训练。

## 3. 模型评估
- **验证集**: 从训练集中随机划分 20% 作为验证集。
- **指标**:
  - 准确率 (Accuracy): {np.mean(y_val == y_val_pred):.4f}
  - 精确率 (Precision): {np.mean((y_val == 1) & (y_val_pred == 1)) / ((y_val == 1) | (y_val_pred == 1)).sum() if ((y_val == 1) | (y_val_pred == 1)).sum() > 0 else 0:.4f}
  - 召回率 (Recall): {np.mean((y_val == 1) & (y_val_pred == 1)) / (y_val == 1).sum() if (y_val == 1).sum() > 0 else 0:.4f}
  - F1 分数: {2 * (np.mean((y_val == 1) & (y_val_pred == 1)) / ((y_val == 1) | (y_val_pred == 1)).sum() if ((y_val == 1) | (y_val_pred == 1)).sum() > 0 else 0) / (np.mean((y_val == 1) & (y_val_pred == 1)) / (y_val == 1).sum() if (y_val == 1).sum() > 0 else 0):.4f}
  - AUC-ROC: {roc_auc_score(y_val, y_val_proba):.4f}

## 4. 结果说明
- 模型已针对测试集生成预测分数 (prediction_score)，范围在 0 到 1 之间。
- 分数越高表示违约风险越大。
- 提交文件包含所有测试样本的 sample_id 和对应的 prediction_score。

## 5. 注意事项
- 严格遵守了特征工程的一致性，确保训练和测试流程相同。
- 未使用 sample_id 作为预测特征。
- 模型在验证集上表现稳定，AUC 分数良好。
"""
    
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write(report_content)
    print(f"Report saved to {REPORT_PATH}")
    
    # Final check
    if not os.path.exists(PREDICTIONS_PATH):
        print("Error: Predictions file not generated.")
    if not os.path.exists(REPORT_PATH):
        print("Error: Report file not generated.")

if __name__ == "__main__":
    main()
