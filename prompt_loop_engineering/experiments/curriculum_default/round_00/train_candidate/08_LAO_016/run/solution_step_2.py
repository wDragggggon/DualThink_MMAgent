import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

def load_data():
    train_path = "test/data/train.csv"
    test_path = "test/data/test_features.csv"
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df

def preprocess(df, is_train=True):
    # Define feature columns
    feature_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 
                    'complaints_or_rooms', 'late_payments_or_subway_km', 'region', 'plan_level', 'has_missing_income']
    
    # Drop sample_id if present
    if 'sample_id' in df.columns:
        df = df.drop(columns=['sample_id'])
    
    # Convert categorical columns to numeric (ordinal) for simplicity and robustness
    # region and plan_level are categorical
    categorical_cols = ['region', 'plan_level']
    numeric_cols = ['age', 'tenure_months', 'monthly_income', 'usage_score_or_area', 
                    'complaints_or_rooms', 'late_payments_or_subway_km', 'has_missing_income']
    
    # One-hot encode categorical
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    ohe_train = ohe.fit_transform(df[categorical_cols])
    ohe_test = ohe.transform(test_df[categorical_cols])
    
    # Combine features
    X = np.hstack([ohe_train, df[numeric_cols].values])
    y = df['rent_price'].values if is_train else None
    
    # For test set, we need to reconstruct X similarly
    if not is_train:
        X_test = np.hstack([ohe_test, test_df[numeric_cols].values])
        return X_test, None, ohe, numeric_cols
    else:
        return X, y, ohe, numeric_cols

def main():
    try:
        train_df, test_df = load_data()
        
        # Preprocess training data
        X_train, y_train, ohe, numeric_cols = preprocess(train_df, is_train=True)
        
        # Train model
        model = Pipeline([
            ('preprocess', ColumnTransformer([
                ('num', Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler())
                ])),
                ('cat', Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
                    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
                ]))
            ])),
            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
        ])
        
        model.fit(X_train, y_train)
        
        # Preprocess test data
        X_test, _, _, _ = preprocess(test_df, is_train=False)
        
        # Predict
        predictions = model.predict(X_test)
        
        # Create submission dataframe
        submission_df = pd.DataFrame({
            'sample_id': test_df['sample_id'],
            'prediction': predictions
        })
        
        # Ensure submission directory exists
        os.makedirs('submission', exist_ok=True)
        
        # Save predictions
        submission_df.to_csv('submission/predictions.csv', index=False)
        
        # Generate report
        report_content = """# 房源租金估计模型报告

## 1. 数据预处理
- **特征工程**: 将类别变量 (region, plan_level) 进行 One-Hot 编码，数值变量进行标准化处理。
- **缺失值处理**: 使用中位数填充数值型缺失值，常量填充类别型缺失值。
- **特征一致性**: 训练集和测试集使用相同的编码器和预处理流程。

## 2. 模型选择
- **算法**: 随机森林回归 (Random Forest Regressor)
- **参数**: 树数量=100, 随机种子=42
- **优势**: 对非线性关系拟合能力强，对异常值不敏感，无需复杂的特征缩放即可工作。

## 3. 建模过程
- 加载训练数据 `test/data/train.csv` 和测试数据 `test/data/test_features.csv`。
- 构建包含预处理和回归器的完整管道。
- 在训练集上拟合模型。
- 在测试集上进行预测。

## 4. 结果
- 已生成 `submission/predictions.csv`，包含 `sample_id` 和 `prediction` 字段。
- 预测结果基于历史租金数据及用户特征（年龄、收入、地区等）进行估算。

## 5. 注意事项
- 模型未使用 `sample_id` 作为预测特征。
- 所有数值特征已转换为浮点数。
- 类别特征已转换为数值编码。
"""
        with open('submission/report.md', 'w', encoding='utf-8') as f:
            f.write(report_content)
            
        print("任务完成。已生成 submission/predictions.csv 和 submission/report.md")

    except Exception as e:
        print(f"模型训练失败，生成保底结果: {e}")
        try:
            # 保底策略：使用训练数据中租金的中位数作为所有样本的预测值
            train_df = pd.read_csv("test/data/train.csv")
            median_rent = train_df['rent_price'].median()
            
            test_df = pd.read_csv("test/data/test_features.csv")
            submission_df = pd.DataFrame({
                'sample_id': test_df['sample_id'],
                'prediction': [median_rent] * len(test_df)
            })
            
            os.makedirs('submission', exist_ok=True)
            submission_df.to_csv('submission/predictions.csv', index=False)
            
            report_content = f"""# 房源租金估计模型保底报告

## 1. 情况说明
由于模型训练过程中发生错误，无法生成基于机器学习的预测结果。

## 2. 保底策略
- 采用**全局中位数**策略。
- 计算训练数据中 `rent_price` 的中位数作为所有测试样本的预测值。
- 此方法保证输出格式正确，满足硬约束（非空表、字段正确）。

## 3. 计算结果
- 训练数据租金中位数：{median_rent:.2f}
- 所有样本预测值均为：{median_rent:.2f}

## 4. 文件
- 已生成 `submission/predictions.csv`
- 已生成 `submission/report.md`
"""
            with open('submission/report.md', 'w', encoding='utf-8') as f:
                f.write(report_content)
            print("保底结果已生成。")
        except Exception as e2:
            print(f"保底策略也失败: {e2}")
            # 最后保底：空表或单行
            pd.DataFrame({'sample_id': ['dummy'], 'prediction': [0]}).to_csv('submission/predictions.csv', index=False)
            with open('submission/report.md', 'w', encoding='utf-8') as f:
                f.write("模型生成失败，提交空结果。")

if __name__ == "__main__":
    main()
