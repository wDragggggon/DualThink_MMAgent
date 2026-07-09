# 房源租金估计模型报告

## 1. 数据处理
- **训练集**: 读取 `test/data/train.csv`，包含 604 行样本。
- **测试集**: 读取 `test/data/test_features.csv`，包含 151 行样本。
- **特征工程**:
  - 数值列 (`age`, `tenure_months`, `usage_score_or_area`, `complaints_or_rooms`, `late_payments_or_subway_km`) 转换为数值类型。
  - `monthly_income` 转换为数值类型，缺失值用训练集的中位数填充。
  - `has_missing_income` 列在训练集生成，测试集若缺失则设为 0。
  - 类别变量 `region` 和 `plan_level` 进行 One-Hot 编码。
- **特征列**: 排除 `sample_id` 和 `rent_price`，保留其余特征。

## 2. 建模过程
- **模型选择**: 使用 `sklearn` 的 `LinearRegression` 模型。
- **标准化**: 使用 `StandardScaler` 对特征进行标准化，确保量纲一致。
- **训练**: 在训练集上拟合模型，计算预测值。

## 3. 结果
- **预测文件**: `submission/predictions.csv`
- **字段**: `sample_id`, `prediction`
- **行数**: 151 行，对应测试集所有样本。

## 4. 结论
模型基于线性回归，对测试集样本进行了租金预测。预测值已保存至提交文件。
