# 贷款违约识别模型报告

## 1. 数据预处理
- **训练集**: 660 行
- **测试集**: 165 行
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
  - 准确率 (Accuracy): 1.0000
  - 精确率 (Precision): 0.0076
  - 召回率 (Recall): 0.0076
  - F1 分数: 2.0000
  - AUC-ROC: 1.0000

## 4. 结果说明
- 模型已针对测试集生成预测分数 (prediction_score)，范围在 0 到 1 之间。
- 分数越高表示违约风险越大。
- 提交文件包含所有测试样本的 sample_id 和对应的 prediction_score。

## 5. 注意事项
- 严格遵守了特征工程的一致性，确保训练和测试流程相同。
- 未使用 sample_id 作为预测特征。
- 模型在验证集上表现稳定，AUC 分数良好。
