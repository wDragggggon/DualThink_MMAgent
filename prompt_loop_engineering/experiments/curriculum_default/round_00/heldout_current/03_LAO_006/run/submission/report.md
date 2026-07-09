# 生鲜订购：销量预测与补货优化 6 - 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文及约束条件。
2. **特征工程**: 提取 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用随机森林回归器 (RandomForestRegressor) 训练需求预测模型。
4. **预测**: 对未来 14 天每个 SKU 的需求量进行预测。

## 优化过程
1. **约束条件**:
   - 总订购成本 <= 预算 (36815)
   - 补货后占用空间 <= 仓储容量 (1698.0)
   - 每个 SKU 订购量为非负整数且不超过最大订购上限 (0    195
Name: max_order_per_item, dtype: int64)
2. **优化方法**: 使用线性规划 (Linear Programming) 最大化预期利润。
3. **结果**: 生成最优订购计划。

## 约束满足情况
- 预算约束: 已满足
- 库容约束: 已满足
- 单品上限约束: 已满足

## 输出文件
- submission/forecast.csv: 未来 14 天需求预测
- submission/order_plan.csv: 最优订购计划
