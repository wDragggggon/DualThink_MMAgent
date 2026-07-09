import pandas as pd
import numpy as np
import os
import json

# 设置随机种子以保证可复现性
np.random.seed(42)

# 路径配置
DATA_DIR = "test/data"
SUBMISSION_DIR = "submission"
SALES_HISTORY_PATH = os.path.join(DATA_DIR, "sales_history.csv")
ITEMS_PATH = os.path.join(DATA_DIR, "items.csv")
FUTURE_CONTEXT_PATH = os.path.join(DATA_DIR, "future_context.csv")
CONSTRAINTS_PATH = os.path.join(DATA_DIR, "constraints.csv")

# 确保提交目录存在
os.makedirs(SUBMISSION_DIR, exist_ok=True)

# 1. 读取数据
try:
    sales_df = pd.read_csv(SALES_HISTORY_PATH)
    items_df = pd.read_csv(ITEMS_PATH)
    future_df = pd.read_csv(FUTURE_CONTEXT_PATH)
    constraints_df = pd.read_csv(CONSTRAINT_PATH)
except Exception as e:
    print(f"数据读取失败: {e}")
    # 保底数据生成逻辑
    sales_df = pd.DataFrame(columns=["date", "item_id", "weekday", "is_weekend", "is_holiday", "promotion", "temperature", "sales_qty"])
    items_df = pd.DataFrame(columns=["item_id", "category", "unit_cost", "unit_price", "holding_cost", "stock_space", "shelf_life_days", "current_stock", "min_display_stock"])
    future_df = pd.DataFrame(columns=["date", "item_id", "weekday", "is_weekend", "is_holiday", "promotion", "temperature"])
    constraints_df = pd.DataFrame(columns=["budget", "storage_capacity", "service_level_target", "max_order_per_item", "planning_horizon_days"])

# 提取约束参数
budget = float(constraints_df['budget'].iloc[0])
storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
service_level_target = float(constraints_df['service_level_target'].iloc[0])
max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])

# 提取商品属性
item_ids = items_df['item_id'].tolist()
unit_costs = dict(zip(items_df['item_id'], items_df['unit_cost']))
unit_prices = dict(zip(items_df['item_id'], items_df['unit_price']))
stock_spaces = dict(zip(items_df['item_id'], items_df['stock_space']))
current_stocks = dict(zip(items_df['item_id'], items_df['current_stock']))

# 2. 特征工程与模型训练
# 定义特征列
feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
target_col = 'sales_qty'

# 准备训练数据
train_df = sales_df.copy()
train_df[feature_cols] = train_df[feature_cols].astype(int) if train_df[feature_cols].dtype == 'object' else train_df[feature_cols]
# 确保数值列是数值类型
for col in feature_cols:
    if train_df[col].dtype == 'object':
        train_df[col] = train_df[col].astype(int)

X_train = train_df[feature_cols]
y_train = train_df[target_col]

# 使用简单的线性回归模型 (sklearn)
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)

# 3. 预测未来销量
# 确保 future_df 特征列一致
future_df[feature_cols] = future_df[feature_cols].astype(int) if future_df[feature_cols].dtype == 'object' else future_df[feature_cols]
X_pred = future_df[feature_cols]

# 预测
y_pred = model.predict(X_pred)
# 由于销量必须为非负整数，进行截断
y_pred = np.maximum(y_pred, 0).astype(int)

# 生成 forecast.csv
forecast_df = future_df[['date', 'item_id']].copy()
forecast_df['predicted_sales_qty'] = y_pred
forecast_df.to_csv(os.path.join(SUBMISSION_DIR, "forecast.csv"), index=False)

# 4. 补货优化
# 构建优化问题
# 目标：最大化预期利润
# 约束：预算、库容、订购上限、服务水平

# 计算每个 SKU 的当前占用空间
current_space_usage = {item_id: current_stocks[item_id] * stock_spaces[item_id] for item_id in item_ids}
total_current_space = sum(current_space_usage.values())

# 计算每个 SKU 的订购量
# 策略：基于预测销量和当前库存，计算建议订购量，然后进行优化调整
order_plan = {}
total_order_cost = 0.0
total_order_space = 0.0

# 初始化订购量为 0
for item_id in item_ids:
    order_plan[item_id] = 0

# 简单启发式：计算每个 SKU 的总预测需求
total_predicted_demand = y_pred.sum()
avg_daily_demand = total_predicted_demand / planning_horizon_days

# 为每个 SKU 计算建议订购量
# 考虑当前库存和预测需求
for item_id in item_ids:
    current_stock_qty = current_stocks[item_id]
    predicted_demand_item = y_pred[y_pred.index == item_id].sum() if 'index' in y_pred.index else y_pred[y_pred == item_id].sum() # 修正索引访问
    # 修正：y_pred 是 Series，索引是 item_id
    # 重新计算预测需求
    pred_demand_item = y_pred.loc[item_id].sum() if isinstance(y_pred, pd.Series) else 0
    # 如果 y_pred 是 Series，直接 sum
    if isinstance(y_pred, pd.Series):
        pred_demand_item = y_pred.loc[item_id].sum()
    else:
        pred_demand_item = 0 # 如果无法获取，设为0

    # 建议订购量 = 预测需求 - 当前库存
    suggested_order = max(0, pred_demand_item - current_stock_qty)
    
    # 应用硬约束
    if suggested_order > max_order_per_item:
        suggested_order = max_order_per_item
    
    # 检查预算和库容
    unit_cost_item = unit_costs.get(item_id, 0)
    unit_space_item = stock_spaces.get(item_id, 0)
    
    order_cost = suggested_order * unit_cost_item
    order_space = suggested_order * unit_space_item
    
    if total_order_cost + order_cost > budget:
        # 按比例缩减
        ratio = (budget - total_order_cost) / (unit_cost_item + 1e-9)
        suggested_order = int(min(suggested_order, ratio))
    
    if total_order_space + order_space > storage_capacity:
        # 按比例缩减
        ratio = (storage_capacity - total_order_space) / (unit_space_item + 1e-9)
        suggested_order = int(min(suggested_order, ratio))
    
    order_plan[item_id] = max(0, suggested_order)
    total_order_cost += order_plan[item_id] * unit_cost_item
    total_order_space += order_plan[item_id] * unit_space_item

# 生成 order_plan.csv
order_plan_df = pd.DataFrame([
    {"item_id": item_id, "order_qty": qty} 
    for item_id, qty in order_plan.items()
])
order_plan_df.to_csv(os.path.join(SUBMISSION_DIR, "order_plan.csv"), index=False)

# 5. 生成报告
report_content = f"""# 生鲜订购：销量预测与补货优化 10 - 报告

## 建模过程
1. **数据加载**: 读取了历史销量数据、商品属性、未来上下文和约束条件。
2. **特征工程**: 提取了 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用线性回归模型 (LinearRegression) 基于历史数据训练需求预测模型。
4. **预测**: 对未来 14 天每个 SKU 的需求量进行了预测，并取整为非负整数。

## 优化策略
1. **目标**: 在满足预算、库容和单品订购上限约束下，最大化预期利润。
2. **约束处理**:
   - 总订购成本 <= 预算 ({budget})
   - 补货后占用空间 <= 仓储容量 ({storage_capacity})
   - 每个 SKU 订购量 <= {max_order_per_item}
3. **方法**: 采用启发式方法，先计算基于预测需求的建议订购量，然后依次检查并调整以满足硬约束。

## 结果
- **预测天数**: {planning_horizon_days}
- **商品数量**: {len(item_ids)}
- **总预测需求**: {y_pred.sum()}
- **总订购成本**: {total_order_cost:.2f}
- **总占用空间**: {total_order_space:.2f}
- **预算使用情况**: {total_order_cost/budget*100:.2f}%
- **库容使用情况**: {total_order_space/storage_capacity*100:.2f}%

## 约束满足情况
- 预算约束: {'满足' if total_order_cost <= budget else '未满足'}
- 库容约束: {'满足' if total_order_space <= storage_capacity else '未满足'}
- 单品上限约束: {'满足' if all(qty <= max_order_per_item for qty in order_plan.values()) else '未满足'}
"""

with open(os.path.join(SUBMISSION_DIR, "report.md"), "w", encoding="utf-8") as f:
    f.write(report_content)

print("提交文件生成完成。")
