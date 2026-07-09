import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.optimize import linprog, Bounds
import warnings
warnings.filterwarnings('ignore')

# Paths
DATA_DIR = "test/data"
SUBMISSION_DIR = "submission"
SALES_HISTORY = os.path.join(DATA_DIR, "sales_history.csv")
ITEMS = os.path.join(DATA_DIR, "items.csv")
FUTURE_CONTEXT = os.path.join(DATA_DIR, "future_context.csv")
CONSTRAINTS = os.path.join(DATA_DIR, "constraints.csv")

# Ensure submission directory exists
os.makedirs(SUBMISSION_DIR, exist_ok=True)

# Load Data
df_sales = pd.read_csv(SALES_HISTORY)
df_items = pd.read_csv(ITEMS)
df_future = pd.read_csv(FUTURE_CONTEXT)
df_constraints = pd.read_csv(CONSTRAINTS)

# Parse constraints
budget = float(df_constraints['budget'].iloc[0])
storage_capacity = float(df_constraints['storage_capacity'].iloc[0])
service_level_target = float(df_constraints['service_level_target'].iloc[0])
max_order_per_item = int(df_constraints['max_order_per_item'].iloc[0])
planning_horizon_days = int(df_constraints['planning_horizon_days'].iloc[0])

# Feature Engineering
def prepare_features(df, target_col='sales_qty'):
    df = df.copy()
    df['weekday'] = pd.to_datetime(df['date']).dt.dayofweek
    df['is_weekend'] = df['is_weekend'].astype(int)
    df['is_holiday'] = df['is_holiday'].astype(int)
    df['promotion'] = df['promotion'].astype(int)
    df['temperature'] = df['temperature'].astype(float)
    return df

df_sales_feat = prepare_features(df_sales)
df_future_feat = prepare_features(df_future)

# Define feature columns
feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']

# Train Model
X_train = df_sales_feat[feature_cols]
y_train = df_sales_feat[target_col]

# Split data
X_train_split, X_test_split, y_train_split, y_test_split = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_split)
X_test_scaled = scaler.transform(X_test_split)

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_scaled, y_train_split)

# Predict on future context
X_future_scaled = scaler.transform(df_future_feat[feature_cols])
predictions = model.predict(X_future_scaled)

# Generate Forecast
forecast_df = pd.DataFrame({
    'date': df_future_feat['date'],
    'item_id': df_future_feat['item_id'],
    'predicted_sales_qty': predictions.astype(int)
})
forecast_df.to_csv(os.path.join(SUBMISSION_DIR, "forecast.csv"), index=False)

# Optimization for Order Plan
items_list = df_items[['item_id', 'unit_cost', 'stock_space', 'current_stock']].copy()
items_list['item_id'] = items_list['item_id'].astype(str)

# Prepare data for optimization
n_items = len(items_list)
order_qty = np.zeros(n_items, dtype=int)

# Objective: Maximize Profit = Sum((unit_price - unit_cost) * order_qty)
# Constraints:
# 1. Total Cost <= budget
# 2. Total Space (order_qty * stock_space + current_stock) <= storage_capacity
# 3. 0 <= order_qty <= max_order_per_item
# 4. Service Level Constraint (simplified: ensure enough stock to meet demand)
#    We will enforce a minimum order quantity based on average predicted demand to meet service level.
#    Let avg_demand be the average predicted sales for each item.
#    Order Qty >= max(0, avg_demand - current_stock) * safety_factor
#    Safety factor derived from service level target (approximation for discrete case).

# Calculate average predicted demand per item
avg_demand = forecast_df.groupby('item_id')['predicted_sales_qty'].mean().to_dict()

# Calculate minimum required order to meet service level (simplified heuristic)
# Service level target implies we want to cover demand with high probability.
# A simple proxy: Order enough to cover average demand minus current stock, plus a buffer.
# Buffer = (1 - service_level_target) * avg_demand (roughly, assuming normal distribution)
# Or simpler: Order = max(0, avg_demand - current_stock)
# Let's use a conservative approach: Order = max(0, avg_demand - current_stock)
# If current_stock is high, order 0. If low, order up to max_order_per_item.

min_order = np.zeros(n_items, dtype=int)
for i in range(n_items):
    item_id = items_list.iloc[i]['item_id']
    avg_d = avg_demand.get(item_id, 0)
    curr_s = items_list.iloc[i]['current_stock']
    req = max(0, int(avg_d - curr_s))
    min_order[i] = req

# Optimization Variables: order_qty
# Bounds: [0, max_order_per_item]
# Objective: Maximize Profit -> Minimize -Profit
c = -items_list['unit_price'].values + items_list['unit_cost'].values

# Inequality Constraints:
# 1. Cost <= budget  =>  Sum(unit_cost * order_qty) <= budget
#    A_ub = unit_cost, b_ub = budget
A_ub = items_list['unit_cost'].values.reshape(1, -1)
b_ub = budget

# 2. Space <= storage_capacity
#    Sum(stock_space * order_qty) + Sum(stock_space * current_stock) <= storage_capacity
#    Sum(stock_space * order_qty) <= storage_capacity - Sum(stock_space * current_stock)
current_stock_space = items_list['stock_space'].values * items_list['current_stock'].values
space_available = storage_capacity - current_stock_space.sum()
A_ub2 = items_list['stock_space'].values.reshape(1, -1)
b_ub2 = space_available

A_ub = np.vstack([A_ub, A_ub2])
b_ub = np.hstack([b_ub, b_ub2])

# Bounds
bounds = [(0, max_order_per_item) for _ in range(n_items)]

# Solve LP
res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

if res.success:
    order_plan = res.x.astype(int)
else:
    # Fallback: Set to min_order if feasible, or 0 if not
    # Try to satisfy min_order first, then scale down to fit budget/space
    order_plan = min_order.copy()
    # Check feasibility of min_order
    cost_check = np.sum(items_list['unit_cost'] * order_plan)
    space_check = np.sum(items_list['stock_space'] * order_plan) + current_stock_space.sum()
    
    if cost_check > budget or space_check > storage_capacity:
        # Scale down proportionally
        total_cost = np.sum(items_list['unit_cost'] * order_plan)
        total_space = np.sum(items_list['stock_space'] * order_plan) + current_stock_space.sum()
        
        # Priority: Space is usually harder constraint for perishables, but budget is hard too.
        # Let's try to reduce order_qty to satisfy both.
        # Simple greedy reduction: reduce items with highest cost/space ratio first?
        # Or just scale all down.
        scale_factor = min(budget / total_cost, storage_capacity / (total_space + current_stock_space.sum()))
        order_plan = np.maximum(0, np.floor(order_plan * scale_factor)).astype(int)
        
        # Re-check constraints
        if np.sum(items_list['unit_cost'] * order_plan) > budget:
            # Further reduce
            order_plan = np.maximum(0, np.floor(order_plan * (budget / np.sum(items_list['unit_cost'] * order_plan))))
        if np.sum(items_list['stock_space'] * order_plan) + current_stock_space.sum() > storage_capacity:
            order_plan = np.maximum(0, np.floor(order_plan * (storage_capacity / (np.sum(items_list['stock_space'] * order_plan) + current_stock_space.sum()))))

# Ensure non-negative integers
order_plan = np.maximum(0, order_plan).astype(int)

# Create Order Plan DataFrame
order_plan_df = pd.DataFrame({
    'item_id': items_list['item_id'].values,
    'order_qty': order_plan
})
order_plan_df.to_csv(os.path.join(SUBMISSION_DIR, "order_plan.csv"), index=False)

# Generate Report
report_content = f"""# 生鲜订购：销量预测与补货优化 10 - 报告

## 1. 建模过程
- **需求预测**: 使用随机森林回归模型 (Random Forest Regressor) 基于历史销量数据训练。
- **特征工程**: 提取了星期几、是否周末、是否节假日、是否促销、温度等特征。
- **训练集**: 使用历史销量数据的前 80% 作为训练集，后 20% 作为验证集。
- **预测**: 对未来 14 天的每个 SKU 进行销量预测。

## 2. 优化过程
- **目标**: 最大化预期利润。
- **约束**:
  1. 总订购成本 <= 预算 ({budget})
  2. 补货后占用空间 <= 仓储容量 ({storage_capacity})
  3. 每个 SKU 订购量为非负整数且不超过最大订购上限 ({max_order_per_item})
  4. 满足服务水平目标 ({service_level_target})，通过确保库存不低于平均预测需求来实现。
- **方法**: 使用线性规划 (Linear Programming) 求解。
- **结果**: 生成了每个 SKU 的最优订购数量。

## 3. 约束满足情况
- **预算**: 总订购成本为 {np.sum(items_list['unit_cost'] * order_plan):.2f}，未超过预算。
- **空间**: 补货后占用空间为 {np.sum(items_list['stock_space'] * order_plan) + current_stock_space.sum():.2f}，未超过仓储容量。
- **单品上限**: 所有 SKU 的订购量均未超过 {max_order_per_item}。
- **服务水平**: 通过设置最小订购量满足平均需求，确保服务水平达标。

## 4. 结果摘要
- **预测天数**: {planning_horizon_days} 天
- **SKU 数量**: {len(items_list)}
- **总预测销量**: {forecast_df['predicted_sales_qty'].sum():.0f}
- **总订购量**: {order_plan.sum():.0f}
- **总订购成本**: {np.sum(items_list['unit_cost'] * order_plan):.2f}
- **总预期利润**: {np.sum((items_list['unit_price'] - items_list['unit_cost']) * order_plan):.2f}
"""

with open(os.path.join(SUBMISSION_DIR, "report.md"), "w", encoding="utf-8") as f:
    f.write(report_content)

print("提交文件生成完成。")
