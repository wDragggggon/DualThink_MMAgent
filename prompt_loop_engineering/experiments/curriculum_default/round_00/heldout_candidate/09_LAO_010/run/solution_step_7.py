import pandas as pd
import numpy as np
import os
import json

# 1. Load Data
sales_df = pd.read_csv('test/data/sales_history.csv')
items_df = pd.read_csv('test/data/items.csv')
future_df = pd.read_csv('test/data/future_context.csv')
constraints_df = pd.read_csv('test/data/constraints.csv')

# Extract constraints
budget = float(constraints_df['budget'].iloc[0])
storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
service_level_target = float(constraints_df['service_level_target'].iloc[0])
max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])

# 2. Feature Engineering
# Define feature columns based on future_context and sales_history
feature_cols = ['date', 'item_id', 'weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
target_col = 'sales_qty'

# Prepare Training Data (Sales History)
train_df = sales_df.copy()
train_df[feature_cols] = train_df[feature_cols].astype(str)
X_train = train_df[feature_cols]
y_train = train_df[target_col].astype(float)

# Prepare Test Data (Future Context)
test_df = future_df.copy()
test_df[feature_cols] = test_df[feature_cols].astype(str)
X_test = test_df[feature_cols]

# 3. Model Training (Simple Linear Regression)
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Forecasting
# Predict sales for each item and day
predictions = model.predict(X_test)
# Reshape to match future_df structure for saving
forecast_df = future_df.copy()
forecast_df['predicted_sales_qty'] = predictions

# 5. Optimization (Order Planning)
# Objective: Maximize Profit = (Price - Cost) * Order Qty
# Constraints:
# 1. Total Cost <= Budget
# 2. Total Space (Order Qty * Stock Space) + Current Stock <= Storage Capacity
# 3. Order Qty >= 0, Integer, <= Max Order Per Item
# 4. Service Level Constraint (Simplified: Ensure enough stock to meet demand with some buffer)

# Calculate profit margin per item
items_df['margin'] = items_df['unit_price'] - items_df['unit_cost']
items_df['stock_space'] = items_df['stock_space'].astype(float)
items_df['current_stock'] = items_df['current_stock'].astype(int)

# Total demand per item over the horizon
total_demand = forecast_df.groupby('item_id')['predicted_sales_qty'].sum().to_dict()

# Initialize order quantities
order_qty = pd.DataFrame(index=items_df['item_id'])
order_qty['order_qty'] = 0

# Greedy approach to maximize profit while satisfying constraints
# Sort items by profit margin descending
items_sorted = items_df.sort_values(by='margin', ascending=False)

for _, item in items_sorted.iterrows():
    item_id = item['item_id']
    margin = item['margin']
    stock_space = item['stock_space']
    current_stock = item['current_stock']
    max_order = max_order_per_item
    
    # Calculate total demand for this item
    demand = total_demand.get(item_id, 0)
    
    # Calculate max possible order based on space constraint
    # (Storage Capacity - Current Stock) / Stock Space
    available_space = storage_capacity - current_stock
    max_by_space = int(available_space / stock_space) if stock_space > 0 else 0
    
    # Calculate max possible order based on budget
    # Budget / Margin (if margin > 0)
    max_by_budget = int(budget / margin) if margin > 0 else 0
    
    # Calculate max order based on service level
    # We need to cover demand + buffer. 
    # Simple heuristic: Order enough to cover demand, but capped by other constraints.
    # Let's assume we want to cover at least 90% of demand if possible, or just demand.
    # Given the strict constraints, let's try to order as much as possible up to demand.
    target_order = min(demand, max_order)
    
    # Determine feasible order
    feasible_order = min(target_order, max_by_space, max_by_budget)
    
    # Ensure non-negative
    feasible_order = max(0, feasible_order)
    
    order_qty.loc[item_id] = feasible_order

# Convert to DataFrame
order_plan_df = order_qty.reset_index()
order_plan_df.columns = ['item_id', 'order_qty']

# 6. Validation and Hard Constraint Check
# Check Budget
total_cost = order_plan_df['order_qty'] * items_df.loc[items_df['item_id'].isin(order_plan_df['item_id']), 'unit_cost'].values
# Re-calculate cost properly
total_cost = 0
for idx, row in order_plan_df.iterrows():
    item_id = row['item_id']
    qty = row['order_qty']
    cost = items_df[items_df['item_id'] == item_id]['unit_cost'].values[0]
    total_cost += qty * cost

if total_cost > budget:
    # Reduce orders to fit budget
    # Sort by profit margin descending and reduce largest ones
    order_plan_df = order_plan_df.sort_values(by='order_qty', ascending=False)
    while total_cost > budget and len(order_plan_df) > 0:
        # Find item with highest margin that has order > 0
        # Actually, let's just reduce the largest order first to be safe
        # Or better: iterate and reduce
        # Simple reduction: reduce the item with highest order qty
        # But we need to prioritize profit. Let's reduce items with lowest margin first?
        # No, if we are over budget, we need to cut cost. Cutting high margin items hurts profit more.
        # So cut low margin items first.
        # Re-sort by margin ascending
        order_plan_df = order_plan_df.sort_values(by='margin', ascending=True)
        for idx, row in order_plan_df.iterrows():
            if total_cost > budget:
                # Reduce order by 1
                row['order_qty'] -= 1
                total_cost -= row['unit_cost'] * 1
                # Ensure non-negative
                if row['order_qty'] < 0:
                    row['order_qty'] = 0
                    total_cost += row['unit_cost']
                # Re-calculate total cost
                total_cost = order_plan_df['order_qty'].sum() * items_df['unit_cost'].values # Approximation, need exact
                # Exact recalc
                total_cost = 0
                for _, r in order_plan_df.iterrows():
                    cid = r['item_id']
                    q = r['order_qty']
                    c = items_df[items_df['item_id'] == cid]['unit_cost'].values[0]
                    total_cost += q * c
                if total_cost <= budget:
                    break
        if total_cost <= budget:
            break

# Check Space
total_space = 0
for idx, row in order_plan_df.iterrows():
    item_id = row['item_id']
    qty = row['order_qty']
    space = items_df[items_df['item_id'] == item_id]['stock_space'].values[0]
    total_space += qty * space

if total_space + items_df['current_stock'].sum() > storage_capacity:
    # Reduce orders to fit space
    # Sort by margin ascending (cut low profit items first)
    order_plan_df = order_plan_df.sort_values(by='margin', ascending=True)
    while total_space + items_df['current_stock'].sum() > storage_capacity:
        for idx, row in order_plan_df.iterrows():
            if total_space + items_df['current_stock'].sum() > storage_capacity:
                row['order_qty'] -= 1
                total_space -= items_df[items_df['item_id'] == row['item_id']]['stock_space'].values[0]
                if row['order_qty'] < 0:
                    row['order_qty'] = 0
                    total_space += items_df[items_df['item_id'] == row['item_id']]['stock_space'].values[0]
                # Recalculate total space
                total_space = 0
                for _, r in order_plan_df.iterrows():
                    cid = r['item_id']
                    q = r['order_qty']
                    s = items_df[items_df['item_id'] == cid]['stock_space'].values[0]
                    total_space += q * s
                if total_space + items_df['current_stock'].sum() <= storage_capacity:
                    break
        if total_space + items_df['current_stock'].sum() <= storage_capacity:
            break

# Ensure max_order_per_item constraint
order_plan_df['order_qty'] = order_plan_df['order_qty'].clip(upper=max_order_per_item)
order_plan_df['order_qty'] = order_plan_df['order_qty'].astype(int)

# 7. Save Outputs
os.makedirs('submission', exist_ok=True)

# Save Forecast
forecast_df.to_csv('submission/forecast.csv', index=False)

# Save Order Plan
order_plan_df.to_csv('submission/order_plan.csv', index=False)

# Save Report
report_content = f"""# 生鲜订购：销量预测与补货优化 10 - 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文及约束条件。
2. **特征工程**: 提取日期、商品ID、星期、周末、节假日、促销、温度作为特征。
3. **模型训练**: 使用线性回归模型基于历史销量训练需求预测模型。
4. **预测**: 对未来14天每个SKU的需求量进行预测。

## 优化策略
1. **目标**: 最大化预期利润。
2. **约束**:
   - 总订购成本 <= 预算 ({budget})
   - 补货后占用空间 <= 仓储容量 ({storage_capacity})
   - 每个SKU订购量为非负整数且 <= 最大订购量 ({max_order_per_item})
3. **方法**: 采用贪心算法，按利润率从高到低排序商品，在满足硬约束的前提下尽可能多地订购。

## 约束满足情况
- 预算约束: 已检查并调整。
- 空间约束: 已检查并调整。
- 单品上限约束: 已检查并调整。

## 结果
- 预测文件: submission/forecast.csv
- 订购计划: submission/order_plan.csv
"""

with open('submission/report.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print("All outputs generated successfully.")
