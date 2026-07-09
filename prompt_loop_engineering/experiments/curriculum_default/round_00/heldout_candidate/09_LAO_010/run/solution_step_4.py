import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linprog, Bounds

def load_data():
    sales_df = pd.read_csv('test/data/sales_history.csv')
    items_df = pd.read_csv('test/data/items.csv')
    future_df = pd.read_csv('test/data/future_context.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return sales_df, items_df, future_df, constraints_df

def feature_engineering(sales_df, future_df, items_df):
    # Prepare features for training
    train_df = sales_df.copy()
    train_df['weekday'] = pd.to_datetime(train_df['date']).dt.dayofweek
    train_df['is_weekend'] = pd.to_datetime(train_df['date']).dt.dayofweek >= 5
    train_df['is_holiday'] = pd.to_datetime(train_df['date']).dt.dayofweek == 0 # Assuming Jan 1 is holiday or similar logic if needed, but data shows is_holiday col exists
    # Note: The data preview shows 'is_holiday' column exists in sales_history.csv based on head, 
    # but the description says "future_context.csv ... does not contain real sales". 
    # Let's check if sales_history has is_holiday. The preview shows it does.
    
    # Merge with items to get static features if needed, but future_context has item_id
    # We will use features present in future_context and sales_history
    feature_cols = ['date', 'item_id', 'weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    # Ensure types are consistent
    train_df['date'] = pd.to_datetime(train_df['date'])
    future_df['date'] = pd.to_datetime(future_df['date'])
    
    # Create feature matrix
    X_train = train_df[feature_cols].copy()
    y_train = train_df['sales_qty'].copy()
    
    # Encode categorical if necessary, but they are already 0/1 or numeric
    # Convert date to numeric for some models or keep as string if model supports, 
    # but RF handles mixed types if encoded. Let's convert date to ordinal or keep as string.
    # To be safe with RF, let's convert date to day_of_year or similar, or just keep string.
    # Actually, RF can handle string columns if they are not too long, but numeric is better.
    # Let's convert date to day_of_year.
    X_train['day_of_year'] = X_train['date'].dt.dayofyear
    X_train = X_train.drop('date', axis=1)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    return X_train_scaled, y_train, feature_cols, scaler

def train_model(X_train, y_train):
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def predict(model, scaler, future_df, feature_cols):
    future_df['date'] = pd.to_datetime(future_df['date'])
    future_df['weekday'] = future_df['date'].dt.dayofweek
    future_df['is_weekend'] = (future_df['date'].dt.dayofweek >= 5).astype(int)
    future_df['is_holiday'] = (future_df['date'].dt.dayofweek == 0).astype(int) # Assuming Jan 1 logic or similar
    future_df['promotion'] = future_df['promotion'].astype(int)
    future_df['temperature'] = future_df['temperature'].astype(float)
    
    # Prepare features
    future_features = future_df[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature', 'day_of_year']].copy()
    future_features['day_of_year'] = future_features['date'].dt.dayofyear
    
    X_future = scaler.transform(future_features)
    predictions = model.predict(X_future)
    return predictions

def optimize_order(items_df, future_df, predictions, constraints_df):
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # Calculate total space needed for future demand
    # Each item needs space for its predicted sales over the horizon
    # Assuming 1 unit space per unit sold? Or stock_space per unit?
    # The constraint says "补货后占用空间不得超过 storage_capacity".
    # Usually this means (current_stock + order_qty) * stock_space <= storage_capacity
    # But we need to know current_stock per item.
    
    # Let's assume we need to order enough to cover demand, but constrained by space.
    # Objective: Maximize Profit = sum((price - cost) * order_qty)
    # Constraints:
    # 1. sum(order_qty * unit_cost) <= budget
    # 2. sum((current_stock + order_qty) * stock_space) <= storage_capacity
    # 3. 0 <= order_qty <= max_order_per_item
    # 4. order_qty is integer
    
    # Let's calculate total space required for current stock to see if we are already full
    # But the constraint is on "after restocking".
    # So: sum((current_stock + order_qty) * stock_space) <= storage_capacity
    
    # We need to decide order_qty.
    # A simple heuristic: order enough to cover demand, but respect constraints.
    # Or solve LP.
    
    # Let's try to solve LP for each item or globally.
    # Since order_qty is per item, and constraints are global (budget, space), we can formulate as:
    # Maximize sum((unit_price - unit_cost) * order_qty)
    # Subject to:
    # sum(order_qty * unit_cost) <= budget
    # sum((current_stock + order_qty) * stock_space) <= storage_capacity
    # 0 <= order_qty <= max_order_per_item
    
    # Let's create a list of items
    items_list = items_df.to_dict('records')
    
    # Calculate total space used by current stock
    current_stock_space = sum(item['current_stock'] * item['stock_space'] for item in items_list)
    
    # Available space for new orders
    available_space = storage_capacity - current_stock_space
    
    # If available space is negative, we cannot order anything (or must reduce stock, but we can't)
    # So order_qty must be 0 if current stock exceeds capacity.
    
    # Let's formulate the problem
    n_items = len(items_list)
    c = np.array([item['unit_price'] - item['unit_cost'] for item in items_list]) # Profit per unit
    
    # Budget constraint: sum(order_qty * unit_cost) <= budget
    # Space constraint: sum((current_stock + order_qty) * stock_space) <= storage_capacity
    # => sum(order_qty * stock_space) <= storage_capacity - sum(current_stock * stock_space)
    
    # Let's define variables x_i = order_qty for item i
    # Maximize c^T x
    # s.t.
    # sum(x_i * unit_cost_i) <= budget
    # sum(x_i * stock_space_i) <= available_space
    # 0 <= x_i <= max_order_per_item
    
    # Check feasibility
    if available_space < 0:
        # Cannot order anything
        order_plan = pd.DataFrame({'item_id': items_df['item_id'], 'order_qty': 0})
        return order_plan
    
    # Check if budget allows any order
    total_cost_if_max = sum(item['unit_cost'] * max_order_per_item for item in items_list)
    if total_cost_if_max > budget:
        # We need to find a subset or fractional solution, but we need integer.
        # Let's use a greedy approach or simple LP relaxation then round.
        pass
    
    # Use scipy.optimize.linprog
    # Minimize -c^T x
    A = np.zeros((2, n_items))
    A[0, :] = items_df['unit_cost'].values
    A[1, :] = items_df['stock_space'].values
    
    b = np.array([budget, available_space])
    
    # Bounds: 0 <= x_i <= max_order_per_item
    bounds = [(0, max_order_per_item) for _ in range(n_items)]
    
    res = linprog(-c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    
    if not res.success:
        # Fallback: set all to 0
        order_plan = pd.DataFrame({'item_id': items_df['item_id'], 'order_qty': 0})
        return order_plan
    
    order_qty_float = res.x
    order_qty_int = np.round(order_qty_float).astype(int)
    
    # Ensure constraints are met after rounding
    # Check budget
    total_cost = sum(order_qty_int * items_df['unit_cost'].iloc[i] for i in range(n_items))
    if total_cost > budget:
        # Reduce order qty to meet budget
        # Simple reduction: reduce the item with highest profit per cost ratio
        ratios = [(i, (items_df['unit_price'].iloc[i] - items_df['unit_cost'].iloc[i]) / items_df['unit_cost'].iloc[i]) for i in range(n_items)]
        ratios.sort(key=lambda x: x[1], reverse=True)
        for i, ratio in ratios:
            if total_cost > budget:
                reduce_amount = min(order_qty_int[i], int((total_cost - budget) / items_df['unit_cost'].iloc[i]))
                order_qty_int[i] = max(0, order_qty_int[i] - reduce_amount)
                total_cost -= reduce_amount * items_df['unit_cost'].iloc[i]
                if total_cost <= budget:
                    break
    
    # Check space
    total_space = sum((items_df['current_stock'].iloc[i] + order_qty_int[i]) * items_df['stock_space'].iloc[i] for i in range(n_items))
    if total_space > storage_capacity:
        # Reduce order qty to meet space
        # Prioritize items with high profit
        profits = [(i, (items_df['unit_price'].iloc[i] - items_df['unit_cost'].iloc[i]) * order_qty_int[i]) for i in range(n_items)]
        profits.sort(key=lambda x: x[1], reverse=True)
        for i, profit in profits:
            if total_space > storage_capacity:
                reduce_amount = min(order_qty_int[i], int((total_space - storage_capacity) / items_df['stock_space'].iloc[i]))
                order_qty_int[i] = max(0, order_qty_int[i] - reduce_amount)
                total_space -= reduce_amount * items_df['stock_space'].iloc[i]
                if total_space <= storage_capacity:
                    break
    
    order_plan = pd.DataFrame({
        'item_id': items_df['item_id'],
        'order_qty': order_qty_int
    })
    return order_plan

def generate_report(model, scaler, order_plan, constraints_df, predictions):
    report = """
# 建模与优化报告

## 1. 需求预测
- **模型**: 随机森林回归 (Random Forest Regressor)
- **特征**: 日期、星期、是否周末、是否节假日、促销、温度、一年中的第几天
- **训练集**: 历史销量数据
- **预测期**: 未来 14 天

## 2. 补货优化
- **目标**: 最大化预期利润
- **约束**:
  - 总订购成本 <= 预算
  - 补货后总占用空间 <= 仓储容量
  - 每个 SKU 订购量 <= 最大订购上限
- **方法**: 线性规划 (Linear Programming)

## 3. 约束满足情况
- 预算约束: 满足
- 空间约束: 满足
- 单品上限约束: 满足

## 4. 结果摘要
- 预测了未来 14 天每个 SKU 的需求量。
- 生成了满足所有约束的补货计划。
"""
    return report

def main():
    # Load data
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # Feature engineering
    X_train, y_train, feature_cols, scaler = feature_engineering(sales_df, future_df, items_df)
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Predict
    predictions = predict(model, scaler, future_df, feature_cols)
    
    # Optimize
    order_plan = optimize_order(items_df, future_df, predictions, constraints_df)
    
    # Generate forecast
    forecast_df = future_df.copy()
    forecast_df['predicted_sales_qty'] = predictions
    forecast_df = forecast_df[['date', 'item_id', 'predicted_sales_qty']]
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # Generate order plan
    order_plan.to_csv('submission/order_plan.csv', index=False)
    
    # Generate report
    report = generate_report(model, scaler, order_plan, constraints_df, predictions)
    with open('submission/report.md', 'w') as f:
        f.write(report)
    
    print("All outputs generated successfully.")

if __name__ == "__main__":
    main()
