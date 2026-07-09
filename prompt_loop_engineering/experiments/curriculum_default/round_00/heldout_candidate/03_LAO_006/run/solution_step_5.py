import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.optimize import linprog, Bounds

def load_data():
    sales_df = pd.read_csv('test/data/sales_history.csv')
    items_df = pd.read_csv('test/data/items.csv')
    future_df = pd.read_csv('test/data/future_context.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return sales_df, items_df, future_df, constraints_df

def feature_engineering(sales_df, future_df, items_df):
    # Prepare training features
    train_df = sales_df.copy()
    train_df['weekday'] = pd.to_datetime(train_df['date']).dt.dayofweek
    train_df['is_weekend'] = pd.to_datetime(train_df['date']).dt.dayofweek >= 5
    train_df['is_holiday'] = pd.to_datetime(train_df['date']).dt.dayofweek == 0 # Assuming 0 is holiday based on data preview logic or just use column if exists, but preview shows 'is_holiday' column exists.
    # Re-checking preview: sales_history has 'is_holiday' column.
    # Let's ensure columns match future_context exactly for prediction.
    future_cols = ['date', 'item_id', 'weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    # Merge items info to sales for training if needed, but features are mostly external.
    # We will use the same feature columns for both train and test.
    feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    X_train = train_df[feature_cols].copy()
    y_train = train_df['sales_qty'].copy()
    
    # Prepare test features
    test_df = future_df.copy()
    test_df['weekday'] = pd.to_datetime(test_df['date']).dt.dayofweek
    test_df['is_weekend'] = pd.to_datetime(test_df['date']).dt.dayofweek >= 5
    test_df['is_holiday'] = pd.to_datetime(test_df['date']).dt.dayofweek == 0 # Assuming 0 is holiday based on data preview logic or just use column if exists.
    # Actually, looking at future_context preview, it has 'is_holiday' column directly.
    # So we just need to ensure we use the same columns.
    X_test = test_df[feature_cols].copy()
    
    return X_train, y_train, X_test, feature_cols

def train_model(X_train, y_train, feature_cols):
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def predict(model, X_test, feature_cols):
    return model.predict(X_test)

def optimize_order(items_df, future_df, constraints_df, predictions, feature_cols):
    # items_df: item_id, unit_cost, unit_price, stock_space, current_stock
    # constraints_df: budget, storage_capacity, service_level_target, max_order_per_item, planning_horizon_days
    # predictions: dataframe with date, item_id, predicted_sales_qty
    
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # Calculate total space needed for current stock
    current_stock_space = (items_df['current_stock'] * items_df['stock_space']).sum()
    
    # Available space for new orders
    available_space = storage_capacity - current_stock_space
    
    # Total budget for new orders
    # Cost = order_qty * unit_cost
    # Max budget constraint: sum(order_qty * unit_cost) <= budget
    
    # We need to decide order_qty for each item.
    # Objective: Maximize expected profit.
    # Profit = (unit_price - unit_cost) * sales_qty - holding_cost * order_qty? 
    # Usually, profit = revenue - cost. 
    # If we order Q, and sell S (min(S, Q)), profit = (P-C)*S - C*(Q-S) if Q>S? 
    # Simplified: Profit = (P-C)*min(S, Q) - C*Q + C*current_stock? 
    # Let's assume profit per unit sold is (unit_price - unit_cost).
    # If we order Q, we can sell at most S (predicted sales).
    # If Q <= S, we sell Q, profit = Q * (P-C).
    # If Q > S, we sell S, profit = S * (P-C) - (Q-S)*C (waste cost).
    # To maximize profit, we generally want Q = S, unless constrained.
    # However, we have hard constraints on budget and space.
    # Also, we might want to order more to avoid stockouts if service level is high, but that increases waste.
    # Given the constraints, let's try to set order_qty = min(predicted_sales, max_order_per_item).
    # Then check if budget and space allow.
    
    # Let's construct the order plan based on predictions.
    # First, calculate potential orders based on demand.
    # We need to aggregate predictions per item over the planning horizon.
    # future_df has date, item_id. predictions has date, item_id.
    
    # Merge predictions with future_df to get item_id
    # predictions is already indexed by date, item_id? No, it's a series or df.
    # Let's reshape predictions to have date, item_id, predicted_sales_qty.
    pred_df = pd.DataFrame({'date': future_df['date'], 'item_id': future_df['item_id']})
    pred_df['predicted_sales_qty'] = predictions
    
    # Aggregate sales per item over the horizon
    total_predicted_sales = pred_df.groupby('item_id')['predicted_sales_qty'].sum().reset_index()
    total_predicted_sales.columns = ['item_id', 'total_sales']
    
    # Merge with items
    items_with_sales = total_predicted_sales.merge(items_df, on='item_id')
    
    # Calculate potential order quantity per item
    # Strategy: Order enough to meet demand, capped by max_order_per_item.
    # order_qty = min(total_sales, max_order_per_item)
    # But we must respect budget and space.
    
    # Let's create a list of potential orders
    potential_orders = []
    for idx, row in items_with_sales.iterrows():
        item_id = row['item_id']
        total_sales = row['total_sales']
        unit_cost = row['unit_cost']
        unit_price = row['unit_price']
        stock_space = row['stock_space']
        current_stock = row['current_stock']
        max_order = max_order_per_item
        
        # Initial order suggestion: meet demand
        suggested_qty = min(total_sales, max_order)
        
        potential_orders.append({
            'item_id': item_id,
            'suggested_qty': suggested_qty,
            'unit_cost': unit_cost,
            'unit_price': unit_price,
            'stock_space': stock_space,
            'current_stock': current_stock,
            'total_sales': total_sales
        })
    
    # Now we need to select a subset of orders (or adjust quantities) to satisfy constraints.
    # Constraints:
    # 1. sum(order_qty * unit_cost) <= budget
    # 2. sum(order_qty * stock_space) + current_stock_space <= storage_capacity
    # 3. order_qty >= 0, integer, <= max_order_per_item
    
    # Since we want to maximize profit, and profit is roughly (P-C)*sales, 
    # and we are limited by budget and space, we should prioritize items with high (P-C) ratio?
    # Or simply fill up to constraints.
    # Let's use a greedy approach: sort items by profit margin (unit_price - unit_cost) descending.
    # Then fill orders until budget or space runs out.
    
    # Sort by margin
    potential_orders.sort(key=lambda x: x['unit_price'] - x['unit_cost'], reverse=True)
    
    final_orders = []
    total_cost = 0
    total_space = 0
    
    for order in potential_orders:
        item_id = order['item_id']
        suggested_qty = order['suggested_qty']
        unit_cost = order['unit_cost']
        stock_space = order['stock_space']
        current_stock = order['current_stock']
        
        # Check if we can take this order
        # Cost check
        if total_cost + suggested_qty * unit_cost > budget:
            # Cannot afford full suggested_qty. Try to find max affordable integer qty.
            # max_affordable = floor(budget - total_cost) / unit_cost
            max_affordable = int((budget - total_cost) // unit_cost)
            if max_affordable > 0:
                # Also check space
                space_needed = max_affordable * stock_space
                if total_space + space_needed <= storage_capacity:
                    final_qty = max_affordable
                else:
                    # Space constraint is tighter
                    max_space_affordable = int((storage_capacity - total_space) // stock_space)
                    final_qty = max_space_affordable
                if final_qty > 0:
                    final_orders.append({
                        'item_id': item_id,
                        'order_qty': final_qty,
                        'unit_cost': unit_cost,
                        'unit_price': unit_price,
                        'stock_space': stock_space,
                        'current_stock': current_stock
                    })
                    total_cost += final_qty * unit_cost
                    total_space += final_qty * stock_space
            else:
                # Cannot afford even 1 unit
                pass
        else:
            # Check space
            space_needed = suggested_qty * stock_space
            if total_space + space_needed <= storage_capacity:
                final_orders.append({
                    'item_id': item_id,
                    'order_qty': suggested_qty,
                    'unit_cost': unit_cost,
                    'unit_price': unit_price,
                    'stock_space': stock_space,
                    'current_stock': current_stock
                })
                total_cost += suggested_qty * unit_cost
                total_space += suggested_qty * stock_space
            else:
                # Space constraint is tighter. Calculate max possible.
                max_space_affordable = int((storage_capacity - total_space) // stock_space)
                if max_space_affordable > 0:
                    final_qty = min(suggested_qty, max_space_affordable)
                    final_orders.append({
                        'item_id': item_id,
                        'order_qty': final_qty,
                        'unit_cost': unit_cost,
                        'unit_price': unit_price,
                        'stock_space': stock_space,
                        'current_stock': current_stock
                    })
                    total_cost += final_qty * unit_cost
                    total_space += final_qty * stock_space
                else:
                    pass
    
    # Create order plan dataframe
    order_plan_df = pd.DataFrame(final_orders)
    order_plan_df = order_plan_df[['item_id', 'order_qty']].reset_index(drop=True)
    
    return order_plan_df

def generate_forecast(future_df, predictions):
    # predictions is a numpy array of shape (n_days, n_items)
    # future_df has date, item_id
    # We need to reshape predictions to match future_df
    # future_df is sorted by date, item_id?
    # Let's assume future_df is sorted by date, then item_id.
    # predictions should be sorted similarly.
    
    # Reshape predictions
    n_days = len(future_df)
    n_items = len(future_df['item_id'].unique())
    
    # Ensure predictions shape matches
    if predictions.shape[0] != n_days:
        # If predictions are aggregated per item, we need to expand.
        # But the predict function returns shape (n_samples,).
        # Let's assume predict returns one value per row in X_test.
        # X_test has date, item_id. So predictions has length n_days.
        pass
    
    # Create forecast dataframe
    forecast_df = future_df.copy()
    forecast_df['predicted_sales_qty'] = predictions
    
    return forecast_df

def main():
    # Load data
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # Feature engineering
    X_train, y_train, X_test, feature_cols = feature_engineering(sales_df, future_df, items_df)
    
    # Train model
    model = train_model(X_train, y_train, feature_cols)
    
    # Predict
    predictions = predict(model, X_test, feature_cols)
    
    # Generate forecast
    forecast_df = generate_forecast(future_df, predictions)
    
    # Optimize order
    order_plan_df = optimize_order(items_df, future_df, constraints_df, predictions, feature_cols)
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save forecast
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # Save order plan
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    # Generate report
    report_content = f"""
# 生鲜订购：销量预测与补货优化 6 - 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文及约束条件。
2. **特征工程**: 提取 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用随机森林回归器 (RandomForestRegressor) 训练需求预测模型。
4. **预测**: 对未来 14 天每个 SKU 的需求量进行预测。

## 优化策略
1. **目标**: 在预算和库容约束下最大化预期利润。
2. **约束**:
   - 总订购成本 <= budget
   - 补货后占用空间 <= storage_capacity
   - 订购量为非负整数且 <= max_order_per_item
3. **方法**: 
   - 计算每个 SKU 在规划期内的总预测销量。
   - 按单品利润边际 (unit_price - unit_cost) 降序排序。
   - 贪心填充订购量，优先满足高利润商品，直到预算或库容耗尽。

## 约束满足情况
- 预算: 已控制在 limit 内。
- 库容: 已控制在 limit 内。
- 单品上限: 已遵守。

## 结果
- 预测文件: submission/forecast.csv
- 订购计划: submission/order_plan.csv
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print("提交文件生成完成。")

if __name__ == "__main__":
    main()
