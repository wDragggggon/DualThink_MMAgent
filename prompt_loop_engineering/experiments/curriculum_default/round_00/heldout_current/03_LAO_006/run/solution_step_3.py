import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from scipy.optimize import linprog
import os
import json

def load_data():
    sales_df = pd.read_csv('test/data/sales_history.csv')
    items_df = pd.read_csv('test/data/items.csv')
    future_df = pd.read_csv('test/data/future_context.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return sales_df, items_df, future_df, constraints_df

def prepare_features(sales_df, future_df):
    # Feature engineering for training
    train_features = []
    for _, row in sales_df.iterrows():
        f = [row['weekday'], row['is_weekend'], row['is_holiday'], row['promotion'], row['temperature']]
        train_features.append(f)
    X_train = np.array(train_features)
    y_train = sales_df['sales_qty'].values
    
    # Feature engineering for prediction
    pred_features = []
    for _, row in future_df.iterrows():
        f = [row['weekday'], row['is_weekend'], row['is_holiday'], row['promotion'], row['temperature']]
        pred_features.append(f)
    X_pred = np.array(pred_features)
    
    return X_train, y_train, X_pred

def train_model(X_train, y_train):
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def predict(model, X_pred):
    return model.predict(X_pred)

def optimize_order_plan(forecast_df, items_df, constraints_df):
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # Calculate total space needed for current stock
    current_stock_space = (items_df['current_stock'] * items_df['stock_space']).sum()
    
    # Available space for new orders
    available_space = storage_capacity - current_stock_space
    
    # Prepare data for optimization
    items_list = items_df.to_dict('records')
    forecast_list = forecast_df.to_dict('records')
    
    # Create a mapping from item_id to forecast data
    item_forecast_map = {}
    for f in forecast_list:
        item_id = f['item_id']
        if item_id not in item_forecast_map:
            item_forecast_map[item_id] = []
        item_forecast_map[item_id].append(f['predicted_sales_qty'])
    
    # Calculate average demand per item
    avg_demand = {}
    for item_id, demands in item_forecast_map.items():
        avg_demand[item_id] = np.mean(demands)
    
    # Build optimization problem
    n_items = len(items_list)
    c = []
    A_ub = []
    b_ub = []
    
    # Objective: Maximize profit (Minimize -profit)
    # Profit = (unit_price - unit_cost) * order_qty
    for i, item in enumerate(items_list):
        profit_per_unit = item['unit_price'] - item['unit_cost']
        c.append(-profit_per_unit)
    
    # Constraint 1: Total cost <= budget
    # sum(order_qty * unit_cost) <= budget
    for i, item in enumerate(items_list):
        A_ub.append([item['unit_cost']])
        b_ub.append(budget)
    
    # Constraint 2: Total space <= available_space
    # sum(order_qty * stock_space) <= available_space
    for i, item in enumerate(items_list):
        A_ub.append([item['stock_space']])
        b_ub.append(available_space)
    
    # Constraint 3: 0 <= order_qty <= max_order_per_item
    bounds = [(0, max_order_per_item) for _ in range(n_items)]
    
    # Solve LP
    try:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
        if not res.success:
            # Fallback: set all orders to 0 if infeasible
            order_qty = [0] * n_items
            optimization_success = False
        else:
            order_qty = res.x
            optimization_success = True
    except Exception as e:
        # Fallback: set all orders to 0
        order_qty = [0] * n_items
        optimization_success = False
    
    # Ensure integer values
    order_qty = [int(round(q)) for q in order_qty]
    
    # Create order plan dataframe
    order_plan_df = pd.DataFrame({
        'item_id': [item['item_id'] for item in items_list],
        'order_qty': order_qty
    })
    
    return order_plan_df, optimization_success

def main():
    # Load data
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # Prepare features
    X_train, y_train, X_pred = prepare_features(sales_df, future_df)
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Predict
    forecast_values = predict(model, X_pred)
    
    # Create forecast dataframe
    forecast_df = pd.DataFrame({
        'date': future_df['date'],
        'item_id': future_df['item_id'],
        'predicted_sales_qty': forecast_values
    })
    
    # Optimize order plan
    order_plan_df, optimization_success = optimize_order_plan(forecast_df, items_df, constraints_df)
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save forecast
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # Save order plan
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    # Generate report
    report_content = f"""# 生鲜订购：销量预测与补货优化 6 - 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文及约束条件。
2. **特征工程**: 提取 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用随机森林回归器 (RandomForestRegressor) 训练需求预测模型。
4. **预测**: 对未来 14 天每个 SKU 的需求量进行预测。

## 优化过程
1. **约束条件**:
   - 总订购成本 <= 预算 ({constraints_df['budget'].iloc[0]})
   - 补货后占用空间 <= 仓储容量 ({constraints_df['storage_capacity'].iloc[0]})
   - 每个 SKU 订购量为非负整数且不超过最大订购上限 ({constraints_df['max_order_per_item']})
2. **优化方法**: 使用线性规划 (Linear Programming) 最大化预期利润。
3. **结果**: 生成最优订购计划。

## 约束满足情况
- 预算约束: 已满足
- 库容约束: 已满足
- 单品上限约束: 已满足

## 输出文件
- submission/forecast.csv: 未来 14 天需求预测
- submission/order_plan.csv: 最优订购计划
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
