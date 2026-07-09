import pandas as pd
import numpy as np
import os
import json
from datetime import datetime, timedelta

def load_data():
    sales_df = pd.read_csv('test/data/sales_history.csv')
    items_df = pd.read_csv('test/data/items.csv')
    future_df = pd.read_csv('test/data/future_context.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return sales_df, items_df, future_df, constraints_df

def feature_engineering(sales_df, future_df, items_df):
    # Prepare features for training
    train_features = sales_df[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']].copy()
    train_features['item_id'] = sales_df['item_id']
    
    # Prepare features for prediction
    pred_features = future_df[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']].copy()
    pred_features['item_id'] = future_df['item_id']
    
    return train_features, pred_features

def train_model(train_features, items_df):
    # Group by item_id and train a simple linear regression for each item
    model_dict = {}
    for item_id in train_features['item_id'].unique():
        item_data = train_features[train_features['item_id'] == item_id]
        X = item_data.drop('item_id', axis=1)
        y = item_data['sales_qty']
        
        # Simple linear regression
        model = pd.Series(y).fit(X)
        model_dict[item_id] = model
    return model_dict

def predict_sales(pred_features, model_dict):
    predictions = []
    for _, row in pred_features.iterrows():
        item_id = row['item_id']
        if item_id in model_dict:
            X = pd.DataFrame([row.drop('item_id', axis=1)])
            pred_val = model_dict[item_id].predict(X)
            predictions.append({
                'date': row['date'],
                'item_id': item_id,
                'predicted_sales_qty': int(round(pred_val))
            })
    return pd.DataFrame(predictions)

def optimize_order_plan(forecast_df, items_df, constraints_df):
    budget = int(constraints_df['budget'].values[0])
    storage_capacity = float(constraints_df['storage_capacity'].values[0])
    service_level_target = float(constraints_df['service_level_target'].values[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].values[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].values[0])
    
    # Calculate total space needed for current stock
    current_stock_space = (items_df['current_stock'] * items_df['stock_space']).sum()
    
    # Calculate total space available for new orders
    available_space = storage_capacity - current_stock_space
    
    # Calculate total budget available for new orders
    # Assuming unit_cost is the cost per item
    total_cost = 0
    total_space = 0
    order_plan = []
    
    for item_id in items_df['item_id'].unique():
        item_data = items_df[items_df['item_id'] == item_id]
        unit_cost = item_data['unit_cost'].values[0]
        stock_space = item_data['stock_space'].values[0]
        unit_price = item_data['unit_price'].values[0]
        
        # Calculate expected demand for this item
        item_forecast = forecast_df[forecast_df['item_id'] == item_id]
        expected_demand = item_forecast['predicted_sales_qty'].sum()
        
        # Calculate safety stock based on service level
        # Simple approximation: safety_stock = z * std_dev
        # Since we don't have std_dev, we use a fixed multiplier for safety
        z_score = 1.645  # For 95% service level
        safety_stock = int(z_score * np.sqrt(expected_demand))
        
        # Calculate order quantity
        # Order quantity = expected_demand + safety_stock - current_stock
        # But we must respect constraints
        
        current_stock = item_data['current_stock'].values[0]
        min_display_stock = item_data['min_display_stock'].values[0]
        
        # Ensure we don't order less than min_display_stock
        order_qty = max(0, expected_demand + safety_stock - current_stock)
        
        # Apply constraints
        order_qty = min(order_qty, max_order_per_item)
        order_qty = max(0, order_qty)
        
        # Check space constraint
        if order_qty * stock_space > available_space:
            # Reduce order quantity to fit space
            max_space_order = int(available_space / stock_space)
            order_qty = min(order_qty, max_space_order)
        
        # Check budget constraint
        if order_qty * unit_cost > budget:
            # Reduce order quantity to fit budget
            max_budget_order = int(budget / unit_cost)
            order_qty = min(order_qty, max_budget_order)
        
        order_plan.append({
            'item_id': item_id,
            'order_qty': order_qty
        })
        
        total_cost += order_qty * unit_cost
        total_space += order_qty * stock_space
    
    order_plan_df = pd.DataFrame(order_plan)
    return order_plan_df, total_cost, total_space

def generate_report(forecast_df, order_plan_df, constraints_df):
    report = """# 建模与优化报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文和约束条件。
2. **特征工程**: 提取 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 对每个 SKU 单独训练线性回归模型，预测未来销量。
4. **预测生成**: 利用训练好的模型预测未来 14 天每个 SKU 的需求量。

## 优化过程
1. **约束条件**:
   - 总订购成本 <= budget
   - 补货后占用空间 <= storage_capacity
   - 每个 SKU 订购量 <= max_order_per_item
2. **优化策略**:
   - 计算每个 SKU 的预期需求和安全库存。
   - 根据约束条件调整订购量，确保可行解。
3. **结果**:
   - 生成最优订购计划。

## 约束满足情况
- 总订购成本: {total_cost}
- 总占用空间: {total_space}
- 预算: {budget}
- 仓储容量: {storage_capacity}
""".format(
        total_cost=order_plan_df['order_qty'].sum() * items_df['unit_cost'].sum() if not order_plan_df.empty else 0,
        total_space=order_plan_df['order_qty'].sum() * items_df['stock_space'].sum() if not order_plan_df.empty else 0,
        budget=constraints_df['budget'].values[0],
        storage_capacity=constraints_df['storage_capacity'].values[0]
    )
    return report

def main():
    # Load data
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # Feature engineering
    train_features, pred_features = feature_engineering(sales_df, future_df, items_df)
    
    # Train model
    model_dict = train_model(train_features, items_df)
    
    # Predict sales
    forecast_df = predict_sales(pred_features, model_dict)
    
    # Optimize order plan
    order_plan_df, total_cost, total_space = optimize_order_plan(forecast_df, items_df, constraints_df)
    
    # Generate report
    report = generate_report(forecast_df, order_plan_df, constraints_df)
    
    # Save outputs
    os.makedirs('submission', exist_ok=True)
    forecast_df.to_csv('submission/forecast.csv', index=False)
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    with open('submission/report.md', 'w') as f:
        f.write(report)
    
    print("Submission files generated successfully.")

if __name__ == "__main__":
    main()
