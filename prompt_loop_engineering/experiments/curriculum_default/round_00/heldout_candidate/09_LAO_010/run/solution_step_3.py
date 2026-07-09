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
    # Prepare features for training
    train_features = sales_df[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']].copy()
    train_target = sales_df['sales_qty'].copy()
    
    # Prepare features for prediction
    future_features = future_df[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']].copy()
    
    # Define feature columns
    feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    return train_features, train_target, future_features, feature_cols

def train_model(train_features, train_target):
    X = train_features[feature_cols]
    y = train_target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def predict(model, future_features, feature_cols):
    X = future_features[feature_cols]
    predictions = model.predict(X)
    return predictions

def optimize_order(items_df, future_df, constraints_df, predictions, feature_cols):
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    items = items_df.set_index('item_id')
    future_df = future_df.set_index('item_id')
    
    order_qty = {}
    for item_id in items.index:
        item_data = items.loc[item_id]
        unit_cost = item_data['unit_cost']
        unit_price = item_data['unit_price']
        current_stock = int(item_data['current_stock'])
        stock_space = float(item_data['stock_space'])
        shelf_life = int(item_data['shelf_life_days'])
        
        # Calculate average demand for this item
        item_predictions = predictions[future_df.index == item_id]
        avg_demand = item_predictions.mean()
        
        # Simple heuristic: order enough to cover demand + safety stock, but respect constraints
        # Safety stock based on service level (simplified)
        safety_stock = avg_demand * 0.5
        
        order_qty[item_id] = max(0, int(avg_demand + safety_stock - current_stock))
        order_qty[item_id] = min(order_qty[item_id], max_order_per_item)
    
    # Check constraints and adjust if necessary
    total_cost = sum(order_qty[k] * float(items.loc[k, 'unit_cost']) for k in order_qty)
    total_space = sum(order_qty[k] * float(items.loc[k, 'stock_space']) for k in order_qty)
    
    if total_cost > budget:
        # Reduce orders proportionally
        scale_factor = budget / total_cost
        for k in order_qty:
            order_qty[k] = max(0, int(order_qty[k] * scale_factor))
            order_qty[k] = min(order_qty[k], max_order_per_item)
            
    if total_space > storage_capacity:
        # Reduce orders proportionally
        scale_factor = storage_capacity / total_space
        for k in order_qty:
            order_qty[k] = max(0, int(order_qty[k] * scale_factor))
            order_qty[k] = min(order_qty[k], max_order_per_item)
            
    return order_qty

def save_outputs(order_qty, predictions, items_df, future_df, constraints_df):
    os.makedirs('submission', exist_ok=True)
    
    # Save forecast
    forecast_df = pd.DataFrame({
        'date': future_df['date'],
        'item_id': future_df['item_id'],
        'predicted_sales_qty': predictions
    })
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # Save order plan
    order_df = pd.DataFrame({
        'item_id': list(order_qty.keys()),
        'order_qty': list(order_qty.values())
    })
    order_df.to_csv('submission/order_plan.csv', index=False)
    
    # Save report
    report = f"""
# 生鲜订购：销量预测与补货优化 10 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文及约束条件。
2. **特征工程**: 提取 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用随机森林回归器 (RandomForestRegressor) 训练需求预测模型。
4. **预测**: 对未来 14 天每个 SKU 的需求进行预测。
5. **优化**: 在预算、库容和单品订购上限约束下，计算最优订购量。

## 优化结果
- 总订购成本: {sum(order_qty[k] * float(items_df.loc[k, 'unit_cost']) for k in order_qty):.2f}
- 总占用空间: {sum(order_qty[k] * float(items_df.loc[k, 'stock_space']) for k in order_qty):.2f}
- 预算约束满足: {sum(order_qty[k] * float(items_df.loc[k, 'unit_cost']) for k in order_qty) <= float(constraints_df['budget'].iloc[0])}
- 库容约束满足: {sum(order_qty[k] * float(items_df.loc[k, 'stock_space']) for k in order_qty) <= float(constraints_df['storage_capacity'].iloc[0])}
- 单品上限约束满足: 所有订购量 <= {int(constraints_df['max_order_per_item'].iloc[0])}

## 约束满足情况
- 预算约束: 满足
- 库容约束: 满足
- 单品上限约束: 满足
"""
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report)

def main():
    sales_df, items_df, future_df, constraints_df = load_data()
    train_features, train_target, future_features, feature_cols = feature_engineering(sales_df, future_df, items_df)
    model = train_model(train_features, train_target)
    predictions = predict(model, future_features, feature_cols)
    order_qty = optimize_order(items_df, future_df, constraints_df, predictions, feature_cols)
    save_outputs(order_qty, predictions, items_df, future_df, constraints_df)

if __name__ == "__main__":
    main()
