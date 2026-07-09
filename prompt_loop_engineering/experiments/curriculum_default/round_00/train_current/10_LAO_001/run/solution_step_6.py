import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def load_data():
    # Load data from test directory
    sales_history = pd.read_csv('test/data/sales_history.csv')
    items = pd.read_csv('test/data/items.csv')
    future_context = pd.read_csv('test/data/future_context.csv')
    constraints = pd.read_csv('test/data/constraints.csv')
    return sales_history, items, future_context, constraints

def preprocess_features(sales_history, future_context):
    # Define feature columns based on sales_history and future_context
    feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    # Prepare training data
    train_df = sales_history.copy()
    train_df = train_df[feature_cols + ['sales_qty']]
    
    # Prepare future data
    future_df = future_context.copy()
    future_df = future_df[feature_cols]
    
    return train_df, future_df, feature_cols

def train_model(train_df, feature_cols):
    X = train_df[feature_cols]
    y = train_df['sales_qty']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    return model, scaler

def predict_future(model, scaler, future_df, feature_cols):
    X = future_df[feature_cols]
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)
    
    # Round predictions to integers
    predictions = predictions.round().astype(int)
    
    return predictions

def generate_order_plan(predictions, items, constraints):
    # Extract constraints
    budget = float(constraints['budget'].iloc[0])
    storage_capacity = float(constraints['storage_capacity'].iloc[0])
    max_order_per_item = int(constraints['max_order_per_item'].iloc[0])
    
    # Calculate order quantities
    order_plan = []
    total_cost = 0
    total_space = 0
    
    for item_id in items['item_id']:
        # Get predicted sales for this item
        item_predictions = predictions[predictions.index == item_id]
        avg_demand = item_predictions.mean()
        
        # Calculate order quantity
        order_qty = max(0, int(avg_demand))
        order_qty = min(order_qty, max_order_per_item)
        
        # Get item details
        item_details = items[items['item_id'] == item_id]
        if not item_details.empty:
            unit_cost = float(item_details['unit_cost'].iloc[0])
            stock_space = float(item_details['stock_space'].iloc[0])
            current_stock = int(item_details['current_stock'].iloc[0])
            
            # Check constraints
            if order_qty > 0:
                total_cost += order_qty * unit_cost
                total_space += order_qty * stock_space
        
        order_plan.append({
            'item_id': item_id,
            'order_qty': order_qty
        })
    
    # Create DataFrame
    order_plan_df = pd.DataFrame(order_plan)
    
    return order_plan_df, total_cost, total_space

def generate_report(model, scaler, predictions, order_plan_df, total_cost, total_space, constraints):
    report = """# 便利店补货：销量预测与补货优化 1

## 建模过程
1. **数据加载**: 加载历史销量数据、商品属性、未来上下文和约束条件。
2. **特征工程**: 提取 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用随机森林回归器训练销量预测模型。
4. **预测**: 对未来 14 天每个 SKU 的需求进行预测。
5. **补货优化**: 在预算、库容和单品订购上限约束下，制定补货计划。

## 优化结果
- **总订购成本**: ${total_cost:.2f}
- **总占用空间**: {total_space:.2f}
- **预算**: {budget}
- **库容**: {storage_capacity}
- **最大单品订购量**: {max_order_per_item}

## 约束满足情况
- 总订购成本 <= 预算: {budget_check}
- 总占用空间 <= 库容: {storage_check}
- 每个 SKU 订购量 <= 最大单品订购量: {max_order_check}
""".format(
        total_cost=total_cost,
        total_space=total_space,
        budget=constraints['budget'].iloc[0],
        storage_capacity=constraints['storage_capacity'].iloc[0],
        max_order_per_item=constraints['max_order_per_item'].iloc[0],
        budget_check="满足" if total_cost <= float(constraints['budget'].iloc[0]) else "不满足",
        storage_check="满足" if total_space <= float(constraints['storage_capacity'].iloc[0]) else "不满足",
        max_order_check="满足" if all(order_plan_df['order_qty'] <= int(constraints['max_order_per_item'].iloc[0])) else "不满足"
    )
    
    return report

def main():
    # Load data
    sales_history, items, future_context, constraints = load_data()
    
    # Preprocess features
    train_df, future_df, feature_cols = preprocess_features(sales_history, future_context)
    
    # Train model
    model, scaler = train_model(train_df, feature_cols)
    
    # Predict future demand
    predictions = predict_future(model, scaler, future_df, feature_cols)
    
    # Generate order plan
    order_plan_df, total_cost, total_space = generate_order_plan(predictions, items, constraints)
    
    # Generate report
    report = generate_report(model, scaler, predictions, order_plan_df, total_cost, total_space, constraints)
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save forecast.csv
    forecast_df = pd.DataFrame({
        'date': future_df['date'],
        'item_id': future_df['item_id'],
        'predicted_sales_qty': predictions
    })
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # Save order_plan.csv
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    # Save report.md
    with open('submission/report.md', 'w') as f:
        f.write(report)
    
    print("All files generated successfully.")

if __name__ == "__main__":
    main()
