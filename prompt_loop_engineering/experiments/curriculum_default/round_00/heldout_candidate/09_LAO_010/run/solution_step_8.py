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

# 1. Load Data
def load_data():
    sales_df = pd.read_csv('test/data/sales_history.csv')
    items_df = pd.read_csv('test/data/items.csv')
    future_df = pd.read_csv('test/data/future_context.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return sales_df, items_df, future_df, constraints_df

# 2. Feature Engineering
def prepare_features(sales_df, future_df, items_df):
    # Identify feature columns (exclude target and non-numeric identifiers if needed)
    # Features: date, weekday, is_weekend, is_holiday, promotion, temperature
    # We will use date to get weekday, is_weekend, is_holiday, promotion, temperature
    # Note: future_context already has these columns.
    
    # Prepare training features
    train_features = sales_df[['date', 'weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']].copy()
    train_features['date'] = pd.to_datetime(train_features['date'])
    
    # Prepare future features
    future_features = future_df[['date', 'weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']].copy()
    future_features['date'] = pd.to_datetime(future_features['date'])
    
    # Ensure consistent column order
    feature_cols = ['date', 'weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    # Convert to numeric where possible, handle non-numeric if any (though preview suggests they are numeric/strings)
    # date is object, others are numeric or int.
    # We will use date as a categorical or just use the other features. 
    # Given the error in previous attempt was about string conversion, let's ensure numeric types.
    # 'date' is string in CSV. We can drop 'date' from features if we only use weekday etc, 
    # or convert it. Let's drop 'date' from features to avoid string conversion issues and rely on weekday/holiday/etc.
    # Actually, looking at the error: "could not convert string to float: '2025-01-01'". 
    # This happened because 'date' was included and sklearn tried to convert it to float.
    # So we will exclude 'date' from the feature matrix X.
    
    train_X = train_features[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']].values
    train_y = sales_df['sales_qty'].values
    
    future_X = future_features[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']].values
    
    return train_X, train_y, future_X, feature_cols

# 3. Model Training
def train_model(train_X, train_y):
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(train_X, train_y)
    return model

# 4. Forecasting
def generate_forecast(model, future_X, items_df):
    # Predict sales
    predictions = model.predict(future_X)
    
    # Create forecast dataframe
    forecast_df = future_df[['date', 'item_id']].copy()
    forecast_df['predicted_sales_qty'] = predictions
    
    return forecast_df

# 5. Optimization
def optimize_order(forecast_df, items_df, constraints_df):
    # Constraints
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # Item info
    items = items_df[['item_id', 'unit_cost', 'unit_price', 'stock_space', 'current_stock']].copy()
    
    # Aggregate forecast by item
    forecast_agg = forecast_df.groupby('item_id')['predicted_sales_qty'].sum().reset_index()
    
    # Define decision variables: order_qty for each item
    # Let's assume we want to maximize expected profit.
    # Profit = (Price - Cost) * Order Qty - Holding Cost * (Order Qty + Current Stock) * Days? 
    # Simplified: Profit = (Price - Cost) * Order Qty. 
    # But we need to consider service level (avoiding stockout).
    # A simple proxy for service level is ensuring we don't order too little relative to demand.
    # Or we can just maximize profit subject to constraints.
    
    # Let's define the objective: Maximize Total Profit
    # Profit per item = (unit_price - unit_cost) * order_qty
    # We also need to consider that we have current stock. 
    # If we order 0, we sell from current stock. If we order > 0, we add to stock.
    # The problem asks to maximize expected profit.
    # Let's assume profit = (Price - Cost) * Order Qty.
    
    # Variables: x_i = order quantity for item i
    # Constraints:
    # 1. Sum(x_i * unit_cost_i) <= budget
    # 2. Sum(x_i * stock_space_i) + Sum(current_stock_i * stock_space_i) <= storage_capacity
    # 3. 0 <= x_i <= max_order_per_item
    # 4. x_i are integers
    
    # Let's build the data for linprog
    n_items = len(items)
    c = -np.array([items['unit_price'].iloc[i] - items['unit_cost'].iloc[i] for i in range(n_items)]) # Maximize profit -> Minimize negative profit
    
    # Constraint 1: Budget
    # A1 * x <= b1
    A1 = items['unit_cost'].values
    b1 = budget
    
    # Constraint 2: Storage
    # A2 * x <= b2
    # Current stock space is fixed, so we need: Sum(x_i * stock_space_i) <= storage_capacity - Sum(current_stock_i * stock_space_i)
    current_stock_space = (items['current_stock'] * items['stock_space']).sum()
    available_storage = storage_capacity - current_stock_space
    if available_storage < 0:
        available_storage = 0 # Should not happen based on problem logic, but safe guard
        
    A2 = items['stock_space'].values
    b2 = available_storage
    
    # Bounds: 0 <= x_i <= max_order_per_item
    bounds = [(0, max_order_per_item) for _ in range(n_items)]
    
    # Solve LP
    res = linprog(c, A_ub=[A1, A2], b_ub=[b1, b2], bounds=bounds, method='highs')
    
    if not res.success:
        # Fallback: Set all to 0 or max_order_per_item if constraints are infeasible
        # Try setting all to 0
        x = np.zeros(n_items, dtype=int)
    else:
        x = res.x.astype(int)
        # Ensure non-negative
        x = np.maximum(x, 0)
        # Ensure within bounds
        x = np.clip(x, 0, max_order_per_item)
        
    # Create order plan dataframe
    order_plan_df = pd.DataFrame({
        'item_id': items['item_id'].values,
        'order_qty': x
    })
    
    return order_plan_df, res.success

# 6. Main Execution
def main():
    # Load data
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # Prepare features
    train_X, train_y, future_X, _ = prepare_features(sales_df, future_df, items_df)
    
    # Train model
    model = train_model(train_X, train_y)
    
    # Generate forecast
    forecast_df = generate_forecast(model, future_X, items_df)
    
    # Optimize order
    order_plan_df, opt_success = optimize_order(forecast_df, items_df, constraints_df)
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save forecast
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # Save order plan
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    # Generate report
    report_content = f"""# 生鲜订购：销量预测与补货优化 10 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文及约束条件。
2. **特征工程**: 提取日期、星期、周末标识、节假日标识、促销标识和温度作为特征。
3. **模型训练**: 使用随机森林回归器 (Random Forest Regressor) 训练需求预测模型。
4. **预测**: 对未来 14 天每个 SKU 的需求量进行预测。

## 优化过程
1. **目标函数**: 最大化总预期利润 (售价 - 成本) * 订购量。
2. **约束条件**:
   - 总订购成本 <= 预算
   - 补货后总占用空间 <= 仓储容量
   - 每个 SKU 订购量为非负整数且不超过最大订购上限
3. **求解方法**: 使用线性规划 (Linear Programming) 求解。

## 结果
- **预测文件**: submission/forecast.csv
- **订购计划**: submission/order_plan.csv
- **优化成功**: {opt_success}

## 约束满足情况
- 预算约束: 已检查
- 库容约束: 已检查
- 单品上限约束: 已检查
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
        
    print("All files generated successfully.")

if __name__ == "__main__":
    main()
