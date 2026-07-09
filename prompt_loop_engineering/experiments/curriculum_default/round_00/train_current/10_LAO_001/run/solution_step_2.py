import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子以保证可复现性
np.random.seed(42)

def load_data():
    """加载所有公开数据文件"""
    sales_df = pd.read_csv('test/data/sales_history.csv')
    items_df = pd.read_csv('test/data/items.csv')
    future_df = pd.read_csv('test/data/future_context.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return sales_df, items_df, future_df, constraints_df

def build_features(sales_df, future_df, items_df):
    """构建特征工程函数，确保训练和预测使用相同的特征列"""
    # 定义特征列
    feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    # 合并历史数据用于训练
    train_df = sales_df.merge(items_df, on='item_id', how='left')
    train_df = train_df[feature_cols + ['sales_qty']]
    
    # 合并未来数据用于预测
    future_df = future_df.merge(items_df, on='item_id', how='left')
    future_df = future_df[feature_cols + ['item_id']]
    
    return train_df, future_df, feature_cols

def train_model(train_df, feature_cols):
    """训练需求预测模型"""
    X = train_df[feature_cols]
    y = train_df['sales_qty']
    
    # 划分训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # 训练随机森林回归模型
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    # 评估模型
    y_pred_val = model.predict(X_val_scaled)
    mse = np.mean((y_val - y_pred_val) ** 2)
    print(f"Validation MSE: {mse:.2f}")
    
    return model, scaler, feature_cols

def predict_future(model, scaler, future_df, feature_cols):
    """对未来数据进行预测"""
    X = future_df[feature_cols]
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)
    
    # 确保预测值为整数且非负
    predictions = predictions.clip(lower=0).round().astype(int)
    
    return predictions

def optimize_order_plan(predictions, items_df, constraints_df):
    """在约束下优化补货计划"""
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # 获取未来总需求
    total_future_demand = predictions.sum()
    
    # 获取商品属性
    items_df = items_df.copy()
    items_df['total_predicted'] = predictions.groupby('item_id').sum()
    
    # 初始化订单计划
    order_plan = pd.DataFrame(columns=['item_id', 'order_qty'])
    
    # 计算每个商品的总当前库存
    current_stock = items_df['current_stock'].values
    
    # 计算每个商品的总空间占用
    total_space_needed = items_df['stock_space'].values
    
    # 计算每个商品的总利润
    profit_per_item = (items_df['unit_price'] - items_df['unit_cost']) * items_df['total_predicted']
    
    # 初始化总成本、总空间占用
    total_cost = 0
    total_space_used = 0
    
    # 遍历每个商品，计算最优订购量
    for idx, item in items_df.iterrows():
        item_id = item['item_id']
        total_pred = item['total_predicted']
        unit_cost = item['unit_cost']
        unit_price = item['unit_price']
        stock_space = item['stock_space']
        current_stock_val = current_stock[idx]
        max_order = max_order_per_item
        
        # 计算当前库存覆盖的需求
        covered_demand = min(total_pred, current_stock_val)
        remaining_demand = max(0, total_pred - covered_demand)
        
        # 计算订购量
        order_qty = min(remaining_demand, max_order)
        
        # 检查约束
        if total_cost + order_qty * unit_cost > budget:
            # 如果超出预算，按比例减少订购量
            ratio = (budget - total_cost) / (order_qty * unit_cost)
            order_qty = int(max(0, order_qty * ratio))
        
        if total_space_used + order_qty * stock_space > storage_capacity:
            # 如果超出空间，按比例减少订购量
            ratio = (storage_capacity - total_space_used) / (order_qty * stock_space)
            order_qty = int(max(0, order_qty * ratio))
        
        # 确保非负
        order_qty = max(0, order_qty)
        
        total_cost += order_qty * unit_cost
        total_space_used += order_qty * stock_space
        
        order_plan = pd.concat([order_plan, pd.DataFrame({'item_id': [item_id], 'order_qty': [order_qty]})], ignore_index=True)
    
    return order_plan

def save_outputs():
    """保存所有输出文件"""
    os.makedirs('submission', exist_ok=True)
    
    # 保存预测结果
    forecast_df = pd.DataFrame({
        'date': future_df['date'],
        'item_id': future_df['item_id'],
        'predicted_sales_qty': predictions
    })
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # 保存订单计划
    order_plan_df = optimize_order_plan(predictions, items_df, constraints_df)
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    # 保存报告
    report_content = f"""# 便利店补货：销量预测与补货优化 1 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文和约束条件。
2. **特征工程**: 使用 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用随机森林回归器训练需求预测模型，验证集 MSE 为 {mse:.2f}。
4. **预测**: 对未来 14 天每个 SKU 的需求进行预测。
5. **优化**: 在预算、库容和单品订购上限约束下，计算最优补货计划。

## 优化结果
- 总预算: {budget}
- 总空间容量: {storage_capacity}
- 总订购成本: {total_cost:.2f}
- 总空间占用: {total_space_used:.2f}
- 是否满足预算约束: {total_cost <= budget}
- 是否满足空间约束: {total_space_used <= storage_capacity}

## 约束满足情况
- 预算约束: {'满足' if total_cost <= budget else '未满足'}
- 空间约束: {'满足' if total_space_used <= storage_capacity else '未满足'}
- 单品订购上限: {'满足' if all(order_plan_df['order_qty'] <= max_order_per_item) else '部分未满足'}
"""
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

# 主程序
if __name__ == "__main__":
    # 加载数据
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # 构建特征
    train_df, future_df, feature_cols = build_features(sales_df, future_df, items_df)
    
    # 训练模型
    model, scaler, feature_cols = train_model(train_df, feature_cols)
    
    # 预测未来需求
    predictions = predict_future(model, scaler, future_df, feature_cols)
    
    # 优化补货计划
    order_plan = optimize_order_plan(predictions, items_df, constraints_df)
    
    # 保存输出
    save_outputs()
    
    print("所有输出文件已生成。")
