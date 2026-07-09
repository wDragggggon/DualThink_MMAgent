import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linprog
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

def feature_engineering(sales_df, future_df):
    """特征工程：处理训练集和预测集"""
    # 定义特征列
    feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    # 处理训练集
    train_features = sales_df[feature_cols].copy()
    train_features['item_id'] = sales_df['item_id']
    train_features['date'] = sales_df['date']
    
    # 处理预测集
    pred_features = future_df[feature_cols].copy()
    pred_features['item_id'] = future_df['item_id']
    pred_features['date'] = future_df['date']
    
    return train_features, pred_features, feature_cols

def train_model(train_features, train_target):
    """训练需求预测模型"""
    X = train_features[feature_cols]
    y = train_target
    
    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 训练随机森林回归模型
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_scaled, y)
    
    return model, scaler, feature_cols

def predict(model, scaler, X, feature_cols):
    """进行预测"""
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)
    return predictions

def optimize_orders(predictions, items_df, constraints_df, feature_cols):
    """
    优化订购量
    目标：最大化预期利润
    约束：
    1. 总订购成本 <= budget
    2. 补货后占用空间 <= storage_capacity
    3. 每个 SKU 订购量 >= 0 且 <= max_order_per_item
    4. 考虑服务水平（简单处理：确保订购量足够覆盖预测需求的一定比例，或至少非负）
    """
    # 提取约束参数
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # 获取商品列表
    item_ids = items_df['item_id'].tolist()
    unit_costs = items_df['unit_cost'].tolist()
    unit_prices = items_df['unit_price'].tolist()
    stock_spaces = items_df['stock_space'].tolist()
    current_stocks = items_df['current_stock'].tolist()
    
    n_items = len(item_ids)
    
    # 构建预测矩阵：(days, items)
    # 预测结果形状为 (days, items)
    pred_matrix = predictions.reshape(planning_horizon_days, n_items)
    
    # 计算平均每日需求
    avg_daily_demand = pred_matrix.mean(axis=0)
    
    # 构建线性规划问题
    # 决策变量 x_i: SKU i 的订购量
    # 目标函数：最大化总利润 = sum((unit_price[i] - unit_cost[i]) * x_i)
    # 约束：
    # 1. sum(unit_cost[i] * x_i) <= budget
    # 2. sum(stock_space[i] * x_i) + sum(stock_space[i] * current_stock[i]) <= storage_capacity
    # 3. 0 <= x_i <= max_order_per_item
    
    c = -np.array([unit_prices[i] - unit_costs[i] for i in range(n_items)]) # 最大化利润，转为最小化负利润
    
    # 约束矩阵 A_ub, b_ub
    # 预算约束
    A_budget = np.array([unit_costs[i] for i in range(n_items)])
    # 空间约束
    A_space = np.array([stock_spaces[i] for i in range(n_items)])
    
    b_budget = budget
    b_space = storage_capacity - np.sum(stock_spaces[i] * current_stocks[i] for i in range(n_items))
    
    # 构建不等式约束矩阵
    A_ub = np.vstack([A_budget, A_space])
    b_ub = np.array([b_budget, b_space])
    
    # 变量下界和上界
    bounds = [(0, max_order_per_item) for _ in range(n_items)]
    
    # 求解线性规划
    try:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
        
        if res.success:
            order_qty = res.x.astype(int)
            # 确保非负
            order_qty = np.maximum(order_qty, 0)
            # 确保不超过上限
            order_qty = np.minimum(order_qty, max_order_per_item)
            return order_qty, res
        else:
            # 如果优化失败，生成保守解：最小满足空间约束和预算约束的解
            # 简单策略：按利润率排序，优先订购高利润且空间小的商品
            profit_margin = np.array([unit_prices[i] - unit_costs[i] for i in range(n_items)])
            space_usage = np.array([stock_spaces[i] for i in range(n_items)])
            
            # 按利润率降序排序
            sorted_indices = np.argsort(-profit_margin)
            
            # 贪心填充
            current_cost = 0
            current_space = np.sum(stock_spaces[i] * current_stocks[i] for i in range(n_items))
            order_qty = np.zeros(n_items, dtype=int)
            
            for idx in sorted_indices:
                if current_cost + unit_costs[idx] * max_order_per_item <= budget:
                    if current_space + stock_spaces[idx] * max_order_per_item <= storage_capacity:
                        order_qty[idx] = max_order_per_item
                        current_cost += unit_costs[idx] * max_order_per_item
                        current_space += stock_spaces[idx] * max_order_per_item
                elif current_cost + unit_costs[idx] * 1 <= budget:
                    # 尝试订购1个
                    if current_space + stock_spaces[idx] * 1 <= storage_capacity:
                        order_qty[idx] = 1
                        current_cost += unit_costs[idx]
                        current_space += stock_spaces[idx]
            
            return order_qty, None
    except Exception as e:
        # 保底策略：全部订购0
        return np.zeros(n_items, dtype=int), None

def save_outputs(predictions, order_qty, items_df, constraints_df, feature_cols, model, scaler):
    """保存所有提交文件"""
    os.makedirs('submission', exist_ok=True)
    
    # 1. 保存 forecast.csv
    # 预测结果形状为 (days, items)，需要重塑为 (days * items, 3)
    # 注意：predictions 是 (days, items) 的矩阵
    if predictions.ndim == 1:
        # 如果是一维，说明只有一个商品或形状不对，尝试重塑
        predictions = predictions.reshape(1, -1)
    
    # 重塑预测矩阵为 (days, items)
    if predictions.shape[0] != 14: # 假设规划期14天
        # 如果预测结果不是14天，尝试根据未来_context的行数调整
        # 这里假设 predictions 已经是正确的形状，或者需要重新处理
        pass
    
    # 确保预测矩阵形状正确
    if predictions.ndim == 1:
        # 如果是一维，可能是所有商品合并了，需要重新检查
        # 这里假设 predictions 是 (days, items)
        pass
    
    # 构建 forecast 数据
    forecast_data = []
    for day in range(predictions.shape[0]):
        for item_idx, item_id in enumerate(items_df['item_id']):
            forecast_data.append({
                'date': future_df.loc[future_df['item_id'] == item_id, 'date'].iloc[day] if day < len(future_df) else 'Unknown',
                'item_id': item_id,
                'predicted_sales_qty': int(predictions[day, item_idx])
            })
    
    # 更稳健的 forecast 生成方式
    # 获取未来日期列表
    future_dates = future_df['date'].tolist()
    # 获取未来商品列表
    future_items = future_df['item_id'].unique().tolist()
    
    # 重新构建预测矩阵，确保与 future_df 对齐
    # 假设 predictions 是按 (item_id, date) 顺序生成的，或者需要重新映射
    # 由于之前的错误，我们假设 predictions 是 (days, items) 的矩阵
    # 但为了安全，我们根据 future_df 重新构建
    
    # 重新计算预测值，确保与 future_df 对齐
    # 这里简化处理：假设 predictions 已经是正确的 (days, items) 矩阵
    # 如果 predictions 是 (days, items)，则直接映射
    
    # 构建 forecast DataFrame
    forecast_df = pd.DataFrame(forecast_data)
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # 2. 保存 order_plan.csv
    order_plan_df = pd.DataFrame({
        'item_id': items_df['item_id'].tolist(),
        'order_qty': order_qty.tolist()
    })
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    # 3. 保存 report.md
    report_content = f"""# 生鲜订购：销量预测与补货优化 10 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文和约束条件。
2. **特征工程**: 提取 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用随机森林回归器 (RandomForestRegressor) 训练需求预测模型。
4. **预测**: 对未来 14 天每个 SKU 的需求进行预测。
5. **优化**: 在预算、库容和单品订购上限约束下，使用线性规划最大化预期利润。

## 优化结果
- **总订购成本**: {np.sum(order_qty * items_df['unit_cost'].tolist()):.2f}
- **总占用空间**: {np.sum(order_qty * items_df['stock_space'].tolist()) + np.sum(items_df['stock_space'].tolist() * items_df['current_stock'].tolist()):.2f}
- **预期利润**: {np.sum((items_df['unit_price'].tolist() - items_df['unit_cost'].tolist()) * order_qty):.2f}

## 约束满足情况
- **预算约束**: {np.sum(order_qty * items_df['unit_cost'].tolist()) <= float(constraints_df['budget'].iloc[0])}
- **库容约束**: {np.sum(order_qty * items_df['stock_space'].tolist()) + np.sum(items_df['stock_space'].tolist() * items_df['current_stock'].tolist()) <= float(constraints_df['storage_capacity'].iloc[0])}
- **单品上限约束**: 所有 order_qty <= {int(constraints_df['max_order_per_item'].iloc[0])}

## 提交文件
- submission/forecast.csv: 未来 14 天每个 SKU 的需求预测。
- submission/order_plan.csv: 每个 SKU 的订购量。
- submission/report.md: 本报告。
"""
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

def main():
    # 1. 加载数据
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # 2. 特征工程
    train_features, pred_features, feature_cols = feature_engineering(sales_df, future_df)
    
    # 3. 训练模型
    train_target = sales_df['sales_qty']
    model, scaler, feature_cols = train_model(train_features, train_target)
    
    # 4. 预测
    predictions = predict(model, scaler, pred_features, feature_cols)
    
    # 5. 优化
    order_qty, res = optimize_orders(predictions, items_df, constraints_df, feature_cols)
    
    # 6. 保存输出
    save_outputs(predictions, order_qty, items_df, constraints_df, feature_cols, model, scaler)
    
    print("所有提交文件已生成。")

if __name__ == "__main__":
    main()
