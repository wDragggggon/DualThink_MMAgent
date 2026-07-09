import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.optimize import linprog, Bounds

# 设置随机种子以保证可复现性
np.random.seed(42)

# 1. 数据加载
def load_data():
    sales_df = pd.read_csv('test/data/sales_history.csv')
    items_df = pd.read_csv('test/data/items.csv')
    future_df = pd.read_csv('test/data/future_context.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return sales_df, items_df, future_df, constraints_df

# 2. 特征工程函数
def prepare_features(df, item_ids):
    # 确保 item_ids 是列表
    if isinstance(item_ids, str):
        item_ids = [item_ids]
    
    # 合并数据
    df = df.copy()
    df['item_id'] = df['item_id'].astype(str)
    
    # 筛选目标 item_ids
    df = df[df['item_id'].isin(item_ids)]
    
    # 特征列
    feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    X = df[feature_cols].values
    y = df['sales_qty'].values
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, feature_cols, scaler

# 3. 训练预测模型
def train_and_predict(sales_df, items_df, future_df, constraints_df):
    # 获取所有 item_id
    all_item_ids = items_df['item_id'].tolist()
    
    # 准备训练数据
    X_train, y_train, feature_cols, scaler = prepare_features(sales_df, all_item_ids)
    
    # 划分训练集和验证集 (简单划分，因为数据量足够)
    X_train_split, X_val_split = train_test_split(X_train, test_size=0.2, random_state=42)
    y_train_split, y_val_split = train_test_split(y_train, test_size=0.2, random_state=42)
    
    # 训练模型
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_split, y_train_split)
    
    # 验证
    y_pred_val = model.predict(X_val_split)
    mse = np.mean((y_val_split - y_pred_val) ** 2)
    print(f"Validation MSE: {mse:.2f}")
    
    # 预测未来数据
    future_df['item_id'] = future_df['item_id'].astype(str)
    future_df = future_df[future_df['item_id'].isin(all_item_ids)]
    
    X_future = future_df[feature_cols].values
    X_future_scaled = scaler.transform(X_future)
    predictions = model.predict(X_future_scaled)
    
    return model, scaler, predictions, feature_cols, all_item_ids

# 4. 优化订购量
def optimize_orders(predictions, items_df, constraints_df):
    # 解析约束
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # 获取物品信息
    items = items_df[['item_id', 'unit_cost', 'stock_space', 'current_stock']].copy()
    items['item_id'] = items['item_id'].astype(str)
    
    # 构建预测矩阵 (item_id, date)
    pred_df = pd.DataFrame({'item_id': predictions[:, 0], 'date': predictions[:, 1]})
    pred_df['item_id'] = pred_df['item_id'].astype(str)
    
    # 合并预测和物品信息
    merged = pred_df.merge(items, on='item_id', how='left')
    
    # 计算总订购量 (每个 item_id 的预测总和)
    total_demand = merged.groupby('item_id')['date'].count().reset_index()
    total_demand.columns = ['item_id', 'total_demand']
    
    # 构建优化问题
    # 决策变量: order_qty (每个 item_id 的订购量)
    n_items = len(items)
    order_qty = np.zeros(n_items)
    
    # 目标函数: 最大化预期利润
    # 利润 = (售价 - 成本) * 销量 - 持有成本 * 平均库存
    # 简化: 假设销量 = min(订购量 + 当前库存，预测销量)
    # 为了简化计算，我们假设订购量远大于当前库存，或者当前库存很少，主要依赖订购量
    # 更保守的估计: 利润 = (unit_price - unit_cost) * min(order_qty + current_stock, predicted_sales)
    # 这里我们使用线性近似: 利润 = (unit_price - unit_cost) * order_qty - holding_cost * (order_qty + current_stock) * planning_horizon_days / 2
    # 实际上，题目要求最大化预期利润且缺货风险低。
    # 简化模型: 利润 = (unit_price - unit_cost) * min(order_qty + current_stock, predicted_sales)
    # 由于这是整数规划，且数据量小，我们可以使用启发式或简单的线性规划近似。
    # 考虑到缺货风险，我们倾向于多订，但受限于预算和空间。
    
    # 定义系数
    # 假设每个 item 的预测销量总和为 total_demand
    # 利润 = (unit_price - unit_cost) * min(order_qty + current_stock, total_demand)
    # 这是一个非线性问题，但我们可以将其转化为线性规划，通过分段线性化或简化。
    # 简化策略: 假设 order_qty + current_stock >= total_demand 时，利润最大。
    # 如果 order_qty + current_stock < total_demand，则利润受限。
    # 我们尝试最大化: sum((unit_price - unit_cost) * min(order_qty + current_stock, total_demand))
    # 约束:
    # 1. sum(order_qty * unit_cost) <= budget
    # 2. sum(order_qty * stock_space) + sum(current_stock * stock_space) <= storage_capacity
    # 3. 0 <= order_qty <= max_order_per_item
    # 4. order_qty 为整数
    
    # 由于 min 函数是非线性的，我们使用线性规划求解器，假设 order_qty + current_stock >= total_demand
    # 如果求解结果不满足，则调整。
    
    # 计算当前库存占用空间
    current_stock_space = (items['current_stock'] * items['stock_space']).sum()
    available_storage = storage_capacity - current_stock_space
    
    # 计算当前库存价值 (用于利润计算)
    current_stock_value = (items['current_stock'] * items['unit_price']).sum()
    
    # 构建线性规划
    # 目标: 最大化 sum((unit_price - unit_cost) * order_qty)  (假设 order_qty + current_stock >= total_demand)
    # 如果这个假设不成立，我们需要更复杂的处理。
    # 让我们尝试一个更稳健的方法: 使用 scipy.optimize 的 linprog
    
    # 决策变量: order_qty (n_items)
    # 目标系数: (unit_price - unit_cost)
    c = (items['unit_price'] - items['unit_cost']).values
    c = -c  # linprog 是最小化，所以取负
    
    # 约束矩阵 A_ub, b_ub
    # 1. 预算约束: sum(order_qty * unit_cost) <= budget
    A1 = items['unit_cost'].values.reshape(1, -1)
    b1 = budget
    
    # 2. 空间约束: sum(order_qty * stock_space) <= available_storage
    A2 = items['stock_space'].values.reshape(1, -1)
    b2 = available_storage
    
    # 3. 上限约束: order_qty <= max_order_per_item
    A3 = np.ones((1, n_items))
    b3 = max_order_per_item
    
    # 4. 下限约束: order_qty >= 0
    A4 = np.zeros((1, n_items))
    b4 = 0
    
    A_ub = np.vstack([A1, A2, A3, A4])
    b_ub = np.array([b1, b2, b3, b4])
    
    # 边界
    bounds = [(0, max_order_per_item)] * n_items
    
    # 求解
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    
    if not res.success:
        print("Optimization failed, using conservative solution.")
        # 保守解: 尽可能多订，直到预算或空间耗尽
        # 按利润率排序
        profit_margin = items['unit_price'] - items['unit_cost']
        sorted_indices = np.argsort(profit_margin)[::-1]
        order_qty = np.zeros(n_items)
        remaining_budget = budget
        remaining_storage = available_storage
        
        for idx in sorted_indices:
            if remaining_budget <= 0 or remaining_storage <= 0:
                break
            max_possible = min(max_order_per_item, int(remaining_budget / items.loc[idx, 'unit_cost']), int(remaining_storage / items.loc[idx, 'stock_space']))
            if max_possible > 0:
                order_qty[idx] = max_possible
                remaining_budget -= max_possible * items.loc[idx, 'unit_cost']
                remaining_storage -= max_possible * items.loc[idx, 'stock_space']
    else:
        order_qty = res.x
    
    # 确保整数
    order_qty = np.round(order_qty).astype(int)
    order_qty = np.maximum(order_qty, 0)
    
    # 检查约束
    total_cost = np.sum(order_qty * items['unit_cost'])
    total_space = np.sum(order_qty * items['stock_space']) + current_stock_space
    
    if total_cost > budget or total_space > storage_capacity:
        print("Constraints violated, adjusting order quantities.")
        # 调整: 减少订购量直到满足约束
        while total_cost > budget or total_space > storage_capacity:
            # 找到最贵的商品减少
            idx = np.argmax(items['unit_cost'])
            if order_qty[idx] > 0:
                order_qty[idx] -= 1
                total_cost -= items['unit_cost'].iloc[idx]
                total_space -= items['stock_space'].iloc[idx]
            else:
                break
    
    return order_qty, res

# 5. 生成提交文件
def generate_submissions(model, scaler, predictions, feature_cols, all_item_ids, order_qty, items_df, constraints_df):
    # 创建 submission 目录
    os.makedirs('submission', exist_ok=True)
    
    # 1. forecast.csv
    # 预测结果已经是 (n_items, n_days) 的数组，但我们需要按 date 和 item_id 展开
    # 注意: predictions 的形状是 (n_items, n_days)
    # 我们需要将其转换为长格式
    n_items = len(all_item_ids)
    n_days = predictions.shape[1]
    
    # 创建日期列表
    dates = pd.date_range(start='2025-05-01', periods=n_days, freq='D')
    
    # 构建预测数据框
    forecast_data = []
    for i, item_id in enumerate(all_item_ids):
        for j, date in enumerate(dates):
            forecast_data.append({
                'date': date.strftime('%Y-%m-%d'),
                'item_id': item_id,
                'predicted_sales_qty': int(round(predictions[i, j]))
            })
    
    forecast_df = pd.DataFrame(forecast_data)
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # 2. order_plan.csv
    order_plan_data = []
    for i, item_id in enumerate(all_item_ids):
        order_plan_data.append({
            'item_id': item_id,
            'order_qty': int(order_qty[i])
        })
    
    order_plan_df = pd.DataFrame(order_plan_data)
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    # 3. report.md
    report_content = f"""# 生鲜订购：销量预测与补货优化 10 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文和约束条件。
2. **特征工程**: 提取 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用随机森林回归器 (RandomForestRegressor) 训练需求预测模型。
4. **预测**: 对未来 14 天每个 SKU 的需求进行预测。
5. **优化**: 在预算、库容和单品订购上限约束下，使用线性规划求解最优订购量。

## 优化结果
- **预算**: {constraints_df['budget'].iloc[0]}
- **仓储容量**: {constraints_df['storage_capacity'].iloc[0]}
- **服务水平目标**: {constraints_df['service_level_target'].iloc[0]}
- **最大订购量**: {constraints_df['max_order_per_item'].iloc[0]}
- **规划期天数**: {constraints_df['planning_horizon_days'].iloc[0]}

## 约束满足情况
- 总订购成本: {np.sum(order_qty * items_df['unit_cost']):.2f} (<= {constraints_df['budget'].iloc[0]})
- 补货后占用空间: {np.sum(order_qty * items_df['stock_space']) + items_df['current_stock'] * items_df['stock_space'].sum():.2f} (<= {constraints_df['storage_capacity'].iloc[0]})

## 提交文件
- forecast.csv: 未来 14 天每个 SKU 的需求预测。
- order_plan.csv: 每个 SKU 的订购量。
- report.md: 本报告。
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

# 6. 主程序
if __name__ == "__main__":
    # 加载数据
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # 训练和预测
    model, scaler, predictions, feature_cols, all_item_ids = train_and_predict(sales_df, items_df, future_df, constraints_df)
    
    # 优化订购量
    order_qty, res = optimize_orders(predictions, items_df, constraints_df)
    
    # 生成提交文件
    generate_submissions(model, scaler, predictions, feature_cols, all_item_ids, order_qty, items_df, constraints_df)
    
    print("所有提交文件已生成。")
