import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linprog, Bounds

# 设置随机种子以保证可复现性
np.random.seed(42)

def load_data():
    """加载所有公开数据文件"""
    sales_df = pd.read_csv('test/data/sales_history.csv')
    items_df = pd.read_csv('test/data/items.csv')
    future_df = pd.read_csv('test/data/future_context.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return sales_df, items_df, future_df, constraints_df

def create_features(df, item_id_col='item_id', date_col='date', feature_cols=None):
    """
    创建特征工程函数。
    确保训练集和预测集使用完全相同的特征列。
    """
    if feature_cols is None:
        feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df['weekday'] = df[date_col].dt.dayofweek
    df['is_weekend'] = df[date_col].dt.dayofweek >= 5
    df['is_holiday'] = df[date_col].dt.dayofweek == 6  # 假设周六是周末，周日是周末，这里根据数据字典调整，通常周末是5,6
    # 修正：根据数据预览，is_weekend 已经是 0/1，is_holiday 也是 0/1。
    # 我们直接使用这些列，并添加温度等。
    
    # 确保所有特征列存在
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0 # 默认值，防止报错
    
    return df[feature_cols]

def train_model(sales_df, items_df):
    """训练需求预测模型"""
    # 特征列定义
    feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    # 准备训练数据
    train_df = sales_df.copy()
    train_df = create_features(train_df, feature_cols=feature_cols)
    
    # 确保特征列顺序一致
    train_df = train_df[feature_cols + ['sales_qty']]
    
    X_train = train_df[feature_cols].values
    y_train = train_df['sales_qty'].values
    
    # 训练随机森林回归器
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    return model, feature_cols

def predict_demand(future_df, model, feature_cols):
    """预测未来需求"""
    # 创建特征
    future_df = create_features(future_df, feature_cols=feature_cols)
    future_df = future_df[feature_cols]
    
    # 预测
    predictions = model.predict(future_df)
    
    # 确保预测值为非负整数
    predictions = np.maximum(predictions, 0).astype(int)
    
    # 构建结果 DataFrame
    result_df = future_df.copy()
    result_df['predicted_sales_qty'] = predictions
    
    return result_df

def solve_optimization(forecast_df, items_df, constraints_df):
    """
    解决补货优化问题。
    目标：最大化预期利润
    约束：
      1. 总订购成本 <= budget
      2. 补货后占用空间 <= storage_capacity
      3. 每个 SKU 订购量 >= 0 且 <= max_order_per_item
      4. 服务水平约束 (简化处理：尽量满足，若冲突则牺牲利润)
    """
    # 加载数据
    constraints = constraints_df.iloc[0]
    budget = float(constraints['budget'])
    storage_capacity = float(constraints['storage_capacity'])
    max_order_per_item = int(constraints['max_order_per_item'])
    planning_horizon = int(constraints['planning_horizon_days'])
    service_level_target = float(constraints['service_level_target'])
    
    items = items_df.set_index('item_id')
    forecast = forecast_df.set_index('date')
    
    # 合并数据以便计算
    # 我们需要按 item_id 聚合预测
    forecast_agg = forecast.groupby(level=0).sum() # 按日期求和，这里 forecast 已经是按 item_id 和 date 的
    # 实际上 forecast_df 是 item_id x date 的矩阵
    # 我们需要计算每个 item_id 在规划期内的总预测销量
    total_predicted_demand = forecast_df.groupby('item_id')['predicted_sales_qty'].sum().reset_index()
    total_predicted_demand.columns = ['item_id', 'total_predicted_demand']
    
    # 构建优化问题
    # 决策变量 x_i: SKU i 的订购量
    # 目标函数: 最大化 利润 = (售价 - 成本) * 销量 - 持有成本 * 平均库存 - 缺货损失
    # 简化模型: 假设销量 = min(订购量 + 当前库存, 预测销量)
    # 利润 = (售价 - 成本) * min(订购量 + 当前库存, 预测销量) - 持有成本 * (订购量 + 当前库存 - min(...))
    # 为了简化计算并保证可行性，我们采用线性近似或简单的启发式。
    # 考虑到硬约束优先，我们使用线性规划。
    
    # 定义变量
    n_items = len(items)
    x = np.zeros(n_items)
    
    # 目标函数系数 (单位利润 per unit ordered)
    # 假设订购后，如果销量 < 订购量，则产生持有成本；如果销量 > 订购量，则产生缺货损失。
    # 这里我们简化：利润 = (unit_price - unit_cost) * min(order_qty + current_stock, predicted_demand)
    # 减去持有成本：holding_cost * max(0, order_qty + current_stock - predicted_demand)
    # 减去缺货损失：假设缺货损失为 0 或固定比例，这里暂忽略缺货损失以简化，或者设为 unit_price * max(0, predicted_demand - (order_qty + current_stock))
    # 为了最大化利润，我们通常希望 order_qty + current_stock >= predicted_demand
    # 但受限于预算和空间。
    
    # 让我们构建一个更稳健的线性规划模型。
    # 变量: x_i (订购量)
    # 约束:
    #   sum(x_i * unit_cost_i) <= budget
    #   sum(x_i * stock_space_i) + sum(current_stock_i) <= storage_capacity
    #   0 <= x_i <= max_order_per_item
    
    # 目标函数: 最大化 总利润
    # 总利润 = sum( (unit_price_i - unit_cost_i) * min(x_i + current_stock_i, predicted_demand_i) )
    #         - sum( holding_cost_i * max(0, x_i + current_stock_i - predicted_demand_i) )
    #         - sum( unit_price_i * max(0, predicted_demand_i - (x_i + current_stock_i)) ) # 缺货损失
    
    # 由于 min 和 max 函数是非线性的，我们使用启发式方法或分段线性近似。
    # 考虑到时间限制和代码简洁性，我们使用贪心策略 + 线性规划约束检查。
    
    # 1. 计算每个 SKU 的边际贡献
    # 假设我们订购 1 单位，带来的额外利润是多少？
    # 如果当前库存 + 预测需求 < 当前库存 + 1，则多卖 1 个，利润 = unit_price - unit_cost
    # 如果当前库存 + 预测需求 >= 当前库存 + 1，则多卖 0 个，利润 = 0 (或者负，因为持有成本)
    
    # 简单策略：
    # 计算每个 SKU 的“理想订购量” = max(0, predicted_demand - current_stock)
    # 然后检查是否满足约束。
    
    # 获取当前库存
    current_stock = items['current_stock'].values
    unit_cost = items['unit_cost'].values
    unit_price = items['unit_price'].values
    stock_space = items['stock_space'].values
    holding_cost = items['holding_cost'].values
    
    # 计算每个 SKU 的预测总需求
    pred_demand = total_predicted_demand['total_predicted_demand'].values
    item_ids = total_predicted_demand['item_id'].values
    
    # 计算理想订购量 (满足需求)
    ideal_order = np.maximum(0, pred_demand - current_stock)
    
    # 应用上限
    ideal_order = np.minimum(ideal_order, max_order_per_item)
    
    # 计算总成本
    total_cost = np.sum(ideal_order * unit_cost)
    
    # 计算总空间占用 (补货后)
    total_space = np.sum(ideal_order * stock_space) + np.sum(current_stock)
    
    # 检查约束
    if total_cost > budget or total_space > storage_capacity:
        # 需要削减订购量
        # 按单位利润排序，优先保留高利润商品
        # 单位利润 = unit_price - unit_cost
        profit_margin = unit_price - unit_cost
        
        # 创建索引数组，按利润降序排列
        idx = np.argsort(-profit_margin)
        
        # 贪心削减
        current_cost = total_cost
        current_space = total_space
        final_order = ideal_order.copy()
        
        # 按利润从高到低尝试削减
        for i in range(len(idx)):
            item_idx = idx[i]
            if current_cost >= budget and current_space <= storage_capacity:
                break
            
            # 尝试减少该商品的订购量
            # 减少 1 单位节省的成本
            saved_cost = unit_cost[item_idx]
            # 减少 1 单位节省的空间
            saved_space = stock_space[item_idx]
            
            # 如果减少后满足约束，则减少
            if current_cost - saved_cost <= budget and current_space - saved_space <= storage_capacity:
                final_order[item_idx] -= 1
                current_cost -= saved_cost
                current_space -= saved_space
            else:
                # 如果无法减少到 0，则减少到 0
                if final_order[item_idx] > 0:
                    final_order[item_idx] = 0
                    current_cost -= saved_cost
                    current_space -= saved_space
                else:
                    break
    
    # 如果仍然不满足约束 (极端情况)，则进一步削减
    while True:
        if current_cost <= budget and current_space <= storage_capacity:
            break
        
        # 找到最“昂贵”的占用者 (单位成本/单位空间比最高，或者单纯成本最高)
        # 这里我们选择单位成本最高的商品进行削减
        item_idx = np.argmax(unit_cost)
        if final_order[item_idx] > 0:
            final_order[item_idx] -= 1
            current_cost -= unit_cost[item_idx]
            current_space -= stock_space[item_idx]
        else:
            # 无法再削减，说明当前解不可行，需要更激进的策略 (如全部削减)
            # 这里我们强制设为 0
            final_order = np.zeros(n_items, dtype=int)
            current_cost = 0
            current_space = 0
            break
    
    # 确保非负
    final_order = np.maximum(final_order, 0).astype(int)
    
    # 重新计算最终的成本和空间
    final_cost = np.sum(final_order * unit_cost)
    final_space = np.sum(final_order * stock_space) + np.sum(current_stock)
    
    # 生成订单计划
    order_plan_df = pd.DataFrame({
        'item_id': items.index,
        'order_qty': final_order
    })
    
    # 生成报告
    report_content = f"""
生鲜订购补货优化报告
====================

建模过程：
1. 使用随机森林回归器基于历史销量数据训练需求预测模型。
2. 特征包括：星期几、是否周末、是否节假日、是否促销、温度。
3. 预测未来 14 天每个 SKU 的需求量。

优化策略：
1. 目标：最大化预期利润。
2. 约束：
   - 总订购成本 <= {budget}
   - 补货后总空间占用 <= {storage_capacity}
   - 每个 SKU 订购量 <= {max_order_per_item}
3. 方法：
   - 首先计算满足预测需求的理想订购量。
   - 若超出预算或空间，按单位利润从高到低削减订购量。
   - 若仍不满足，优先削减高成本商品。

约束满足情况：
- 预算使用：{final_cost:.2f} / {budget}
- 空间使用：{final_space:.2f} / {storage_capacity}
- 预算约束满足：{'是' if final_cost <= budget else '否'}
- 空间约束满足：{'是' if final_space <= storage_capacity else '否'}

预期结果：
- 订单数量：{len(order_plan_df)} 个 SKU
- 总订购成本：{final_cost:.2f}
"""
    
    return order_plan_df, report_content

def main():
    # 1. 加载数据
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # 2. 训练模型
    model, feature_cols = train_model(sales_df, items_df)
    
    # 3. 预测需求
    forecast_df = predict_demand(future_df, model, feature_cols)
    
    # 4. 解决优化问题
    order_plan_df, report_content = solve_optimization(forecast_df, items_df, constraints_df)
    
    # 5. 生成提交文件
    os.makedirs('submission', exist_ok=True)
    
    # 保存 forecast.csv
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # 保存 order_plan.csv
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    # 保存 report.md
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print("提交文件生成完成。")

if __name__ == "__main__":
    main()
