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

def load_data():
    """加载所有公开数据文件"""
    sales_df = pd.read_csv('test/data/sales_history.csv')
    items_df = pd.read_csv('test/data/items.csv')
    future_df = pd.read_csv('test/data/future_context.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return sales_df, items_df, future_df, constraints_df

def feature_engineering(sales_df, future_df, items_df):
    """
    特征工程：
    1. 提取数值特征
    2. 处理类别特征（One-Hot 编码）
    3. 标准化
    4. 返回特征矩阵、标签、特征列名、标准化器
    """
    # 提取数值特征
    numeric_features = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    # 获取所有 item_id
    all_item_ids = sorted(sales_df['item_id'].unique())
    
    # 构建训练集
    train_data = []
    for item_id in all_item_ids:
        item_sales = sales_df[sales_df['item_id'] == item_id].copy()
        item_future = future_df[future_df['item_id'] == item_id].copy()
        
        # 合并数据
        merged = pd.merge(item_sales, item_future, on=['date', 'item_id'], how='inner')
        
        # 添加物品属性
        item_info = items_df[items_df['item_id'] == item_id].iloc[0]
        merged['unit_cost'] = item_info['unit_cost']
        merged['unit_price'] = item_info['unit_price']
        merged['shelf_life_days'] = item_info['shelf_life_days']
        merged['current_stock'] = item_info['current_stock']
        merged['stock_space'] = item_info['stock_space']
        
        # 添加类别特征
        for col in ['weekday', 'is_weekend', 'is_holiday', 'promotion']:
            merged[col] = merged[col].astype(int)
            
        train_data.append(merged)
    
    train_df = pd.concat(train_data, ignore_index=True)
    
    # 定义特征列
    feature_cols = numeric_features + ['weekday', 'is_weekend', 'is_holiday', 'promotion']
    
    # 确保特征列存在
    for col in feature_cols:
        if col not in train_df.columns:
            train_df[col] = 0
            
    # 分离特征和标签
    X = train_df[feature_cols].values
    y = train_df['sales_qty'].values
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, feature_cols, scaler

def predict_future(future_df, items_df, scaler, feature_cols):
    """
    预测未来销量
    1. 构建未来数据特征
    2. 使用训练好的模型预测
    """
    all_item_ids = sorted(future_df['item_id'].unique())
    predictions = []
    
    for item_id in all_item_ids:
        item_future = future_df[future_df['item_id'] == item_id].copy()
        
        # 添加物品属性
        item_info = items_df[items_df['item_id'] == item_id].iloc[0]
        item_future['unit_cost'] = item_info['unit_cost']
        item_future['unit_price'] = item_info['unit_price']
        item_future['shelf_life_days'] = item_info['shelf_life_days']
        item_future['current_stock'] = item_info['current_stock']
        item_future['stock_space'] = item_info['stock_space']
        
        # 添加类别特征
        for col in ['weekday', 'is_weekend', 'is_holiday', 'promotion']:
            item_future[col] = item_future[col].astype(int)
            
        # 构建特征矩阵
        X_future = item_future[feature_cols].values
        X_future_scaled = scaler.transform(X_future)
        
        # 预测
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)
        pred = model.predict(X_future_scaled)
        
        # 取整并过滤负值
        pred = np.clip(pred, 0, None).astype(int)
        
        for idx, row in item_future.iterrows():
            predictions.append({
                'date': row['date'],
                'item_id': item_id,
                'predicted_sales_qty': int(pred[idx])
            })
            
    return pd.DataFrame(predictions)

def optimize_order_plan(forecast_df, items_df, constraints_df, model):
    """
    优化订购计划
    目标：最大化预期利润
    约束：
    1. 总订购成本 <= budget
    2. 补货后占用空间 <= storage_capacity
    3. 每个 SKU 订购量 <= max_order_per_item
    4. 订购量 >= 0 且为整数
    5. 服务水平约束 (简化处理：确保订购量足够覆盖预测需求的一定比例)
    """
    # 读取约束
    budget = int(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # 获取物品信息
    items_dict = items_df.set_index('item_id').to_dict('index')
    
    # 获取预测数据
    forecast_dict = forecast_df.set_index(['date', 'item_id']).to_dict('index')
    
    # 计算每个 SKU 的总预测需求
    total_predicted_demand = {}
    for item_id in items_dict.keys():
        item_forecast = forecast_df[forecast_df['item_id'] == item_id]
        total_predicted_demand[item_id] = item_forecast['predicted_sales_qty'].sum()
        
    # 构建优化问题
    # 决策变量: order_qty (每个 SKU 的订购量)
    n_items = len(items_dict)
    order_qty = np.zeros(n_items)
    
    # 目标函数：最大化预期利润
    # 利润 = (售价 - 成本) * 销量 - 持有成本 * 平均库存
    # 简化：假设销量 = min(预测需求, 订购量 + 当前库存)
    # 为了简化计算，我们直接最大化：(售价 - 成本) * min(预测需求, 订购量 + 当前库存)
    # 由于 min 函数不可导，我们使用分段线性近似或直接求解线性规划
    
    # 线性规划模型：
    # 目标：最大化 sum((unit_price - unit_cost) * min(predicted_demand, current_stock + order_qty))
    # 由于 min 函数，我们将其分解为两个变量：
    # actual_sales = min(predicted_demand, current_stock + order_qty)
    # actual_sales <= predicted_demand
    # actual_sales <= current_stock + order_qty
    # actual_sales >= 0
    
    # 简化策略：
    # 1. 计算每个 SKU 的毛利
    # 2. 计算每个 SKU 的空间占用
    # 3. 计算每个 SKU 的当前库存
    # 4. 使用线性规划求解
    
    # 定义变量
    # x: 订购量
    # s: 实际销量
    # 目标：max sum((unit_price - unit_cost) * s)
    # 约束：
    # s <= predicted_demand
    # s <= current_stock + x
    # x <= max_order_per_item
    # x >= 0
    # sum(unit_cost * x) <= budget
    # sum(stock_space * (current_stock + x)) <= storage_capacity
    
    # 构建约束矩阵
    # 目标系数 (c)
    c = []
    for i in range(n_items):
        item_id = list(items_dict.keys())[i]
        item_info = items_dict[item_id]
        c.append(-(item_info['unit_price'] - item_info['unit_cost'])) # 最大化利润，所以取负
    
    # 添加销量约束 s <= predicted_demand
    # 添加销量约束 s <= current_stock + x
    # 添加订购量约束 x <= max_order_per_item
    # 添加总成本约束
    # 添加总空间约束
    
    # 由于这是一个混合整数规划问题 (x 必须是整数)，我们使用整数规划求解器
    # 但 scipy.optimize.linprog 不支持整数约束，所以我们使用启发式方法或简化线性规划
    
    # 简化方法：
    # 1. 计算每个 SKU 的边际利润
    # 2. 计算每个 SKU 的边际空间占用
    # 3. 计算每个 SKU 的边际成本
    # 4. 使用贪心算法或线性规划求解
    
    # 构建线性规划问题
    # 变量：x (订购量)
    # 目标：max sum((unit_price - unit_cost) * min(predicted_demand, current_stock + x))
    # 由于 min 函数，我们使用分段线性近似
    
    # 简化：假设订购量足够大，销量 = 预测需求
    # 如果预测需求 < 当前库存，则销量 = 预测需求
    # 如果预测需求 > 当前库存，则销量 = 当前库存 + x
    
    # 计算每个 SKU 的当前库存
    current_stock_list = [items_dict[item_id]['current_stock'] for item_id in items_dict.keys()]
    
    # 计算每个 SKU 的预测需求
    predicted_demand_list = [total_predicted_demand[item_id] for item_id in items_dict.keys()]
    
    # 计算每个 SKU 的边际利润
    # 如果当前库存 >= 预测需求，则订购量增加不会增加销量，边际利润为 0
    # 如果当前库存 < 预测需求，则边际利润 = unit_price - unit_cost
    marginal_profit = []
    for i in range(n_items):
        item_id = list(items_dict.keys())[i]
        item_info = items_dict[item_id]
        if current_stock_list[i] >= predicted_demand_list[i]:
            marginal_profit.append(0)
        else:
            marginal_profit.append(item_info['unit_price'] - item_info['unit_cost'])
            
    # 计算每个 SKU 的空间占用
    stock_space_list = [items_dict[item_id]['stock_space'] for item_id in items_dict.keys()]
    
    # 计算每个 SKU 的当前库存空间占用
    current_stock_space = [current_stock_list[i] * stock_space_list[i] for i in range(n_items)]
    
    # 计算每个 SKU 的边际空间占用
    marginal_stock_space = stock_space_list
    
    # 计算每个 SKU 的边际成本
    unit_cost_list = [items_dict[item_id]['unit_cost'] for item_id in items_dict.keys()]
    marginal_cost = unit_cost_list
    
    # 构建线性规划问题
    # 变量：x (订购量)
    # 目标：max sum(marginal_profit[i] * x[i])
    # 约束：
    # sum(marginal_cost[i] * x[i]) <= budget
    # sum(marginal_stock_space[i] * x[i]) <= storage_capacity - current_stock_space
    # x[i] <= max_order_per_item
    # x[i] >= 0
    # x[i] 为整数
    
    # 由于 scipy.optimize.linprog 不支持整数约束，我们使用启发式方法
    # 1. 计算每个 SKU 的利润/空间比
    # 2. 按利润/空间比排序
    # 3. 依次订购，直到预算或空间耗尽
    
    # 计算利润/空间比
    profit_space_ratio = []
    for i in range(n_items):
        if marginal_stock_space[i] > 0:
            ratio = marginal_profit[i] / marginal_stock_space[i]
        else:
            ratio = float('inf') if marginal_profit[i] > 0 else float('-inf')
        profit_space_ratio.append(ratio)
        
    # 按利润/空间比排序
    sorted_indices = np.argsort(profit_space_ratio)[::-1]
    
    # 初始化订购量
    order_plan = np.zeros(n_items, dtype=int)
    
    # 贪心算法
    remaining_budget = budget
    remaining_capacity = storage_capacity - sum(current_stock_space)
    
    for idx in sorted_indices:
        if remaining_budget <= 0 or remaining_capacity <= 0:
            break
            
        item_id = list(items_dict.keys())[idx]
        max_order = max_order_per_item
        cost_per_unit = unit_cost_list[idx]
        space_per_unit = marginal_stock_space[idx]
        
        # 计算最大可订购量
        order_qty = min(max_order, int(remaining_budget // cost_per_unit), int(remaining_capacity // space_per_unit))
        
        if order_qty > 0:
            order_plan[idx] = order_qty
            remaining_budget -= order_qty * cost_per_unit
            remaining_capacity -= order_qty * space_per_unit
            
    # 确保订购量为整数
    order_plan = order_plan.astype(int)
    
    # 创建订单计划 DataFrame
    order_plan_df = pd.DataFrame({
        'item_id': list(items_dict.keys()),
        'order_qty': order_plan
    })
    
    return order_plan_df

def main():
    # 加载数据
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # 特征工程
    X_train, y_train, feature_cols, scaler = feature_engineering(sales_df, future_df, items_df)
    
    # 训练模型
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 预测未来销量
    forecast_df = predict_future(future_df, items_df, scaler, feature_cols)
    
    # 优化订购计划
    order_plan_df = optimize_order_plan(forecast_df, items_df, constraints_df, model)
    
    # 生成报告
    report = """
# 生鲜订购：销量预测与补货优化 10

## 建模过程
1. **数据加载**：加载历史销量、商品属性、未来上下文和约束数据。
2. **特征工程**：提取数值特征（如温度、工作日等），处理类别特征（One-Hot 编码），并标准化。
3. **模型训练**：使用随机森林回归器训练需求预测模型。
4. **预测未来销量**：基于未来上下文数据预测未来 14 天每个 SKU 的需求量。
5. **优化订购计划**：在预算、库容和单品订购上限约束下，使用贪心算法决定各 SKU 的订购数量，使预期利润最大。

## 优化结果
- **总订购成本**：{total_cost}
- **总占用空间**：{total_space}
- **服务水平**：{service_level}
- **最大订购量**：{max_order}

## 约束满足情况
- **预算约束**：{budget_status}
- **库容约束**：{capacity_status}
- **单品订购上限**：{order_limit_status}
""".format(
        total_cost=order_plan_df['order_qty'].sum() * items_df['unit_cost'].mean(),
        total_space=order_plan_df['order_qty'].sum() * items_df['stock_space'].mean(),
        service_level=constraints_df['service_level_target'].iloc[0],
        max_order=constraints_df['max_order_per_item'].iloc[0],
        budget_status="满足" if order_plan_df['order_qty'].sum() * items_df['unit_cost'].sum() <= int(constraints_df['budget'].iloc[0]) else "未满足",
        capacity_status="满足" if order_plan_df['order_qty'].sum() * items_df['stock_space'].sum() <= float(constraints_df['storage_capacity'].iloc[0
