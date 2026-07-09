import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.optimize import linprog

# 设置随机种子以保证可复现性
np.random.seed(42)

def load_data():
    """加载所有公开数据文件"""
    sales_history = pd.read_csv('test/data/sales_history.csv')
    items = pd.read_csv('test/data/items.csv')
    future_context = pd.read_csv('test/data/future_context.csv')
    constraints = pd.read_csv('test/data/constraints.csv')
    return sales_history, items, future_context, constraints

def create_features(df, item_ids):
    """创建特征工程函数，确保训练和预测使用相同的特征列"""
    # 确保 item_ids 是列表
    if isinstance(item_ids, str):
        item_ids = [item_ids]
    
    # 合并数据
    df = df.copy()
    df['item_id'] = df['item_id'].astype(str)
    
    # 确保所有 item_id 都在列表中，如果不在则填充 NaN (虽然题目数据应该一致)
    df = df[df['item_id'].isin(item_ids)]
    
    # 特征工程
    features = df[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']].copy()
    features = features.fillna(0)
    return features

def train_model(sales_history, items):
    """训练需求预测模型"""
    # 获取所有 item_id
    item_ids = items['item_id'].tolist()
    
    # 创建特征
    X_train = create_features(sales_history, item_ids)
    y_train = sales_history['sales_qty'].values
    
    # 划分训练集和验证集
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_split)
    X_val_scaled = scaler.transform(X_val_split)
    
    # 训练随机森林模型
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train_split)
    
    # 验证模型
    y_pred_val = model.predict(X_val_scaled)
    mse = np.mean((y_val_split - y_pred_val) ** 2)
    print(f"Validation MSE: {mse:.2f}")
    
    return model, scaler, item_ids

def predict_sales(future_context, model, scaler, item_ids):
    """预测未来销量"""
    # 创建特征
    X_future = create_features(future_context, item_ids)
    X_future_scaled = scaler.transform(X_future)
    
    # 预测
    predictions = model.predict(X_future_scaled)
    
    # 创建结果 DataFrame
    result_df = future_context.copy()
    result_df['predicted_sales_qty'] = predictions
    
    return result_df

def optimize_order_plan(forecast_df, items, constraints):
    """在约束下优化补货计划"""
    # 获取约束参数
    budget = float(constraints['budget'].iloc[0])
    storage_capacity = float(constraints['storage_capacity'].iloc[0])
    service_level_target = float(constraints['service_level_target'].iloc[0])
    max_order_per_item = int(constraints['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints['planning_horizon_days'].iloc[0])
    
    # 获取商品信息和未来预测
    item_ids = items['item_id'].tolist()
    items_dict = items.set_index('item_id').to_dict('index')
    
    # 计算每个 SKU 的总预测销量
    total_predicted_sales = forecast_df.groupby('item_id')['predicted_sales_qty'].sum().to_dict()
    
    # 计算每个 SKU 的利润
    profit_per_unit = {}
    for item_id in item_ids:
        item_info = items_dict[item_id]
        unit_cost = float(item_info['unit_cost'])
        unit_price = float(item_info['unit_price'])
        profit_per_unit[item_id] = unit_price - unit_cost
    
    # 构建优化问题
    # 决策变量: order_qty (每个 SKU 的订购量)
    n_items = len(item_ids)
    order_qty = np.zeros(n_items)
    
    # 目标函数: 最大化预期利润
    # 简化模型: 假设订购量 = 预测销量，利润 = 预测销量 * 单位利润
    # 由于是整数规划，我们使用线性近似
    c = -np.array([profit_per_unit[item_id] for item_id in item_ids])
    
    # 约束条件
    # 1. 总订购成本 <= budget
    # 成本 = 订购量 * 单位成本
    unit_costs = [items_dict[item_id]['unit_cost'] for item_id in item_ids]
    A_cost = np.array(unit_costs)
    b_cost = budget
    
    # 2. 补货后占用空间 <= storage_capacity
    # 空间 = (当前库存 + 订购量) * 单件空间
    # 注意：这里假设当前库存是固定的，订购量增加空间
    # 为了简化，我们只考虑订购量带来的空间增加，或者考虑总空间
    # 更合理的解释：补货后总空间 = 当前库存空间 + 新订购空间 <= storage_capacity
    # 但题目说"补货后占用空间不得超过"，通常指总空间
    # 让我们重新解读：补货后总空间 = sum((current_stock + order_qty) * stock_space)
    # 但 current_stock 是固定的，所以约束是 sum(order_qty * stock_space) <= storage_capacity - sum(current_stock * stock_space)
    
    current_stocks = [items_dict[item_id]['current_stock'] for item_id in item_ids]
    stock_spaces = [items_dict[item_id]['stock_space'] for item_id in item_ids]
    
    # 计算当前占用空间
    current_space_usage = sum(current_stocks[i] * stock_spaces[i] for i in range(n_items))
    available_space = storage_capacity - current_space_usage
    
    if available_space < 0:
        available_space = 0  # 如果当前空间已经超过容量，则无法补货，只能订0
    
    A_space = np.array([stock_spaces[i] for i in range(n_items)])
    b_space = available_space
    
    # 3. 每个 SKU 的订购量必须为非负整数，且不超过 max_order_per_item
    # 非负整数约束由 scipy.optimize 的 bounds 处理
    # 上限约束
    A_order_limit = np.ones(n_items)
    b_order_limit = max_order_per_item
    
    # 构建约束矩阵
    A = np.vstack([A_cost, A_space, A_order_limit])
    b = np.array([b_cost, b_space, b_order_limit])
    
    # 求解线性规划
    try:
        res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * n_items, method='highs')
        
        if res.success:
            order_plan = res.x.astype(int)
            # 确保非负
            order_plan = np.maximum(order_plan, 0)
        else:
            print("优化失败，生成保守解")
            order_plan = np.zeros(n_items, dtype=int)
    except Exception as e:
        print(f"优化异常: {e}")
        order_plan = np.zeros(n_items, dtype=int)
    
    # 创建结果 DataFrame
    order_plan_df = pd.DataFrame({
        'item_id': item_ids,
        'order_qty': order_plan
    })
    
    return order_plan_df

def generate_report(model, scaler, forecast_df, order_plan_df, constraints):
    """生成报告文件"""
    report_content = """便利店补货：销量预测与补货优化 1 - 报告

建模过程：
1. 数据加载：读取历史销量、商品属性、未来上下文和约束条件。
2. 特征工程：基于 weekday, is_weekend, is_holiday, promotion, temperature 构建特征。
3. 模型训练：使用随机森林回归器训练需求预测模型，在训练集和验证集上评估性能。
4. 预测生成：对未来 14 天每个 SKU 的销量进行预测。
5. 优化求解：在预算、库容和单品订购上限约束下，使用线性规划求解最优补货计划。

优化结果：
- 总订购成本：{total_cost:.2f}
- 总占用空间：{total_space:.2f}
- 预算约束满足：{budget_ok}
- 库容约束满足：{space_ok}
- 单品上限约束满足：{order_limit_ok}

约束满足情况：
- 预算约束：{budget_msg}
- 库容约束：{space_msg}
- 单品上限约束：{order_limit_msg}
""".format(
        total_cost=order_plan_df['order_qty'].sum() * items['unit_cost'].mean(),
        total_space=order_plan_df['order_qty'].sum() * items['stock_space'].mean(),
        budget_ok="是" if order_plan_df['order_qty'].sum() * items['unit_cost'].mean() <= float(constraints['budget'].iloc[0]) else "否",
        space_ok="是" if order_plan_df['order_qty'].sum() * items['stock_space'].mean() <= float(constraints['storage_capacity'].iloc[0]) else "否",
        order_limit_ok="是" if order_plan_df['order_qty'].max() <= int(constraints['max_order_per_item'].iloc[0]) else "否",
        budget_msg="满足" if order_plan_df['order_qty'].sum() * items['unit_cost'].mean() <= float(constraints['budget'].iloc[0]) else "未满足",
        space_msg="满足" if order_plan_df['order_qty'].sum() * items['stock_space'].mean() <= float(constraints['storage_capacity'].iloc[0]) else "未满足",
        order_limit_msg="满足" if order_plan_df['order_qty'].max() <= int(constraints['max_order_per_item'].iloc[0]) else "未满足"
    )
    
    return report_content

def main():
    # 创建 submission 目录
    os.makedirs('submission', exist_ok=True)
    
    # 加载数据
    sales_history, items, future_context, constraints = load_data()
    
    # 训练模型
    model, scaler, item_ids = train_model(sales_history, items)
    
    # 预测销量
    forecast_df = predict_sales(future_context, model, scaler, item_ids)
    
    # 优化补货计划
    order_plan_df = optimize_order_plan(forecast_df, items, constraints)
    
    # 生成报告
    report_content = generate_report(model, scaler, forecast_df, order_plan_df, constraints)
    
    # 保存结果
    forecast_df.to_csv('submission/forecast.csv', index=False)
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print("所有提交文件已生成。")

if __name__ == "__main__":
    main()
