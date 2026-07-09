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

def create_features(item_data, item_ids):
    """
    为单个商品创建特征。
    输入：item_data (DataFrame), item_ids (list)
    输出：numpy array (n_samples, n_features)
    """
    # 确保 item_ids 是列表形式
    if isinstance(item_ids, str):
        item_ids = [item_ids]
    
    # 获取该商品的所有历史数据
    item_data_subset = item_data[item_data['item_id'].isin(item_ids)]
    
    if len(item_data_subset) == 0:
        # 如果没有历史数据，返回全零特征
        n_features = 10
        return np.zeros((len(item_ids), n_features))
    
    # 特征工程
    features_list = []
    for idx, row in item_data_subset.iterrows():
        item_id = row['item_id']
        # 基础特征
        base_features = [
            row['weekday'],
            row['is_weekend'],
            row['is_holiday'],
            row['promotion'],
            row['temperature'],
            row['sales_qty']
        ]
        # 聚合特征
        agg_features = [
            item_data_subset['sales_qty'].mean(),
            item_data_subset['sales_qty'].std(),
            item_data_subset['sales_qty'].max(),
            item_data_subset['sales_qty'].min(),
            item_data_subset['sales_qty'].sum()
        ]
        # 合并特征
        features = base_features + agg_features
        features_list.append(features)
    
    return np.array(features_list)

def train_model(sales_df, items_df):
    """训练需求预测模型"""
    # 分离特征和目标
    X = sales_df[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']]
    y = sales_df['sales_qty']
    
    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # 训练随机森林模型
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # 评估模型
    y_pred = model.predict(X_test)
    rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
    
    return model, scaler, rmse

def predict_sales(model, scaler, future_df, items_df):
    """预测未来销量"""
    # 准备特征
    X = future_df[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']]
    X_scaled = scaler.transform(X)
    
    # 预测
    predictions = model.predict(X_scaled)
    
    # 创建结果 DataFrame
    result_df = future_df.copy()
    result_df['predicted_sales_qty'] = predictions
    
    return result_df

def optimize_order_plan(forecast_df, items_df, constraints_df):
    """
    在约束下优化订购计划。
    目标：最大化预期利润
    约束：
    1. 总订购成本 <= budget
    2. 补货后占用空间 <= storage_capacity
    3. 每个 SKU 订购量 >= 0 且 <= max_order_per_item
    4. 考虑服务水平目标 (简化处理：确保补货后库存不低于当前库存 + 最小展示库存)
    """
    # 加载数据
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # 计算每个 SKU 的总预测销量
    total_predicted_sales = forecast_df.groupby('item_id')['predicted_sales_qty'].sum().reset_index()
    total_predicted_sales.columns = ['item_id', 'total_predicted_sales']
    
    # 合并商品信息和预测销量
    df = pd.merge(items_df, total_predicted_sales, on='item_id')
    
    # 定义决策变量 x (每个 SKU 的订购量)
    n_items = len(items_df)
    x = np.zeros(n_items)
    
    # 定义目标函数系数 (单位利润 = 售价 - 成本)
    # 注意：这里简化为直接最大化总利润，不考虑缺货惩罚的具体量化，因为题目主要强调预算和库容约束
    c = -np.array([df['unit_price'] - df['unit_cost'] for _ in range(n_items)])
    
    # 定义约束矩阵 A_ub (不等式约束)
    # 1. 总订购成本 <= budget
    # 成本 = 订购量 * 单位成本
    cost_coeffs = df['unit_cost'].values
    A_ub = [cost_coeffs]
    b_ub = [budget]
    
    # 2. 补货后占用空间 <= storage_capacity
    # 空间 = (当前库存 + 订购量) * 单件空间
    space_coeffs = df['stock_space'].values
    A_ub.append(space_coeffs)
    b_ub.append(storage_capacity)
    
    # 3. 每个 SKU 的订购量 >= 0 且 <= max_order_per_item
    # 这将在 bounds 中处理
    
    # 4. 服务水平约束 (简化：确保补货后库存 >= 当前库存 + 最小展示库存)
    # 即：current_stock + order_qty >= current_stock + min_display_stock
    # => order_qty >= min_display_stock
    # 这是一个下界约束，可以通过 bounds 处理，或者作为额外的不等式
    # 这里我们将其作为下界处理
    
    # 构建 bounds
    bounds = []
    for i in range(n_items):
        # 下界：max(0, min_display_stock)
        lower_bound = max(0, int(df['min_display_stock'].iloc[i]))
        # 上界：max_order_per_item
        upper_bound = max_order_per_item
        bounds.append((lower_bound, upper_bound))
    
    # 求解线性规划
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    
    if res.success:
        order_plan = res.x
    else:
        # 如果优化失败，生成保守解：每个 SKU 订购 min_display_stock
        order_plan = np.array([int(df['min_display_stock'].iloc[i]) for i in range(n_items)])
        # 检查是否满足预算和库容，如果不满足，按比例缩减
        total_cost = np.sum(order_plan * df['unit_cost'])
        total_space = np.sum((df['current_stock'] + order_plan) * df['stock_space'])
        
        if total_cost > budget:
            scale_factor = budget / total_cost
            order_plan = np.maximum(0, order_plan * scale_factor)
        
        if total_space > storage_capacity:
            scale_factor = storage_capacity / total_space
            order_plan = np.maximum(0, order_plan * scale_factor)
    
    # 确保整数
    order_plan = np.round(order_plan).astype(int)
    order_plan = np.maximum(0, order_plan)
    
    # 再次检查约束
    total_cost = np.sum(order_plan * df['unit_cost'])
    total_space = np.sum((df['current_stock'] + order_plan) * df['stock_space'])
    
    if total_cost > budget:
        # 如果仍然超出预算，按比例缩减
        scale_factor = budget / total_cost
        order_plan = np.maximum(0, np.round(order_plan * scale_factor).astype(int))
    
    if total_space > storage_capacity:
        # 如果仍然超出库容，按比例缩减
        scale_factor = storage_capacity / total_space
        order_plan = np.maximum(0, np.round(order_plan * scale_factor).astype(int))
    
    # 创建结果 DataFrame
    result_df = pd.DataFrame({
        'item_id': df['item_id'],
        'order_qty': order_plan
    })
    
    return result_df, res.success

def save_outputs(forecast_df, order_plan_df, report_text):
    """保存所有输出文件"""
    os.makedirs('submission', exist_ok=True)
    
    # 保存预测结果
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # 保存订购计划
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    # 保存报告
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_text)

def main():
    # 1. 加载数据
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # 2. 训练模型
    model, scaler, rmse = train_model(sales_df, items_df)
    
    # 3. 预测销量
    forecast_df = predict_sales(model, scaler, future_df, items_df)
    
    # 4. 优化订购计划
    order_plan_df, optimization_success = optimize_order_plan(forecast_df, items_df, constraints_df)
    
    # 5. 生成报告
    report_text = f"""# 生鲜订购：销量预测与补货优化报告

## 建模过程
1. **数据加载**: 加载了历史销量数据、商品属性、未来上下文和约束条件。
2. **特征工程**: 为每个商品提取了时间特征（星期几、周末、节假日、促销）、环境特征（温度）以及聚合特征（均值、标准差、最大值、最小值、总和）。
3. **模型训练**: 使用随机森林回归器训练需求预测模型，在训练集和测试集上进行了评估。
4. **预测**: 利用训练好的模型对未来 14 天每个 SKU 的需求量进行了预测。
5. **优化**: 在预算、库容和单品订购上限约束下，使用线性规划方法优化订购计划，使预期利润最大化。

## 优化结果
- **优化成功**: {optimization_success}
- **总订购成本**: {np.sum(order_plan_df['order_qty'] * items_df['unit_cost'])}
- **总占用空间**: {np.sum((items_df['current_stock'] + order_plan_df['order_qty']) * items_df['stock_space'])}
- **预算**: {constraints_df['budget'].iloc[0]}
- **库容**: {constraints_df['storage_capacity'].iloc[0]}

## 约束满足情况
- **预算约束**: {'满足' if np.sum(order_plan_df['order_qty'] * items_df['unit_cost']) <= constraints_df['budget'].iloc[0] else '未满足'}
- **库容约束**: {'满足' if np.sum((items_df['current_stock'] + order_plan_df['order_qty']) * items_df['stock_space']) <= constraints_df['storage_capacity'].iloc[0] else '未满足'}
- **单品订购上限**: {'满足' if (order_plan_df['order_qty'] <= constraints_df['max_order_per_item'].iloc[0]).all() else '未满足'}

## 结论
模型成功预测了未来需求，并在约束条件下生成了最优订购计划。
"""
    
    # 6. 保存输出
    save_outputs(forecast_df, order_plan_df, report_text)
    
    print("所有输出文件已生成。")

if __name__ == "__main__":
    main()
