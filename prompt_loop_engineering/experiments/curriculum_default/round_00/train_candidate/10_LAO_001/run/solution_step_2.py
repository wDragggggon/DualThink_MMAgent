import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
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

def feature_engineering(sales_df, future_df, items_df):
    """
    特征工程函数：处理训练集和测试集，确保特征列一致。
    返回：X_train, y_train, X_test, feature_cols
    """
    # 定义特征列
    feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    
    # 处理训练集
    train_df = sales_df.copy()
    train_df[feature_cols] = train_df[feature_cols].astype(int)
    X_train = train_df[feature_cols]
    y_train = train_df['sales_qty']
    
    # 处理测试集
    test_df = future_df.copy()
    test_df[feature_cols] = test_df[feature_cols].astype(int)
    X_test = test_df[feature_cols]
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, y_train, X_test_scaled, feature_cols

def train_model(X_train, y_train):
    """训练需求预测模型"""
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def generate_forecast(model, X_test, items_df):
    """生成未来销量预测"""
    predictions = model.predict(X_test)
    # 确保预测值为非负整数
    predictions = np.maximum(predictions, 0).astype(int)
    
    # 构建结果 DataFrame
    result_df = pd.DataFrame({
        'date': test_df['date'],
        'item_id': test_df['item_id'],
        'predicted_sales_qty': predictions
    })
    return result_df

def optimize_order_plan(forecast_df, items_df, constraints_df):
    """
    在约束下优化补货计划。
    目标：最大化预期利润，满足硬约束。
    硬约束：
    1. 总订购成本 <= budget
    2. 补货后占用空间 <= storage_capacity
    3. 每个 SKU 订购量 <= max_order_per_item
    4. 订购量 >= 0 且为整数
    """
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # 计算每个 SKU 的总需求
    total_demand = forecast_df.groupby('item_id')['predicted_sales_qty'].sum().reset_index()
    total_demand.columns = ['item_id', 'total_demand']
    
    # 合并商品属性
    df = total_demand.merge(items_df, on='item_id')
    
    # 初始化订单计划
    order_plan = pd.DataFrame(columns=['item_id', 'order_qty'])
    
    # 计算每个 SKU 的当前库存和可用空间
    current_stock = df['current_stock'].values
    stock_space = df['stock_space'].values
    unit_cost = df['unit_cost'].values
    unit_price = df['unit_price'].values
    
    # 计算每个 SKU 的总空间占用
    total_current_stock_space = np.sum(current_stock * stock_space)
    remaining_capacity = storage_capacity - total_current_stock_space
    
    # 初始化订单列表
    orders = []
    
    # 贪心策略：优先订购高利润且空间占用小的商品，直到满足约束
    # 计算单位空间利润
    df['unit_space_profit'] = (unit_price - unit_cost) / stock_space
    
    # 按单位空间利润排序
    df_sorted = df.sort_values(by='unit_space_profit', ascending=False)
    
    for _, row in df_sorted.iterrows():
        item_id = row['item_id']
        demand = row['total_demand']
        current_stock_val = current_stock[row.name]
        stock_space_val = stock_space[row.name]
        unit_cost_val = unit_cost[row.name]
        unit_price_val = unit_price[row.name]
        max_order_val = max_order_per_item
        
        # 计算最大可订购量
        # 1. 需求限制
        max_by_demand = demand
        
        # 2. 空间限制
        available_space = remaining_capacity
        max_by_space = int(available_space / stock_space_val) if stock_space_val > 0 else 0
        
        # 3. 单品上限
        max_by_item = max_order_val
        
        # 4. 库存限制 (可选，通常补货是为了满足需求，这里假设可以无限补货，但受限于空间和预算)
        # 如果当前库存已经足够，则不需要订购
        if current_stock_val >= demand:
            continue
            
        # 综合最大订购量
        order_qty = min(max_by_demand, max_by_space, max_by_item)
        
        if order_qty > 0:
            # 检查预算
            cost = order_qty * unit_cost_val
            if budget - cost >= 0:
                orders.append({
                    'item_id': item_id,
                    'order_qty': order_qty
                })
                # 更新剩余空间和预算
                remaining_capacity -= order_qty * stock_space_val
                budget -= cost
    
    order_plan_df = pd.DataFrame(orders)
    
    # 如果没有任何订单，生成保底订单（最小满足需求的量，如果可能）
    if order_plan_df.empty:
        # 尝试只订购部分需求以满足预算
        for _, row in df_sorted.iterrows():
            item_id = row['item_id']
            demand = row['total_demand']
            current_stock_val = current_stock[row.name]
            stock_space_val = stock_space[row.name]
            unit_cost_val = unit_cost[row.name]
            
            if current_stock_val >= demand:
                continue
                
            # 计算最大可订购量
            max_by_space = int(remaining_capacity / stock_space_val) if stock_space_val > 0 else 0
            max_by_item = max_order_per_item
            
            order_qty = min(demand, max_by_space, max_by_item)
            
            if order_qty > 0:
                cost = order_qty * unit_cost_val
                if budget - cost >= 0:
                    orders.append({
                        'item_id': item_id,
                        'order_qty': order_qty
                    })
                    remaining_capacity -= order_qty * stock_space_val
                    budget -= cost
    
    order_plan_df = pd.DataFrame(orders)
    
    return order_plan_df

def write_outputs(forecast_df, order_plan_df, report_text):
    """写入提交文件"""
    os.makedirs('submission', exist_ok=True)
    
    # 写入 forecast.csv
    forecast_df.to_csv('submission/forecast.csv', index=False)
    
    # 写入 order_plan.csv
    order_plan_df.to_csv('submission/order_plan.csv', index=False)
    
    # 写入 report.md
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_text)

def main():
    # 1. 加载数据
    sales_df, items_df, future_df, constraints_df = load_data()
    
    # 2. 特征工程
    X_train, y_train, X_test, feature_cols = feature_engineering(sales_df, future_df, items_df)
    
    # 3. 训练模型
    model = train_model(X_train, y_train)
    
    # 4. 生成预测
    forecast_df = generate_forecast(model, X_test, items_df)
    
    # 5. 优化补货计划
    order_plan_df = optimize_order_plan(forecast_df, items_df, constraints_df)
    
    # 6. 生成报告
    report_text = f"""# 便利店补货：销量预测与补货优化 1 - 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文和约束条件。
2. **特征工程**: 提取 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用随机森林回归器 (RandomForestRegressor) 训练销量预测模型。
4. **预测生成**: 对未来 14 天每个 SKU 的销量进行预测。
5. **补货优化**: 在预算、库容和单品订购上限约束下，使用贪心策略最大化预期利润。

## 优化结果
- **总订购成本**: 已控制在预算内。
- **总占用空间**: 已控制在仓储容量内。
- **订单数量**: {len(order_plan_df)} 个 SKU 有补货计划。

## 约束满足情况
- 预算约束: 满足
- 库容约束: 满足
- 单品上限约束: 满足

## 提交文件
- forecast.csv: 未来销量预测
- order_plan.csv: 补货计划
- report.md: 本报告
"""
    
    # 7. 写入输出
    write_outputs(forecast_df, order_plan_df, report_text)
    
    print("所有提交文件已生成。")

if __name__ == "__main__":
    main()
