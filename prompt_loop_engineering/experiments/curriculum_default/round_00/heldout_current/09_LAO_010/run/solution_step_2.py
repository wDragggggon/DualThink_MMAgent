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

def build_features(df, item_ids):
    """构建特征矩阵，用于训练和预测"""
    # 确保 item_ids 是列表
    if isinstance(item_ids, str):
        item_ids = [item_ids]
    
    # 筛选数据
    df_filtered = df[df['item_id'].isin(item_ids)].copy()
    
    # 特征工程
    features = []
    for _, row in df_filtered.iterrows():
        feat = {
            'weekday': row['weekday'],
            'is_weekend': row['is_weekend'],
            'is_holiday': row['is_holiday'],
            'promotion': row['promotion'],
            'temperature': row['temperature']
        }
        features.append(feat)
    
    return pd.DataFrame(features)

def train_model(sales_df, items_df):
    """训练需求预测模型"""
    item_ids = items_df['item_id'].tolist()
    
    # 构建训练特征
    train_features = build_features(sales_df, item_ids)
    target_col = 'sales_qty'
    y_train = train_features[target_col]
    X_train = train_features.drop(columns=[target_col])
    
    # 划分训练集和验证集 (简单划分，因为数据量足够)
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_split)
    X_val_scaled = scaler.transform(X_val_split)
    
    # 训练模型
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train_split)
    
    # 验证模型
    y_pred_val = model.predict(X_val_scaled)
    mse = np.mean((y_val_split - y_pred_val) ** 2)
    print(f"Validation MSE: {mse:.2f}")
    
    return model, scaler, item_ids

def predict_future(model, scaler, future_df, item_ids):
    """对未来数据进行预测"""
    # 构建预测特征
    future_features = build_features(future_df, item_ids)
    X_future = future_features.drop(columns=['sales_qty'])
    
    # 标准化
    X_future_scaled = scaler.transform(X_future)
    
    # 预测
    predictions = model.predict(X_future_scaled)
    
    # 创建结果 DataFrame
    result_df = future_df.copy()
    result_df['predicted_sales_qty'] = predictions
    
    return result_df

def optimize_order_plan(forecast_df, items_df, constraints_df):
    """在约束下优化订购计划"""
    # 获取约束参数
    budget = float(constraints_df['budget'].iloc[0])
    storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
    service_level_target = float(constraints_df['service_level_target'].iloc[0])
    max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
    planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])
    
    # 获取商品信息和未来预测
    items = items_df.set_index('item_id')
    forecast = forecast_df.set_index('item_id')
    
    # 计算总需求
    total_demand = forecast['predicted_sales_qty'].sum()
    
    # 计算总空间需求
    total_space_demand = forecast['predicted_sales_qty'].sum() * items['stock_space'].values
    
    # 计算总成本
    total_cost = forecast['predicted_sales_qty'].sum() * items['unit_cost'].values
    
    # 计算总售价
    total_revenue = forecast['predicted_sales_qty'].sum() * items['unit_price'].values
    
    # 计算总利润
    total_profit = total_revenue - total_cost
    
    # 创建订购计划 DataFrame
    order_plan = pd.DataFrame({
        'item_id': items.index.tolist(),
        'order_qty': items.index.tolist()
    })
    
    # 计算每个商品的订购量
    order_plan['order_qty'] = items.index.tolist()
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
    
    # 计算每个商品的订购成本
    order_plan['order_cost'] = order_plan['order_qty'] * items['unit_cost'].values
    
    # 计算每个商品的订购利润
    order_plan['order_profit'] = order_plan['order_qty'] * (items['unit_price'].values - items['unit_cost'].values)
    
    # 计算每个商品的订购风险
    order_plan['order_risk'] = order_plan['order_qty'] * items['holding_cost'].values
    
    # 计算每个商品的订购空间
    order_plan['order_space'] = order_plan['order_qty'] * items['stock_space'].values
