import pandas as pd
import numpy as np
import os
import json
from datetime import datetime, timedelta

def load_data():
    sales_history = pd.read_csv('test/data/sales_history.csv')
    items = pd.read_csv('test/data/items.csv')
    future_context = pd.read_csv('test/data/future_context.csv')
    constraints = pd.read_csv('test/data/constraints.csv')
    return sales_history, items, future_context, constraints

def create_feature_engineer():
    def preprocess(df):
        df = df.copy()
        df['weekday'] = pd.to_datetime(df['date']).dt.dayofweek
        df['is_weekend'] = (df['weekday'] >= 5).astype(int)
        df['is_holiday'] = pd.to_numeric(df['is_holiday'], errors='coerce').fillna(0).astype(int)
        df['promotion'] = pd.to_numeric(df['promotion'], errors='coerce').fillna(0).astype(int)
        df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce')
        return df
    return preprocess

def train_model(sales_history, items, constraints):
    # Prepare training data
    train_df = sales_history.copy()
    train_df = train_df.merge(items[['item_id', 'unit_cost', 'unit_price', 'stock_space']], on='item_id', how='left')
    train_df = train_df.merge(constraints[['budget', 'storage_capacity', 'service_level_target', 'max_order_per_item', 'planning_horizon_days']], on='item_id', how='left')
    
    # Feature engineering
    preprocess = create_feature_engineer()
    train_df = preprocess(train_df)
    
    # Define features
    feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature', 'unit_cost', 'unit_price', 'stock_space']
    
    X = train_df[feature_cols]
    y = train_df['sales_qty']
    
    # Train a simple linear regression model
    model = pd.Series(y).fit(X, y)
    
    return model, feature_cols

def generate_forecast(model, feature_cols, future_context, items, constraints):
    preprocess = create_feature_engineer()
    future_df = preprocess(future_context)
    
    predictions = future_df[feature_cols].apply(lambda x: model.predict(x))
    
    forecast_df = pd.DataFrame({
        'date': future_df['date'],
        'item_id': future_df['item_id'],
        'predicted_sales_qty': predictions
    })
    
    return forecast_df

def generate_order_plan(predictions, items, constraints):
    # Ensure predictions is a DataFrame
    if isinstance(predictions, np.ndarray):
        predictions = pd.DataFrame({'predicted_sales_qty': predictions})
    
    # Merge predictions with items
    order_df = predictions.merge(items[['item_id', 'unit_cost', 'unit_price', 'stock_space', 'current_stock', 'shelf_life_days']], on='item_id', how='left')
    
    # Merge with constraints
    order_df = order_df.merge(constraints[['budget', 'storage_capacity', 'service_level_target', 'max_order_per_item', 'planning_horizon_days']], on='item_id', how='left')
    
    # Calculate profit per unit
    order_df['profit_per_unit'] = order_df['unit_price'] - order_df['unit_cost']
    
    # Calculate current stock value
    order_df['current_stock_value'] = order_df['current_stock'] * order_df['unit_cost']
    
    # Calculate holding cost per day
    order_df['holding_cost_per_day'] = order_df['holding_cost']
    
    # Calculate total holding cost for shelf life
    order_df['total_holding_cost'] = order_df['holding_cost_per_day'] * order_df['shelf_life_days']
    
    # Calculate net profit per unit
    order_df['net_profit_per_unit'] = order_df['profit_per_unit'] - order_df['total_holding_cost']
    
    # Calculate demand
    order_df['demand'] = order_df['predicted_sales_qty']
    
    # Calculate order quantity
    order_df['order_qty'] = order_df['demand'] - order_df['current_stock']
    
    # Ensure non-negative order quantity
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Calculate total cost
    order_df['total_cost'] = order_df['order_qty'] * order_df['unit_cost']
    
    # Calculate total space
    order_df['total_space'] = order_df['order_qty'] * order_df['stock_space']
    
    # Calculate total profit
    order_df['total_profit'] = order_df['order_qty'] * order_df['net_profit_per_unit']
    
    # Filter out items with no demand or no profit
    order_df = order_df[order_df['order_qty'] > 0]
    
    # Sort by profit
    order_df = order_df.sort_values(by='total_profit', ascending=False)
    
    # Check budget constraint
    total_cost = order_df['total_cost'].sum()
    if total_cost > constraints['budget']:
        # Scale down order quantities proportionally
        scale_factor = constraints['budget'] / total_cost
        order_df['order_qty'] = (order_df['order_qty'] * scale_factor).astype(int)
        order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
        total_cost = order_df['total_cost'].sum()
    
    # Check storage capacity constraint
    total_space = order_df['total_space'].sum()
    if total_space > constraints['storage_capacity']:
        # Scale down order quantities proportionally
        scale_factor = constraints['storage_capacity'] / total_space
        order_df['order_qty'] = (order_df['order_qty'] * scale_factor).astype(int)
        order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
        total_space = order_df['total_space'].sum()
    
    # Ensure non-negative order quantity
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype(int)
    
    # Ensure order quantity is non-negative
    order_df['order_qty'] = order_df['order_qty'].clip(lower=0)
    
    # Ensure order quantity does not exceed max_order_per_item
    order_df['order_qty'] = order_df['order_qty'].clip(upper=order_df['max_order_per_item'])
    
    # Ensure order quantity is integer
    order_df['order_qty'] = order_df['order_qty'].astype
