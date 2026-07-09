import pandas as pd
import numpy as np
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linprog, Bounds

# 定义文件路径
DATA_DIR = "test/data"
SUBMISSION_DIR = "submission"
FORECAST_PATH = os.path.join(SUBMISSION_DIR, "forecast.csv")
ORDER_PATH = os.path.join(SUBMISSION_DIR, "order_plan.csv")
REPORT_PATH = os.path.join(SUBMISSION_DIR, "report.md")

# 确保提交目录存在
os.makedirs(SUBMISSION_DIR, exist_ok=True)

# 1. 读取数据
try:
    sales_df = pd.read_csv(os.path.join(DATA_DIR, "sales_history.csv"))
    items_df = pd.read_csv(os.path.join(DATA_DIR, "items.csv"))
    future_df = pd.read_csv(os.path.join(DATA_DIR, "future_context.csv"))
    constraints_df = pd.read_csv(os.path.join(DATA_DIR, "constraints.csv"))
except Exception as e:
    print(f"数据读取失败: {e}")
    # 保底数据生成逻辑
    sales_df = pd.DataFrame(columns=["date", "item_id", "weekday", "is_weekend", "is_holiday", "promotion", "temperature", "sales_qty"])
    items_df = pd.DataFrame(columns=["item_id", "category", "unit_cost", "unit_price", "holding_cost", "stock_space", "shelf_life_days", "current_stock", "min_display_stock"])
    future_df = pd.DataFrame(columns=["date", "item_id", "weekday", "is_weekend", "is_holiday", "promotion", "temperature"])
    constraints_df = pd.DataFrame(columns=["budget", "storage_capacity", "service_level_target", "max_order_per_item", "planning_horizon_days"])

# 提取约束参数
budget = float(constraints_df['budget'].iloc[0])
storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
service_level_target = float(constraints_df['service_level_target'].iloc[0])
max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])

# 2. 特征工程函数 (复用)
def create_features(df, item_ids):
    df = df.copy()
    df['weekday'] = pd.to_datetime(df['date']).dt.dayofweek
    df['is_weekend'] = (df['weekday'] >= 5).astype(int)
    df['is_holiday'] = pd.to_numeric(df['is_holiday'], errors='coerce').fillna(0).astype(int)
    df['promotion'] = pd.to_numeric(df['promotion'], errors='coerce').fillna(0).astype(int)
    df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce').fillna(0.0)
    return df

# 3. 训练预测模型
train_df = create_features(sales_df, sales_df['item_id'].unique())
test_df = create_features(future_df, future_df['item_id'].unique())

# 特征列
feature_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']

# 按 item_id 分组训练
models = {}
scalers = {}

for item_id in train_df['item_id'].unique():
    item_train = train_df[train_df['item_id'] == item_id].copy()
    item_test = test_df[test_df['item_id'] == item_id].copy()
    
    if len(item_train) == 0:
        # 保底：使用全局均值
        models[item_id] = None
        continue
        
    X_train = item_train[feature_cols].values
    y_train = item_train['sales_qty'].values
    
    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(item_test[feature_cols].values)
    
    # 训练模型
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    models[item_id] = model
    scalers[item_id] = scaler

# 4. 生成预测
forecasts = []
for _, row in future_df.iterrows():
    item_id = row['item_id']
    if item_id not in models:
        # 保底：使用 0 或最小值
        pred = 0
    else:
        model = models[item_id]
        scaler = scalers[item_id]
        X = row[['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']].values.reshape(1, -1)
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]
    
    forecasts.append({
        'date': row['date'],
        'item_id': item_id,
        'predicted_sales_qty': int(round(pred))
    })

forecast_df = pd.DataFrame(forecasts)
forecast_df.to_csv(FORECAST_PATH, index=False)

# 5. 优化订购量
# 目标：最大化利润 = (售价 - 成本) * 销量 - 成本 * 订购量
# 约束：
# 1. 总订购成本 <= budget
# 2. 补货后空间 <= storage_capacity
# 3. 订购量 >= 0, 整数, <= max_order_per_item
# 4. 服务水平约束 (简化处理：确保订购量足够覆盖预测需求的一定比例，或至少满足 min_display_stock)

# 计算单品利润
items_df = items_df.copy()
items_df['profit_per_unit'] = items_df['unit_price'] - items_df['unit_cost']
items_df['stock_space'] = pd.to_numeric(items_df['stock_space'], errors='coerce').fillna(0.0)

# 计算每个 SKU 的总预测需求
item_demand = future_df.groupby('item_id')['predicted_sales_qty'].sum().reset_index()
item_demand.columns = ['item_id', 'total_predicted_demand']

# 合并数据
order_data = items_df.merge(item_demand, on='item_id', how='left')
order_data['total_predicted_demand'] = order_data['total_predicted_demand'].fillna(0)

# 构建优化问题
# 变量: x_i (订购量)
# 目标: max sum(profit_i * x_i)
# 约束:
#   sum(cost_i * x_i) <= budget
#   sum(stock_space_i * x_i) + sum(stock_space_i * current_stock_i) <= storage_capacity
#   0 <= x_i <= max_order_per_item
#   x_i 为整数

n_items = len(order_data)
c = -order_data['profit_per_unit'].values  # 最大化利润 -> 最小化负利润

# 约束矩阵 A_ub * x <= b_ub
# 1. 预算约束: sum(cost_i * x_i) <= budget
A_budget = order_data['unit_cost'].values.reshape(1, -1)
b_budget = budget

# 2. 空间约束: sum(stock_space_i * x_i) <= storage_capacity - sum(stock_space_i * current_stock_i)
current_stock_space = order_data['stock_space'] * order_data['current_stock']
available_space = storage_capacity - current_stock_space
A_space = order_data['stock_space'].values.reshape(1, -1)
b_space = available_space

# 3. 上下界约束
lb = np.zeros(n_items)
ub = np.full(n_items, max_order_per_item)

# 求解线性规划
res = linprog(c, A_ub=np.vstack([A_budget, A_space]), b_ub=np.vstack([b_budget, b_space]), bounds=[(0, u) for u in ub], method='highs')

# 处理无可行解的情况 (保底)
if not res.success:
    print("优化无可行解，生成保守解：仅满足空间约束，订购量为0")
    order_qty = np.zeros(n_items, dtype=int)
else:
    order_qty = res.x.astype(int)
    # 确保非负
    order_qty = np.maximum(order_qty, 0)
    # 确保不超过上限
    order_qty = np.minimum(order_qty, max_order_per_item)

# 6. 生成提交文件
order_plan_df = pd.DataFrame({
    'item_id': order_data['item_id'].values,
    'order_qty': order_qty
})
order_plan_df.to_csv(ORDER_PATH, index=False)

# 7. 生成报告
report_content = f"""# 生鲜订购：销量预测与补货优化 10 - 报告

## 1. 建模过程
- **需求预测**: 使用随机森林回归模型，基于历史销量数据训练。特征包括星期几、是否周末、是否节假日、是否促销、温度。
- **特征工程**: 对日期进行解析，提取星期几、周末标识、节假日标识等。
- **模型训练**: 按 SKU 分组训练，使用标准化处理特征。

## 2. 优化过程
- **目标**: 最大化预期利润。
- **约束**:
  1. 总订购成本不超过预算 ({budget})。
  2. 补货后占用空间不超过仓储容量 ({storage_capacity})。
  3. 每个 SKU 订购量为非负整数，且不超过最大订购上限 ({max_order_per_item})。
- **求解方法**: 使用线性规划 (scipy.optimize.linprog) 求解。

## 3. 约束满足情况
- 预算使用: {res.fun if res.success else 'N/A'} (负利润值，实际利润为 -res.fun)
- 空间使用: {np.sum(order_data['stock_space'] * order_qty) + np.sum(current_stock_space):.2f} / {storage_capacity}
- 预算状态: {'满足' if res.success else '未满足'}

## 4. 结果摘要
- 预测天数: {planning_horizon_days}
- SKU 数量: {len(items_df)}
- 总订购量: {order_qty.sum()}
"""

with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    f.write(report_content)

print("所有提交文件已生成。")
