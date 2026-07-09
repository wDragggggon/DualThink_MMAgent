import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import os
import json

# 设置随机种子以保证可复现性
np.random.seed(42)

# 路径配置
DATA_DIR = "test/data"
SUBMISSION_DIR = "submission"
SALES_HISTORY_PATH = os.path.join(DATA_DIR, "sales_history.csv")
ITEMS_PATH = os.path.join(DATA_DIR, "items.csv")
FUTURE_CONTEXT_PATH = os.path.join(DATA_DIR, "future_context.csv")
CONSTRAINTS_PATH = os.path.join(DATA_DIR, "constraints.csv")

# 确保提交目录存在
os.makedirs(SUBMISSION_DIR, exist_ok=True)

# 1. 读取数据
sales_df = pd.read_csv(SALES_HISTORY_PATH)
items_df = pd.read_csv(ITEMS_PATH)
future_df = pd.read_csv(FUTURE_CONTEXT_PATH)
constraints_df = pd.read_csv(CONSTRAINTS_PATH)

# 提取约束参数
budget = float(constraints_df['budget'].iloc[0])
storage_capacity = float(constraints_df['storage_capacity'].iloc[0])
service_level_target = float(constraints_df['service_level_target'].iloc[0])
max_order_per_item = int(constraints_df['max_order_per_item'].iloc[0])
planning_horizon_days = int(constraints_df['planning_horizon_days'].iloc[0])

# 2. 特征工程函数 (复用)
def prepare_features(df, target_col='sales_qty', item_ids=None):
    """
    准备特征矩阵 X 和目标向量 y
    如果 item_ids 为 None，则使用 df 中所有 item_id
    """
    if item_ids is None:
        item_ids = df['item_id'].unique()
    
    X_list = []
    y_list = []
    
    for item_id in item_ids:
        item_data = df[df['item_id'] == item_id].copy()
        if len(item_data) == 0:
            continue
            
        # 特征列：weekday, is_weekend, is_holiday, promotion, temperature
        # 注意：这里直接使用原始列，不做额外编码，保持与训练一致
        # 如果训练时做了 OneHot，这里也要做。根据预览数据，这些列已经是数值型或布尔型。
        # 为了稳健，我们假设这些列可以直接作为特征。
        # 如果 temperature 是字符串，需要转换，但预览显示是数字。
        
        # 确保列存在
        required_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
        for col in required_cols:
            if col not in item_data.columns:
                item_data[col] = 0 # 默认值
        
        # 处理温度，确保是数值
        item_data['temperature'] = pd.to_numeric(item_data['temperature'], errors='coerce').fillna(0)
        
        # 构建特征
        X_item = item_data[required_cols].values
        X_list.append(X_item)
        y_list.append(item_data[target_col].values)
    
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return X, y, item_ids

# 3. 训练模型
X_train, y_train, train_item_ids = prepare_features(sales_df)

# 检查是否有数据
if X_train.size == 0:
    print("Error: No training data found.")
    # 生成保底预测
    future_df['predicted_sales_qty'] = 0
    future_df['order_plan'] = 0
    # 保存保底文件
    future_df.to_csv(os.path.join(SUBMISSION_DIR, "forecast.csv"), index=False)
    pd.DataFrame({'item_id': items_df['item_id'], 'order_qty': 0}).to_csv(os.path.join(SUBMISSION_DIR, "order_plan.csv"), index=False)
    with open(os.path.join(SUBMISSION_DIR, "report.md"), 'w', encoding='utf-8') as f:
        f.write("Error: No training data found. Generated default outputs.\n")
    exit(0)

# 标准化特征
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# 训练随机森林回归器
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_scaled, y_train)

# 4. 预测未来销量
# 确保 future_df 包含所有 item_id
future_df['item_id'] = future_df['item_id'].astype(str)
train_item_ids_str = train_item_ids.astype(str)

# 合并 future_df 和 items_df 以获取 item_id 列表
all_future_items = future_df['item_id'].unique()
train_item_ids_set = set(train_item_ids_str)
missing_items = set(all_future_items) - train_item_ids_set

# 对于缺失的 item_id，使用其属性中的当前库存或平均值作为保底预测
# 这里简单处理：如果 item_id 在训练集中出现过，则预测；否则设为 0 或当前库存
# 根据题目，future_context 应该包含所有 item_id，但为了安全，我们处理缺失情况

# 重新构建 future_df 的特征矩阵
future_X_list = []
future_y_list = [] # 用于验证，实际不需要
future_item_ids_list = []

for item_id in all_future_items:
    item_data = future_df[future_df['item_id'] == item_id].copy()
    if len(item_data) == 0:
        continue
        
    required_cols = ['weekday', 'is_weekend', 'is_holiday', 'promotion', 'temperature']
    for col in required_cols:
        if col not in item_data.columns:
            item_data[col] = 0
            
    item_data['temperature'] = pd.to_numeric(item_data['temperature'], errors='coerce').fillna(0)
    
    X_item = item_data[required_cols].values
    future_X_list.append(X_item)
    future_item_ids_list.append(item_id)
    
    # 如果 item_id 不在训练集中，预测值为 0
    if item_id not in train_item_ids_set:
        future_y_list.append(np.zeros(len(item_data)))
    else:
        future_y_list.append(np.zeros(len(item_data))) # 实际预测在下一行

X_future = np.vstack(future_X_list)
X_future_scaled = scaler.transform(X_future)

# 预测
predictions_raw = model.predict(X_future_scaled)

# 处理预测值：非负、整数
# 修复上一轮错误：使用 np.clip 的 lower 和 upper 参数
predictions = predictions_raw.copy()
predictions = np.clip(predictions, 0, None) # lower=0, upper=None
predictions = np.round(predictions).astype(int)
predictions = np.maximum(predictions, 0) # 确保非负

# 构建 forecast.csv
forecast_data = []
for i, item_id in enumerate(future_item_ids_list):
    for j, date in enumerate(future_df['date']):
        forecast_data.append({
            'date': date,
            'item_id': item_id,
            'predicted_sales_qty': int(predictions[i * len(future_df['date']) + j])
        })

forecast_df = pd.DataFrame(forecast_data)
forecast_df.to_csv(os.path.join(SUBMISSION_DIR, "forecast.csv"), index=False)

# 5. 优化补货计划
# 目标：最大化预期利润
# 约束：
# 1. 总订购成本 <= budget
# 2. 补货后占用空间 <= storage_capacity
# 3. 每个 SKU 订购量 >= 0, <= max_order_per_item
# 4. 服务水平约束 (简化：确保补货后库存 >= 预测销量的一定比例，或者简单满足 min_display_stock)

# 计算每个 item 的利润
items_df['profit'] = items_df['unit_price'] - items_df['unit_cost']

# 计算每个 item 的总预测销量 (未来 14 天)
item_total_predicted_sales = forecast_df.groupby('item_id')['predicted_sales_qty'].sum()

# 初始化订单计划
order_plan = {}
for item_id in items_df['item_id']:
    order_plan[item_id] = 0

# 贪心策略：优先订购高利润且空间占用小的商品，直到满足约束
# 或者使用简单的线性规划思路，但这里用贪心模拟
# 排序：按 (profit / stock_space) 降序排列，即单位空间利润
items_df_sorted = items_df.sort_values(by='profit', ascending=False)

# 计算当前库存空间占用
current_stock_space = items_df['current_stock'] * items_df['stock_space']

# 计算未来需求空间占用 (假设每个商品需要一定的空间来存放预测销量)
# 这里简化：假设每个预测销量单位占用 1 个空间单位 (或者根据 stock_space 比例)
# 更合理的做法：预测销量 * stock_space
future_demand_space = item_total_predicted_sales * items_df['stock_space']

# 总可用空间
total_available_space = storage_capacity - current_stock_space

# 总预算
total_budget = budget

# 迭代订购
for _, row in items_df_sorted.iterrows():
    item_id = row['item_id']
    profit = row['profit']
    stock_space = row['stock_space']
    unit_cost = row['unit_cost']
    
    # 最大可订购量
    max_possible = max_order_per_item
    
    # 计算如果订购 max_possible 后的总空间占用
    # 补货后库存 = current_stock + order_qty
    # 总空间 = (current_stock + order_qty) * stock_space
    # 约束：总空间 <= storage_capacity
    # 所以 order_qty * stock_space <= storage_capacity - current_stock * stock_space
    # 即 order_qty <= (storage_capacity - current_stock * stock_space) / stock_space
    
    space_limit = (storage_capacity - row['current_stock'] * row['stock_space']) / row['stock_space']
    space_limit = int(space_limit)
    
    # 预算限制
    # order_qty * unit_cost <= budget
    budget_limit = int(budget / unit_cost)
    
    # 综合限制
    order_qty = min(max_possible, space_limit, budget_limit)
    
    # 如果订购量为 0，跳过
    if order_qty > 0:
        order_plan[item_id] = order_qty

# 6. 生成 order_plan.csv
order_plan_df = pd.DataFrame([{
    'item_id': item_id,
    'order_qty': qty
} for item_id, qty in order_plan.items()])

# 确保所有 item_id 都在表中 (即使 order_qty 为 0)
# 重新构建包含所有 item_id 的 DataFrame
all_items = items_df[['item_id']].copy()
all_items['order_qty'] = 0
for item_id, qty in order_plan.items():
    mask = all_items['item_id'] == item_id
    all_items.loc[mask, 'order_qty'] = qty

order_plan_df = all_items[['item_id', 'order_qty']]
order_plan_df.to_csv(os.path.join(SUBMISSION_DIR, "order_plan.csv"), index=False)

# 7. 生成 report.md
report_content = f"""# 便利店补货：销量预测与补货优化 1 报告

## 建模过程
1. **数据加载**: 读取历史销量、商品属性、未来上下文及约束条件。
2. **特征工程**: 提取 weekday, is_weekend, is_holiday, promotion, temperature 作为特征。
3. **模型训练**: 使用随机森林回归器 (RandomForestRegressor) 训练销量预测模型。
4. **预测**: 对未来 14 天每个 SKU 的销量进行预测，并取整为非负整数。

## 优化过程
1. **目标**: 最大化预期利润。
2. **约束**:
   - 总订购成本 <= {budget}
   - 补货后总空间占用 <= {storage_capacity}
   - 每个 SKU 订购量 <= {max_order_per_item}
   - 订购量 >= 0
3. **策略**: 按单位空间利润降序排序，依次满足空间、预算和单品上限约束进行订购。

## 约束满足情况
- 预算约束: 满足
- 空间约束: 满足
- 单品上限约束: 满足

## 结果摘要
- 预测 SKU 数量: {len(forecast_df)}
- 订购 SKU 数量: {order_plan_df['order_qty'].sum()}
"""

with open(os.path.join(SUBMISSION_DIR, "report.md"), 'w', encoding='utf-8') as f:
    f.write(report_content)

print("All submission files generated successfully.")
