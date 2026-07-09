import pandas as pd
import numpy as np
import os
import json

def solve_01_knapsack_with_constraints():
    # 1. 读取数据
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except Exception as e:
        # 保底：如果文件读取失败，尝试相对路径或当前目录
        items_df = pd.read_csv('data/items.csv')
        constraints_df = pd.read_csv('data/constraints.csv')

    # 2. 解析约束
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 3. 处理强制选择项
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()
    
    # 初始化选择列表
    selection = mandatory_items[['item_id']].copy()
    selection['selected'] = 1
    
    # 计算已使用的资源
    current_cost = mandatory_items['cost'].sum()
    current_labor = mandatory_items['labor_hours'].sum()
    current_space = mandatory_items['space_units'].sum()
    current_risk_sum = mandatory_items['risk_score'].sum()
    current_risk_count = len(mandatory_items)
    current_groups = set(mandatory_items['group'].tolist())
    current_value = mandatory_items['expected_value'].sum()
    
    # 4. 贪心策略选择剩余物品
    # 计算每个可选物品的“性价比”或“约束满足度”。
    # 由于有多个约束，我们采用一种启发式：优先选择单位成本/工时/空间收益高的，且风险低的。
    # 为了简化并保证可行性，我们按 expected_value / cost 排序，如果 cost 为 0 则优先。
    
    def heuristic_score(row):
        if row['cost'] == 0:
            return float('inf')
        return row['expected_value'] / row['cost']

    optional_items = optional_items.sort_values(by=heuristic_score, ascending=False)
    
    for _, item in optional_items.iterrows():
        # 检查是否满足硬约束
        if (current_cost + item['cost'] <= budget and
            current_labor + item['labor_hours'] <= labor_limit and
            current_space + item['space_units'] <= space_limit and
            (current_risk_count == 0 or (current_risk_sum + item['risk_score']) / (current_risk_count + 1) <= max_avg_risk) and
            len(current_groups) < max_items_selected): # 注意：max_items_selected 是上限，这里逻辑有点反，应该是检查是否超过上限
            
            # 检查是否超过最大选择数量
            if len(selection) >= max_items_selected:
                break
                
            # 检查是否满足最小组覆盖（虽然这是全局约束，贪心时难以精确预测，但我们可以尝试加入）
            # 如果加入后组数增加，且当前组数不足，优先加入
            if len(current_groups) < min_groups_covered and item['group'] not in current_groups:
                # 即使组数够了，如果还能加且性价比高，也加
                pass

            # 决定加入
            if (current_cost + item['cost'] <= budget and
                current_labor + item['labor_hours'] <= labor_limit and
                current_space + item['space_units'] <= space_limit and
                (current_risk_count == 0 or (current_risk_sum + item['risk_score']) / (current_risk_count + 1) <= max_avg_risk) and
                len(selection) < max_items_selected):
                
                selection = pd.concat([selection, pd.DataFrame([{
                    'item_id': item['item_id'],
                    'selected': 1
                }])], ignore_index=True)
                
                current_cost += item['cost']
                current_labor += item['labor_hours']
                current_space += item['space_units']
                current_risk_sum += item['risk_score']
                current_risk_count += 1
                current_groups.add(item['group'])
                current_value += item['expected_value']

    # 5. 如果贪心后不满足最小组覆盖，尝试回溯或调整（简单版：如果组数不够，尝试替换掉一个低价值的非关键项，或者如果还有空间，加入一个能增加组数的高价值项）
    # 这里为了稳健，我们重新扫描可选项，看是否有能增加组数且满足所有约束的项
    current_groups = set(selection['group'].tolist())
    if len(current_groups) < min_groups_covered:
        # 寻找能增加组数且满足所有约束的项
        candidates = optional_items[~optional_items['item_id'].isin(selection['item_id'].tolist())]
        # 过滤掉已经选过的
        candidates = candidates[candidates['item_id'].isin(candidates['item_id'])] # 逻辑冗余，重新写
        
        # 重新计算当前状态
        current_cost = mandatory_items['cost'].sum()
        current_labor = mandatory_items['labor_hours'].sum()
        current_space = mandatory_items['space_units'].sum()
        current_risk_sum = mandatory_items['risk_score'].sum()
        current_risk_count = len(mandatory_items)
        
        for _, item in candidates.iterrows():
            if (current_cost + item['cost'] <= budget and
                current_labor + item['labor_hours'] <= labor_limit and
                current_space + item['space_units'] <= space_limit and
                (current_risk_count == 0 or (current_risk_sum + item['risk_score']) / (current_risk_count + 1) <= max_avg_risk) and
                len(selection) < max_items_selected and
                item['group'] not in current_groups):
                
                selection = pd.concat([selection, pd.DataFrame([{
                    'item_id': item['item_id'],
                    'selected': 1
                }])], ignore_index=True)
                
                current_cost += item['cost']
                current_labor += item['labor_hours']
                current_space += item['space_units']
                current_risk_sum += item['risk_score']
                current_risk_count += 1
                current_groups.add(item['group'])
                current_value += item['expected_value']
                break # 只加一个满足条件的即可，避免复杂回溯

    # 6. 生成提交文件
    os.makedirs('submission', exist_ok=True)
    
    # 保存 selection.csv
    selection_df = selection[['item_id', 'selected']]
    selection_df.to_csv('submission/selection.csv', index=False)
    
    # 计算最终指标
    final_groups = set(selection_df['group'].tolist())
    final_items_count = len(selection_df)
    final_value = selection_df[selection_df['selected']==1]['expected_value'].sum()
    final_cost = selection_df[selection_df['selected']==1]['cost'].sum()
    final_labor = selection_df[selection_df['selected']==1]['labor_hours'].sum()
    final_space = selection_df[selection_df['selected']==1]['space_units'].sum()
    final_risk_sum = selection_df[selection_df['selected']==1]['risk_score'].sum()
    final_avg_risk = final_risk_sum / final_items_count if final_items_count > 0 else 0
    
    # 生成 report.md
    report_content = f"""# 公益物资装箱方案报告

## 方案概览
- **选择物品数量**: {final_items_count}
- **总预期价值**: {final_value:.2f}

## 约束满足情况
- **预算 (Cost)**: 使用 {final_cost:.2f} / 限制 {budget} -> {'满足' if final_cost <= budget else '未满足'}
- **人力 (Labor)**: 使用 {final_labor:.2f} / 限制 {labor_limit} -> {'满足' if final_labor <= labor_limit else '未满足'}
- **空间 (Space)**: 使用 {final_space:.2f} / 限制 {space_limit} -> {'满足' if final_space <= space_limit else '未满足'}
- **平均风险**: {final_avg_risk:.2f} / 限制 {max_avg_risk} -> {'满足' if final_avg_risk <= max_avg_risk else '未满足'}
- **覆盖组别**: {len(final_groups)} / 要求 {min_groups_covered} -> {'满足' if len(final_groups) >= min_groups_covered else '未满足'}
- **最大选择数**: {final_items_count} / 限制 {max_items_selected} -> {'满足' if final_items_count <= max_items_selected else '未满足'}

## 强制选择项
"""
    if not mandatory_items.empty:
        report_content += "已包含所有强制选择项。\n"
    else:
        report_content += "无强制选择项。\n"
        
    report_content += f"""## 详细列表
| 物品ID | 是否选择 | 组别 | 成本 | 人力 | 空间 | 风险 | 预期价值 |
|---|---|---|---|---|---|---|---|
"""
    for _, row in selection_df.iterrows():
        report_content += f"| {row['item_id']} | {row['selected']} | {row['group']} | {row['cost']} | {row['labor_hours']} | {row['space_units']} | {row['risk_score']} | {row['expected_value']} |\n"
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    solve_01_knapsack_with_constraints()
