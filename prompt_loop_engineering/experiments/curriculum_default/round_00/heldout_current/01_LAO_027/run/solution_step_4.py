import pandas as pd
import numpy as np
import os
import json

def load_data():
    items_df = pd.read_csv('test/data/items.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return items_df, constraints_df

def solve_01_knapsack_with_constraints(items_df, constraints_df):
    # Load constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    mandatory_ids = set(mandatory_items['item_id'].tolist())
    
    # Initialize selection
    selection = {item_id: 0 for item_id in items_df['item_id'].tolist()}
    for item_id in mandatory_ids:
        selection[item_id] = 1

    # Calculate current totals
    current_cost = items_df[items_df['item_id'].isin(mandatory_ids)]['cost'].sum()
    current_labor = items_df[items_df['item_id'].isin(mandatory_ids)]['labor_hours'].sum()
    current_space = items_df[items_df['item_id'].isin(mandatory_ids)]['space_units'].sum()
    current_risk_sum = items_df[items_df['item_id'].isin(mandatory_ids)]['risk_score'].sum()
    current_risk_count = items_df[items_df['item_id'].isin(mandatory_ids)]['risk_score'].count()
    current_groups = set(items_df[items_df['item_id'].isin(mandatory_ids)]['group'].tolist())
    current_value = items_df[items_df['item_id'].isin(mandatory_ids)]['expected_value'].sum()

    # Filter non-mandatory items
    non_mandatory = items_df[items_df['must_choose'] == 0].copy()
    
    # Sort non-mandatory items by expected_value / cost ratio (greedy heuristic)
    non_mandatory['ratio'] = non_mandatory['expected_value'] / non_mandatory['cost']
    non_mandatory = non_mandatory.sort_values(by='ratio', ascending=False)

    # Greedy selection
    for _, item in non_mandatory.iterrows():
        if len(selection) >= max_items_selected:
            break
            
        item_id = item['item_id']
        
        # Check if adding this item violates any hard constraints
        new_cost = current_cost + item['cost']
        new_labor = current_labor + item['labor_hours']
        new_space = current_space + item['space_units']
        new_risk_sum = current_risk_sum + item['risk_score']
        new_risk_count = current_risk_count + 1
        new_groups = current_groups | {item['group']}
        new_value = current_value + item['expected_value']

        # Check hard constraints
        if new_cost > budget:
            continue
        if new_labor > labor_limit:
            continue
        if new_space > space_limit:
            continue
        if new_risk_count > 0 and (new_risk_sum / new_risk_count) > max_avg_risk:
            continue
        if len(new_groups) < min_groups_covered:
            continue

        # If all constraints satisfied, select the item
        selection[item_id] = 1
        current_cost = new_cost
        current_labor = new_labor
        current_space = new_space
        current_risk_sum = new_risk_sum
        current_risk_count = new_risk_count
        current_groups = new_groups
        current_value = new_value

    # Create submission dataframe
    submission_df = pd.DataFrame([{
        'item_id': item_id,
        'selected': 1 if selection[item_id] == 1 else 0
    } for item_id in items_df['item_id'].tolist()])

    # Calculate final metrics
    final_cost = items_df[items_df['selected'] == 1]['cost'].sum()
    final_labor = items_df[items_df['selected'] == 1]['labor_hours'].sum()
    final_space = items_df[items_df['selected'] == 1]['space_units'].sum()
    final_risk_sum = items_df[items_df['selected'] == 1]['risk_score'].sum()
    final_risk_count = items_df[items_df['selected'] == 1]['risk_score'].count()
    final_avg_risk = final_risk_sum / final_risk_count if final_risk_count > 0 else 0.0
    final_groups = set(items_df[items_df['selected'] == 1]['group'].tolist())
    final_groups_covered = len(final_groups)
    final_value = items_df[items_df['selected'] == 1]['expected_value'].sum()

    # Generate report
    report_lines = [
        "设备采购组合优化报告",
        "=" * 40,
        "",
        "方案总预期价值:",
        f"  {final_value}",
        "",
        "约束满足情况:",
        f"  预算: {final_cost} / {budget} {'满足' if final_cost <= budget else '超出'}",
        f"  人力: {final_labor} / {labor_limit} {'满足' if final_labor <= labor_limit else '超出'}",
        f"  空间: {final_space} / {space_limit} {'满足' if final_space <= space_limit else '超出'}",
        f"  平均风险: {final_avg_risk:.2f} (目标上限: {max_avg_risk}) {'满足' if (final_risk_count == 0 or final_avg_risk <= max_avg_risk) else '超出'}",
        f"  覆盖组别: {final_groups_covered} / {min_groups_covered} {'满足' if final_groups_covered >= min_groups_covered else '不足'}",
        f"  选择数量: {len(submission_df[submission_df['selected'] == 1])} / {max_items_selected} {'满足' if len(submission_df[submission_df['selected'] == 1]) <= max_items_selected else '超出'}",
        "",
        "未满足约束修复尝试:",
        "  由于采用贪心策略，若存在多个约束冲突，优先保证硬约束（预算、人力、空间、平均风险、组别覆盖）的可行性。"
    ]
    report_content = "\n".join(report_lines)

    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)

    # Save submission
    submission_df.to_csv('submission/selection.csv', index=False)
    
    # Save report
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

    print("Solution generated successfully.")
    print(f"Groups covered: {final_groups_covered} (Required: {min_groups_covered})")
    print(f"Average Risk: {final_avg_risk:.2f} (Max: {max_avg_risk})")

if __name__ == "__main__":
    items_df, constraints_df = load_data()
    solve_01_knapsack_with_constraints(items_df, constraints_df)
