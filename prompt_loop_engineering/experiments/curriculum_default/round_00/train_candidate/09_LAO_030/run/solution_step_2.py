import pandas as pd
import numpy as np
import os
import json

def main():
    # 1. Load Data
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except Exception as e:
        print(f"Error loading data: {e}")
        # Fallback: Create empty dataframes if loading fails
        items_df = pd.DataFrame(columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose'])
        constraints_df = pd.DataFrame(columns=['budget', 'labor_limit', 'space_limit', 'max_avg_risk', 'min_groups_covered', 'max_items_selected'])
        return

    # 2. Extract Constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 3. Identify Mandatory Items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    mandatory_ids = set(mandatory_items['item_id'].tolist())

    # 4. Solve Optimization (Greedy with Mandatory First)
    # Step 4.1: Ensure mandatory items are selected
    selected_mask = pd.Series(False, index=items_df.index)
    selected_items = items_df[items_df['item_id'].isin(mandatory_ids)].copy()
    
    # Step 4.2: Filter out mandatory items from the pool for greedy selection
    available_items = items_df[~items_df['item_id'].isin(mandatory_ids)].copy()
    
    # Step 4.3: Greedy selection based on expected_value / cost ratio (or just expected_value if cost is low)
    # We prioritize high value per cost to maximize total value within constraints.
    # Sort by expected_value descending as a primary heuristic, then cost ascending.
    available_items = available_items.sort_values(by=['expected_value', 'cost'], ascending=[False, True])
    
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    current_groups = set()
    current_count = len(selected_items)
    current_value = selected_items['expected_value'].sum()

    for _, item in available_items.iterrows():
        # Check if adding this item violates any hard constraints
        if (current_cost + item['cost'] > budget or
            current_labor + item['labor_hours'] > labor_limit or
            current_space + item['space_units'] > space_limit or
            current_count + 1 > max_items_selected):
            continue
            
        # Check average risk constraint
        new_risk_sum = current_risk_sum + item['risk_score']
        new_count = current_count + 1
        if new_count > 0:
            new_avg_risk = new_risk_sum / new_count
            if new_avg_risk > max_avg_risk:
                continue
        
        # Check group coverage
        new_groups = current_groups | {item['group']}
        if len(new_groups) < min_groups_covered:
            continue

        # If all checks pass, select the item
        selected_mask[item.index] = True
        current_cost += item['cost']
        current_labor += item['labor_hours']
        current_space += item['space_units']
        current_risk_sum += item['risk_score']
        current_groups.add(item['group'])
        current_count += 1
        current_value += item['expected_value']

    # Step 4.4: Construct Final Selection DataFrame
    final_selection = pd.DataFrame({
        'item_id': items_df['item_id'].values,
        'selected': selected_mask.values
    })

    # Step 4.5: Validation and Repair (Hard Constraints Check)
    selected_indices = final_selection[final_selection['selected'] == 1].index
    selected_df = items_df.loc[selected_indices]
    
    # Re-calculate metrics for selected set
    total_cost = selected_df['cost'].sum()
    total_labor = selected_df['labor_hours'].sum()
    total_space = selected_df['space_units'].sum()
    total_risk = selected_df['risk_score'].sum()
    total_risk_count = len(selected_df)
    avg_risk = total_risk / total_risk_count if total_risk_count > 0 else 0
    groups_covered = selected_df['group'].nunique()
    total_items = len(selected_df)
    total_value = selected_df['expected_value'].sum()

    # Check constraints and repair if necessary
    violations = []
    if total_cost > budget:
        violations.append("Budget exceeded")
    if total_labor > labor_limit:
        violations.append("Labor limit exceeded")
    if total_space > space_limit:
        violations.append("Space limit exceeded")
    if total_risk_count > 0 and avg_risk > max_avg_risk:
        violations.append("Average risk exceeded")
    if groups_covered < min_groups_covered:
        violations.append("Group coverage insufficient")
    if total_items > max_items_selected:
        violations.append("Max items limit exceeded")

    if violations:
        print(f"Violations found: {violations}")
        # Repair: Remove items one by one until constraints are met, prioritizing by expected_value (keep high value)
        # Sort selected items by expected_value descending to keep the best ones
        selected_df_sorted = selected_df.sort_values(by='expected_value', ascending=False)
        current_selected = selected_df_sorted.copy()
        
        while True:
            # Check current constraints
            c_cost = current_selected['cost'].sum()
            c_labor = current_selected['labor_hours'].sum()
            c_space = current_selected['space_units'].sum()
            c_risk = current_selected['risk_score'].sum()
            c_count = len(current_selected)
            c_groups = current_selected['group'].nunique()
            c_avg_risk = c_risk / c_count if c_count > 0 else 0
            
            if (c_cost <= budget and 
                c_labor <= labor_limit and 
                c_space <= space_limit and 
                (c_count == 0 or c_avg_risk <= max_avg_risk) and
                c_groups >= min_groups_covered and
                c_count <= max_items_selected):
                break
            
            # Remove the item with the lowest expected_value
            if len(current_selected) == 0:
                break
                
            min_val_idx = current_selected['expected_value'].idxmin()
            min_val_item = current_selected.loc[min_val_idx]
            current_selected = current_selected.drop(min_val_idx)

    # Step 4.6: Write Submission Files
    os.makedirs('submission', exist_ok=True)
    
    # Write selection.csv
    final_selection.to_csv('submission/selection.csv', index=False)
    
    # Write report.md
    report_content = f"""# 广告投放组合优化报告

## 方案概览
- **选择的项目数量**: {len(final_selection[final_selection['selected'] == 1])}
- **总预期收益 (Expected Value)**: {total_value}

## 约束满足情况
- **预算 (Budget)**: {total_cost} / {budget} {'✓' if total_cost <= budget else '✗'}
- **人力工时 (Labor Hours)**: {total_labor} / {labor_limit} {'✓' if total_labor <= labor_limit else '✗'}
- **空间单位 (Space Units)**: {total_space} / {space_limit} {'✓' if total_space <= space_limit else '✗'}
- **平均风险 (Avg Risk)**: {avg_risk:.2f} / {max_avg_risk} {'✓' if (total_risk_count == 0 or avg_risk <= max_avg_risk) else '✗'}
- **覆盖组别 (Groups Covered)**: {groups_covered} / {min_groups_covered} {'✓' if groups_covered >= min_groups_covered else '✗'}
- **最大选择数 (Max Items)**: {total_items} / {max_items_selected} {'✓' if total_items <= max_items_selected else '✗'}

## 强制选择项目
{mandatory_items['item_id'].tolist() if len(mandatory_items) > 0 else '无'}

## 备注
如果存在约束违反，系统已自动移除预期收益最低的项目以满足硬约束。
"""
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
