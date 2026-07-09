import pandas as pd
import numpy as np
import os
import json

def solve_01_knapsack_with_constraints():
    # 1. Load Data
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except Exception as e:
        # Fallback: Create dummy data if files missing (should not happen based on prompt)
        print(f"Error loading data: {e}")
        return

    # Parse constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 2. Preprocessing & Feature Engineering
    # Convert types
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(float)
    items_df['must_choose'] = items_df['must_choose'].astype(int)

    # Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()

    # 3. Greedy Strategy with Constraints
    # Sort optional items by efficiency (expected_value / cost) descending
    # This is a heuristic for 0-1 Knapsack when N is small (41 items)
    optional_items_sorted = optional_items.sort_values(
        by=['expected_value', 'cost'], 
        ascending=[False, True]
    ).reset_index(drop=True)

    selected_items = mandatory_items.copy()
    current_cost = mandatory_items['cost'].sum()
    current_labor = mandatory_items['labor_hours'].sum()
    current_space = mandatory_items['space_units'].sum()
    current_risk_sum = mandatory_items['risk_score'].sum()
    current_groups = set(mandatory_items['group'].tolist())
    current_items_count = len(mandatory_items)
    current_expected_value = mandatory_items['expected_value'].sum()

    # Check if mandatory items already violate constraints
    if current_cost > budget or current_labor > labor_limit or current_space > space_limit:
        # If mandatory items exceed budget/labor/space, we must drop some.
        # Strategy: Drop mandatory items with lowest expected_value first.
        mandatory_items_sorted = mandatory_items.sort_values('expected_value', ascending=True)
        dropped_count = 0
        for _, item in mandatory_items_sorted.iterrows():
            if current_cost <= budget and current_labor <= labor_limit and current_space <= space_limit:
                break
            current_cost -= item['cost']
            current_labor -= item['labor_hours']
            current_space -= item['space_units']
            current_risk_sum -= item['risk_score']
            current_groups.discard(item['group'])
            current_items_count -= 1
            current_expected_value -= item['expected_value']
            selected_items = selected_items.drop(item['item_id'])
            dropped_count += 1
        # Re-calculate risk average
        if len(selected_items) > 0:
            current_risk_sum = selected_items['risk_score'].sum()
            current_avg_risk = current_risk_sum / len(selected_items)
        else:
            current_avg_risk = 0.0

    # Now try to add optional items
    for _, item in optional_items_sorted.iterrows():
        # Check hard constraints
        if (current_cost + item['cost'] > budget or
            current_labor + item['labor_hours'] > labor_limit or
            current_space + item['space_units'] > space_limit or
            current_items_count >= max_items_selected):
            continue

        # Check average risk constraint
        # (current_risk_sum + item['risk_score']) / (current_items_count + 1) <= max_avg_risk
        if (current_risk_sum + item['risk_score']) / (current_items_count + 1) > max_avg_risk:
            continue

        # Check group coverage constraint
        # We need at least min_groups_covered unique groups
        new_groups = current_groups | {item['group']}
        if len(new_groups) < min_groups_covered:
            continue

        # If all checks pass, select the item
        current_cost += item['cost']
        current_labor += item['labor_hours']
        current_space += item['space_units']
        current_risk_sum += item['risk_score']
        current_groups.add(item['group'])
        current_items_count += 1
        current_expected_value += item['expected_value']

        # Update selected dataframe
        selected_items = pd.concat([selected_items, pd.DataFrame([item])], ignore_index=True)

    # 4. Final Validation and Repair (Conservative Fix)
    # Recalculate metrics
    final_cost = selected_items['cost'].sum()
    final_labor = selected_items['labor_hours'].sum()
    final_space = selected_items['space_units'].sum()
    final_risk_sum = selected_items['risk_score'].sum()
    final_avg_risk = final_risk_sum / len(selected_items) if len(selected_items) > 0 else 0.0
    final_groups = set(selected_items['group'].tolist())
    final_groups_count = len(final_groups)
    final_items_count = len(selected_items)
    final_expected_value = selected_items['expected_value'].sum()

    # Repair logic: If constraints violated, remove items with lowest expected_value until valid
    # Priority: Budget, Labor, Space, then Risk, then Groups
    violation_flags = []
    if final_cost > budget:
        violation_flags.append('budget')
    if final_labor > labor_limit:
        violation_flags.append('labor')
    if final_space > space_limit:
        violation_flags.append('space')
    if final_avg_risk > max_avg_risk:
        violation_flags.append('risk')
    if final_groups_count < min_groups_covered:
        violation_flags.append('groups')
    if final_items_count > max_items_selected:
        violation_flags.append('count')

    if violation_flags:
        # Sort items by expected_value ascending to drop least valuable first
        selected_items_sorted = selected_items.sort_values('expected_value', ascending=True)
        dropped = False
        for _, item in selected_items_sorted.iterrows():
            if dropped:
                break
            # Temporarily remove item
            temp_cost = final_cost - item['cost']
            temp_labor = final_labor - item['labor_hours']
            temp_space = final_space - item['space_units']
            temp_risk_sum = final_risk_sum - item['risk_score']
            temp_groups = final_groups - {item['group']}
            temp_items_count = final_items_count - 1
            
            # Check if removing this item fixes all violations
            if (temp_cost <= budget and 
                temp_labor <= labor_limit and 
                temp_space <= space_limit and
                (temp_risk_sum / temp_items_count <= max_avg_risk if temp_items_count > 0 else True) and
                len(temp_groups) >= min_groups_covered and
                temp_items_count <= max_items_selected):
                
                # Remove from selection
                selected_items = selected_items.drop(item['item_id'])
                final_cost = temp_cost
                final_labor = temp_labor
                final_space = temp_space
                final_risk_sum = temp_risk_sum
                final_groups = temp_groups
                final_items_count = temp_items_count
                final_expected_value = selected_items['expected_value'].sum()
                final_avg_risk = final_risk_sum / final_items_count if final_items_count > 0 else 0.0
                dropped = True
                print(f"Removed item {item['item_id']} to fix constraints.")

    # 5. Generate Output Files
    os.makedirs('submission', exist_ok=True)

    # Create selection.csv
    selection_df = selected_items[['item_id', 'expected_value', 'cost', 'labor_hours', 'space_units', 'risk_score', 'group']].copy()
    selection_df['selected'] = 1
    selection_df = selection_df[['item_id', 'selected']]
    selection_df.to_csv('submission/selection.csv', index=False)

    # Create report.md
    report_content = f"""# 公益物资装箱方案报告

## 方案概览
- **选择物品数量**: {final_items_count}
- **总预期效益**: {final_expected_value:.2f}

## 约束满足情况
- **预算 (Cost)**: 使用 {final_cost} / 限制 {budget} {'✓' if final_cost <= budget else '✗'}
- **人力 (Labor)**: 使用 {final_labor} / 限制 {labor_limit} {'✓' if final_labor <= labor_limit else '✗'}
- **空间 (Space)**: 使用 {final_space} / 限制 {space_limit} {'✓' if final_space <= space_limit else '✗'}
- **平均风险**: {final_avg_risk:.2f} / 限制 {max_avg_risk} {'✓' if final_avg_risk <= max_avg_risk else '✗'}
- **覆盖组别**: {final_groups_count} / 要求 {min_groups_covered} {'✓' if final_groups_count >= min_groups_covered else '✗'}
- **最大数量**: {final_items_count} / 限制 {max_items_selected} {'✓' if final_items_count <= max_items_selected else '✗'}

## 被选物品列表
"""
    for _, row in selection_df.iterrows():
        report_content += f"- {row['item_id']}: 效益={row['expected_value']}, 成本={row['cost']}\n"
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

    print("Solution generated successfully.")
    print(f"Total Expected Value: {final_expected_value}")
    print(f"Groups Covered: {final_groups_count}")

if __name__ == "__main__":
    solve_01_knapsack_with_constraints()
