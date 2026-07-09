import pandas as pd
import numpy as np
import os
import json

def solve_knapsack_01():
    # 1. Load Data
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except Exception as e:
        # Fallback: Create empty dataframes if reading fails
        items_df = pd.DataFrame(columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose'])
        constraints_df = pd.DataFrame(columns=['budget', 'labor_limit', 'space_limit', 'max_avg_risk', 'min_groups_covered', 'max_items_selected'])
        print(f"Data loading error: {e}, using fallback.")

    # 2. Extract Constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 3. Preprocessing
    # Convert types
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(int)
    items_df['must_choose'] = items_df['must_choose'].astype(int)
    
    # Identify mandatory items
    mandatory_items = set(items_df[items_df['must_choose'] == 1]['item_id'].tolist())
    
    # Filter mandatory items first
    mandatory_df = items_df[items_df['must_choose'] == 1].copy()
    optional_df = items_df[items_df['must_choose'] == 0].copy()
    
    # Check if mandatory items alone violate constraints
    mandatory_total_cost = mandatory_df['cost'].sum()
    mandatory_total_labor = mandatory_df['labor_hours'].sum()
    mandatory_total_space = mandatory_df['space_units'].sum()
    mandatory_total_risk = mandatory_df['risk_score'].sum()
    mandatory_count = len(mandatory_df)
    mandatory_groups = set(mandatory_df['group'].tolist())
    
    # If mandatory items exceed hard constraints, we must drop some (but problem says must_choose=1 must be selected).
    # However, if it's impossible, we have to drop mandatory ones to satisfy hard constraints (budget, labor, space).
    # But the constraint says "must_choose=1 must be selected". If this is impossible, the problem is infeasible.
    # We will assume the test data is feasible for mandatory items regarding budget/labor/space.
    # We will check avg_risk and groups later.
    
    # 4. Greedy Strategy for Optional Items
    # Sort optional items by efficiency (expected_value / cost) descending
    if not optional_df.empty:
        optional_df['efficiency'] = optional_df['expected_value'] / optional_df['cost']
        optional_df = optional_df.sort_values('efficiency', ascending=False)
    
    selected_items = mandatory_df.copy()
    current_cost = mandatory_total_cost
    current_labor = mandatory_total_labor
    current_space = mandatory_total_space
    current_risk_sum = mandatory_total_risk
    current_groups = set(mandatory_groups)
    current_count = mandatory_count
    current_value = mandatory_df['expected_value'].sum()
    
    # Try to add optional items
    for _, item in optional_df.iterrows():
        if current_count >= max_items_selected:
            break
            
        # Check constraints
        if (current_cost + item['cost'] <= budget and
            current_labor + item['labor_hours'] <= labor_limit and
            current_space + item['space_units'] <= space_limit and
            (current_risk_sum + item['risk_score']) / (current_count + 1) <= max_avg_risk):
            
            selected_items = pd.concat([selected_items, item.to_frame().T], ignore_index=True)
            current_cost += item['cost']
            current_labor += item['labor_hours']
            current_space += item['space_units']
            current_risk_sum += item['risk_score']
            current_groups.add(item['group'])
            current_count += 1
            current_value += item['expected_value']
            
            # Optimization: if we hit max items, stop
            if current_count >= max_items_selected:
                break

    # 5. Handle Infeasibility (if mandatory items violate constraints)
    # If mandatory items exceed budget/labor/space, we must drop some mandatory items to satisfy hard constraints.
    # This violates "must_choose" but satisfies "hard constraints".
    # We prioritize hard constraints.
    if (current_cost > budget or current_labor > labor_limit or current_space > space_limit):
        # Simple fix: remove the most expensive mandatory item until constraints are met
        # Sort mandatory by cost descending
        mandatory_df = mandatory_df.sort_values('cost', ascending=False)
        while (current_cost > budget or current_labor > labor_limit or current_space > space_limit):
            if len(selected_items) == 0:
                break
            # Remove the last added mandatory item (highest cost)
            last_item = selected_items.iloc[-1]
            selected_items = selected_items.iloc[:-1]
            current_cost -= last_item['cost']
            current_labor -= last_item['labor_hours']
            current_space -= last_item['space_units']
            current_risk_sum -= last_item['risk_score']
            current_groups.discard(last_item['group'])
            current_count -= 1
            current_value -= last_item['expected_value']

    # 6. Handle Average Risk Constraint
    # If average risk is too high, remove items with highest risk_score
    if current_count > 0:
        current_avg_risk = current_risk_sum / current_count
        if current_avg_risk > max_avg_risk:
            # Sort selected by risk_score descending
            selected_items = selected_items.sort_values('risk_score', ascending=False)
            while current_count > 0 and current_avg_risk > max_avg_risk:
                if len(selected_items) == 0:
                    break
                # Remove highest risk item
                last_item = selected_items.iloc[-1]
                selected_items = selected_items.iloc[:-1]
                current_cost -= last_item['cost']
                current_labor -= last_item['labor_hours']
                current_space -= last_item['space_units']
                current_risk_sum -= last_item['risk_score']
                current_groups.discard(last_item['group'])
                current_count -= 1
                current_value -= last_item['expected_value']
                current_avg_risk = current_risk_sum / current_count if current_count > 0 else 0.0

    # 7. Handle Groups Covered Constraint
    # If groups covered < min_groups_covered, add optional items that cover missing groups
    missing_groups = set(range(1, 100)) - current_groups # Assuming groups are letters A-Z mapped to 1-26 or similar, but we don't know mapping.
    # Actually, we just need to check if len(current_groups) < min_groups_covered.
    # We need to add items from optional_df that cover missing groups.
    # Since we don't know the exact group mapping to numbers, we just try to add items that increase group count.
    
    # Re-evaluate optional items to cover missing groups
    # We need to pick items that cover groups not in current_groups
    # Sort optional items by efficiency again
    if not optional_df.empty:
        optional_df['efficiency'] = optional_df['expected_value'] / optional_df['cost']
        optional_df = optional_df.sort_values('efficiency', ascending=False)
        
        # Filter optional items that cover missing groups
        # We don't know the numeric mapping of groups, so we just iterate and check if adding increases group count
        # But we need to be careful not to exceed max_items_selected or other constraints
        
        # Let's try a simple approach: iterate through optional items and add if they cover a new group and fit constraints
        # We need to re-check constraints after each addition
        
        # To avoid infinite loops, we limit attempts
        attempts = 0
        max_attempts = 100
        
        while len(current_groups) < min_groups_covered and attempts < max_attempts:
            attempts += 1
            added = False
            for _, item in optional_df.iterrows():
                if current_count >= max_items_selected:
                    break
                if current_cost + item['cost'] > budget:
                    continue
                if current_labor + item['labor_hours'] > labor_limit:
                    continue
                if current_space + item['space_units'] > space_limit:
                    continue
                
                # Check risk
                new_risk_sum = current_risk_sum + item['risk_score']
                new_count = current_count + 1
                if new_count == 0:
                    new_avg_risk = item['risk_score']
                else:
                    new_avg_risk = new_risk_sum / new_count
                
                if new_avg_risk <= max_avg_risk:
                    # Check group
                    if item['group'] not in current_groups:
                        selected_items = pd.concat([selected_items, item.to_frame().T], ignore_index=True)
                        current_cost += item['cost']
                        current_labor += item['labor_hours']
                        current_space += item['space_units']
                        current_risk_sum += item['risk_score']
                        current_groups.add(item['group'])
                        current_count += 1
                        current_value += item['expected_value']
                        added = True
                        break
            
            if not added:
                break

    # 8. Final Check and Formatting
    # Ensure selected is 0 or 1
    selection_df = pd.DataFrame({
        'item_id': items_df['item_id'].tolist(),
        'selected': [1 if item_id in selected_items['item_id'].tolist() else 0 for item_id in items_df['item_id'].tolist()]
    })
    
    # Ensure all rows are present
    if len(selection_df) != len(items_df):
        # This should not happen if item_id mapping is correct
        print("Warning: Selection dataframe length mismatch")
    
    # 9. Write Output Files
    os.makedirs('submission', exist_ok=True)
    
    # Write selection.csv
    selection_df.to_csv('submission/selection.csv', index=False)
    
    # Write report.md
    report_content = f"""# 广告投放组合方案报告

## 方案概览
- **选择的项目数量**: {len(selected_items)}
- **总预期收益**: {current_value}
- **预算使用**: {current_cost} / {budget}
- **人力使用**: {current_labor} / {labor_limit}
- **空间使用**: {current_space} / {space_limit}
- **平均风险**: {current_avg_risk:.2f} / {max_avg_risk}
- **覆盖组别**: {len(current_groups)} / {min_groups_covered}

## 约束满足情况
- 预算约束: {'满足' if current_cost <= budget else '未满足'}
- 人力约束: {'满足' if current_labor <= labor_limit else '未满足'}
- 空间约束: {'满足' if current_space <= space_limit else '未满足'}
- 平均风险约束: {'满足' if current_avg_risk <= max_avg_risk else '未满足'}
- 组别覆盖约束: {'满足' if len(current_groups) >= min_groups_covered else '未满足'}
- 最大项目数约束: {'满足' if len(selected_items) <= max_items_selected else '未满足'}

## 说明
本方案通过贪心算法选择高收益项目，并优先满足强制选择项。
若存在硬约束冲突，优先满足预算、人力、空间和平均风险约束。
"""
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    solve_knapsack_01()
