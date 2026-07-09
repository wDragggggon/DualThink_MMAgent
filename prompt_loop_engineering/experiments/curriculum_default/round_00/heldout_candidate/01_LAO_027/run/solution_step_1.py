import pandas as pd
import numpy as np
import os
import json

def solve_item_selection():
    # 1. Load Data
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except Exception as e:
        print(f"Error loading data: {e}")
        # Fallback: Create dummy data if files missing (should not happen based on prompt)
        items_df = pd.DataFrame(columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose'])
        constraints_df = pd.DataFrame(columns=['budget', 'labor_limit', 'space_limit', 'max_avg_risk', 'min_groups_covered', 'max_items_selected'])
        return

    # 2. Parse Constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 3. Preprocessing & Feature Engineering
    # Convert types
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(int)
    items_df['must_choose'] = items_df['must_choose'].astype(int)

    # Identify mandatory items
    mandatory_items = set(items_df[items_df['must_choose'] == 1]['item_id'].tolist())
    
    # Filter out mandatory items that violate basic constraints immediately (optional, but good for speed)
    # However, we must select them if possible. Let's just include them in the solver.

    # 4. Optimization Strategy
    # Since N=40 is small, we can use a greedy approach with local search or a simple branch-and-bound simulation.
    # Given the constraints (0-1 knapsack variant with multiple constraints), a greedy heuristic followed by local optimization is robust.
    
    # Step 4.1: Initialize selection
    selection = {item_id: 0 for item_id in items_df['item_id']}
    selected_items = []
    
    # Step 4.2: Greedy Selection
    # Sort items by efficiency (expected_value / cost) or simply by expected_value descending, prioritizing mandatory ones.
    # Let's use a priority: Mandatory first, then highest EV/Cost ratio.
    
    def get_priority(row):
        if row['must_choose'] == 1:
            return (0, -row['expected_value']) # Priority 0, sort by EV desc
        else:
            return (1, -row['expected_value'] / row['cost'] if row['cost'] > 0 else -float('inf'))

    sorted_items = items_df.sort_values(by='priority', key=lambda x: x.apply(get_priority, axis=1), ascending=False)
    
    # We will iterate and pick if constraints allow.
    # To handle the "average risk" constraint, we need to track the sum of risk and count of selected items.
    
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    current_groups = set()
    current_count = 0
    current_ev_sum = 0
    
    # We need to be careful with the order. Let's try a simple greedy first, then refine.
    # Actually, for 40 items, we can try a randomized local search or simulated annealing if greedy fails.
    # But let's start with a strict greedy based on EV/Cost, ensuring mandatory are included.
    
    # Re-sort: Mandatory items first, then others by EV/Cost
    mandatory_list = items_df[items_df['must_choose'] == 1].copy()
    optional_list = items_df[items_df['must_choose'] == 0].copy()
    
    if not optional_list.empty:
        optional_list['ratio'] = optional_list['expected_value'] / optional_list['cost']
        optional_list = optional_list.sort_values(by='ratio', ascending=False)
        optional_list = optional_list.drop(columns=['ratio'])
    
    # Combine
    candidate_order = mandatory_list.append(optional_list).reset_index(drop=True)
    
    for _, item in candidate_order.iterrows():
        if current_count >= max_items_selected:
            break
            
        # Check if adding this item violates hard constraints
        new_cost = current_cost + item['cost']
        new_labor = current_labor + item['labor_hours']
        new_space = current_space + item['space_units']
        new_risk_sum = current_risk_sum + item['risk_score']
        new_groups = current_groups | {item['group']}
        new_count = current_count + 1
        
        # Check hard constraints
        if new_cost > budget: continue
        if new_labor > labor_limit: continue
        if new_space > space_limit: continue
        if new_count > max_items_selected: continue
        if len(new_groups) < min_groups_covered: continue # This is a soft constraint for greedy, but let's try to satisfy it.
        # Average risk check: new_risk_sum / new_count <= max_avg_risk
        if new_count > 0 and (new_risk_sum / new_count) > max_avg_risk: continue
        
        # Select
        selection[item['item_id']] = 1
        current_cost = new_cost
        current_labor = new_labor
        current_space = new_space
        current_risk_sum = new_risk_sum
        current_groups = new_groups
        current_count = new_count
        current_ev_sum += item['expected_value']

    # Step 4.3: Local Search Optimization (Swap/Replace)
    # Try to improve EV by swapping a selected item with an unselected one
    best_ev = current_ev_sum
    improved = True
    iterations = 0
    max_iter = 100
    
    while improved and iterations < max_iter:
        improved = False
        iterations += 1
        
        # Try swapping one selected with one unselected
        selected_ids = [k for k, v in selection.items() if v == 1]
        unselected_ids = [k for k, v in selection.items() if v == 0]
        
        if not selected_ids or not unselected_ids:
            break
            
        for sel_id in selected_ids:
            sel_item = items_df[items_df['item_id'] == sel_id].iloc[0]
            
            for unsel_id in unselected_ids:
                unsel_item = items_df[items_df['item_id'] == unsel_id].iloc[0]
                
                # Calculate new state
                delta_cost = unsel_item['cost'] - sel_item['cost']
                delta_labor = unsel_item['labor_hours'] - sel_item['labor_hours']
                delta_space = unsel_item['space_units'] - sel_item['space_units']
                delta_risk = unsel_item['risk_score'] - sel_item['risk_score']
                delta_groups = {unsel_item['group']} - {sel_item['group']}
                delta_count = 0 # Count stays same
                delta_ev = unsel_item['expected_value'] - sel_item['expected_value']
                
                # Check feasibility
                if (current_cost + delta_cost > budget or 
                    current_labor + delta_labor > labor_limit or 
                    current_space + delta_space > space_limit or 
                    current_count + delta_count > max_items_selected):
                    continue
                    
                new_risk_sum = current_risk_sum + delta_risk
                new_groups = current_groups | delta_groups
                
                # Check average risk
                if new_count > 0 and (new_risk_sum / new_count) > max_avg_risk:
                    continue
                
                # Check groups constraint
                if len(new_groups) < min_groups_covered:
                    continue
                
                # Check if better
                if delta_ev > 0:
                    # Apply swap
                    selection[sel_id] = 0
                    selection[unsel_id] = 1
                    current_cost += delta_cost
                    current_labor += delta_labor
                    current_space += delta_space
                    current_risk_sum += delta_risk
                    current_groups = new_groups
                    current_ev_sum += delta_ev
                    improved = True
                    break
            if improved:
                break

    # Step 4.4: Final Constraint Check and Repair (Conservative)
    # If the solution violates any hard constraint, we must reduce selection.
    # Hard constraints: Cost, Labor, Space, Avg Risk, Groups, Count.
    
    final_cost = current_cost
    final_labor = current_labor
    final_space = current_space
    final_risk_sum = current_risk_sum
    final_groups = current_groups
    final_count = current_count
    final_ev = current_ev_sum
    
    # Check constraints
    if final_cost > budget:
        # Remove most expensive item
        selected_df = items_df[items_df['item_id'].isin(selection.keys()) & (selection == 1)]
        selected_df = selected_df.sort_values(by='cost', ascending=False)
        if len(selected_df) > 0:
            to_remove = selected_df.iloc[0]['item_id']
            selection[to_remove] = 0
            final_cost -= items_df[items_df['item_id'] == to_remove]['cost'].values[0]
            final_labor -= items_df[items_df['item_id'] == to_remove]['labor_hours'].values[0]
            final_space -= items_df[items_df['item_id'] == to_remove]['space_units'].values[0]
            final_risk_sum -= items_df[items_df['item_id'] == to_remove]['risk_score'].values[0]
            final_groups.discard(to_remove) # group is string, item_id is string. Wait, group is the group name.
            # Correction: group is the group name.
            # Let's re-calculate groups properly.
            final_groups = set()
            for k, v in selection.items():
                if v == 1:
                    final_groups.add(items_df[items_df['item_id'] == k]['group'].values[0])
            final_count -= 1
            final_ev -= items_df[items_df['item_id'] == to_remove]['expected_value'].values[0]
            
    if final_labor > labor_limit:
        selected_df = items_df[items_df['item_id'].isin(selection.keys()) & (selection == 1)]
        selected_df = selected_df.sort_values(by='labor_hours', ascending=False)
        if len(selected_df) > 0:
            to_remove = selected_df.iloc[0]['item_id']
            selection[to_remove] = 0
            final_cost -= items_df[items_df['item_id'] == to_remove]['cost'].values[0]
            final_labor -= items_df[items_df['item_id'] == to_remove]['labor_hours'].values[0]
            final_space -= items_df[items_df['item_id'] == to_remove]['space_units'].values[0]
            final_risk_sum -= items_df[items_df['item_id'] == to_remove]['risk_score'].values[0]
            final_groups = set()
            for k, v in selection.items():
                if v == 1:
                    final_groups.add(items_df[items_df['item_id'] == k]['group'].values[0])
            final_count -= 1
            final_ev -= items_df[items_df['item_id'] == to_remove]['expected_value'].values[0]

    if final_space > space_limit:
        selected_df = items_df[items_df['item_id'].isin(selection.keys()) & (selection == 1)]
        selected_df = selected_df.sort_values(by='space_units', ascending=False)
        if len(selected_df) > 0:
            to_remove = selected_df.iloc[0]['item_id']
            selection[to_remove] = 0
            final_cost -= items_df[items_df['item_id'] == to_remove]['cost'].values[0]
            final_labor -= items_df[items_df['item_id'] == to_remove]['labor_hours'].values[0]
            final_space -= items_df[items_df['item_id'] == to_remove]['space_units'].values[0]
            final_risk_sum -= items_df[items_df['item_id'] == to_remove]['risk_score'].values[0]
            final_groups = set()
            for k, v in selection.items():
                if v == 1:
                    final_groups.add(items_df[items_df['item_id'] == k]['group'].values[0])
            final_count -= 1
            final_ev -= items_df[items_df['item_id'] == to_remove]['expected_value'].values[0]

    if final_count > max_items_selected:
        selected_df = items_df[items_df['item_id'].isin(selection.keys()) & (selection == 1)]
        selected_df = selected_df.sort_values(by='expected_value', ascending=False)
        if len(selected_df) > 0:
            to_remove = selected_df.iloc[0]['item_id']
            selection[to_remove] = 0
            final_cost -= items_df[items_df['item_id'] == to_remove]['cost'].values[0]
            final_labor -= items_df[items_df['item_id'] == to_remove]['labor_hours'].values[0]
            final_space -= items_df[items_df['item_id'] == to_remove]['space_units'].values[0]
            final_risk_sum -= items_df[items_df['item_id'] == to_remove]['risk_score'].values[0]
            final_groups = set()
            for k, v in selection.items():
                if v == 1:
                    final_groups.add(items_df[items_df['item_id'] == k]['group'].values[0])
            final_count -= 1
            final_ev -= items_df[items_df['item_id'] == to_remove]['expected_value'].values[0]

    # Check Average Risk
    if final_count > 0 and (final_risk_sum / final_count) > max_avg_risk:
        # Remove highest risk item
        selected_df = items_df[items_df['item_id'].isin(selection.keys()) & (selection == 1)]
        selected_df = selected_df.sort_values(by='risk_score', ascending=False)
        if len(selected_df) > 0:
            to_remove = selected_df.iloc[0]['item_id']
            selection[to_remove] = 0
            final_cost -= items_df[items_df['item_id'] == to_remove]['cost'].values[0]
            final_labor -= items_df[items_df['item_id'] == to_remove]['labor_hours'].values[0]
            final_space -= items_df[items_df['item_id'] == to_remove]['space_units'].values[0]
            final_risk_sum -= items_df[items_df['item_id'] == to_remove]['risk_score'].values[0]
            final_groups = set()
            for k, v in selection.items():
                if v == 1:
                    final_groups.add(items_df[items_df['item_id'] == k]['group'].values[0])
            final_count -= 1
            final_ev -= items_df[items_df['item_id'] == to_remove]['expected_value'].values[0]

    # Check Groups Constraint (Soft, but if violated, try to add more groups)
    # If we have fewer than min_groups_covered, we might need to swap to include a new group.
    # This is complex, but let's try one pass.
    if len(final_groups) < min_groups_covered:
        # Find an unselected item that belongs to a new group and doesn't violate hard constraints
        # If we can't add a new group without violating hard constraints, we accept the violation (conservative)
        # But the prompt says "at least cover", so we should try.
        # Let's try to swap a low EV item for a high EV item from a new group.
        selected_df = items_df[items_df['item_id'].isin(selection.keys()) & (selection == 1)]
        unselected_df = items_df[items_df['item_id'].isin(selection.keys()) & (selection == 0)] # Wait, selection keys are all items.
        unselected_df = items_df[items_df['item_id'].isin(selection.keys()) & (selection == 0)]
        
        # Sort selected by EV ascending (we want to remove low value)
        selected_df = selected_df.sort_values(by='expected_value', ascending=True)
        
        for idx, sel_row in selected_df.iterrows():
            if len(final_groups) >= min_groups_covered:
                break
            sel_group = sel_row['group']
            # Find unselected items in other groups
            candidates = unselected_df[unselected_df['group'] != sel_group]
            if candidates.empty:
                continue
            
            # Sort candidates by EV descending
            candidates = candidates.sort_values(by='expected_value', ascending=False)
            
            for _, cand_row in candidates.iterrows():
                # Check hard constraints
                delta_cost = cand_row['cost'] - sel_row['cost']
                delta_labor = cand_row['labor_hours'] - sel_row['labor_hours']
                delta_space = cand_row['space_units'] - sel_row['space_units']
                delta_risk = cand_row['risk_score'] - sel_row['risk_score']
                delta_ev = cand_row['expected_value'] - sel_row['expected_value']
                
                if (final_cost + delta_cost > budget or 
                    final_labor + delta_labor > labor_limit or 
                    final_space + delta_space > space_limit or 
                    final_count + 0 > max_items_selected):
                    continue
                
                new_risk_sum = final_risk_sum + delta_risk
                new_groups = final_groups | {cand_row['group']}
                
                if new_count > 0 and (new_risk_sum / new_count) > max_avg_risk:
                    continue
                
                if len(new_groups) < min_groups_covered:
                    continue
                
                # Apply swap
                selection[sel_row['item_id']] = 0
                selection[cand_row['item_id']] = 1
                final_cost += delta_cost
                final_labor += delta_labor
                final_space += delta_space
                final_risk_sum += delta_risk
                final_groups = new_groups
                final_ev += delta_ev
                break
        else:
            # If still not enough groups, we stop. The solution is valid on hard constraints.
            pass

    # 5. Generate Outputs
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Create selection.csv
    selection_df = pd.DataFrame([{
        'item_id': k,
        'selected': v
    } for k, v in selection.items()])
    selection_df.to_csv('submission/selection.csv', index=False)
    
    # Create report.md
    report_content = f"""# 设备采购组合方案报告

## 方案概述
- **总预期价值 (Expected Value)**: {final_ev}
- **选择项目数量**: {final_count}
- **覆盖组别数量**: {len(final_groups)} (目标: {min_groups_covered})

## 资源消耗情况
- **总成本 (Cost)**: {final_cost} (预算: {budget})
- **总工时 (Labor Hours)**: {final_labor} (限制: {labor_limit})
- **总空间 (Space Units)**: {final_space} (限制: {space_limit})
- **平均风险 (Avg Risk)**: {final_risk_sum / final_count if final_count > 0 else 0:.2f} (限制: {max_avg_risk})

## 约束满足情况
- 预算约束: {'满足' if final_cost <= budget else '未
