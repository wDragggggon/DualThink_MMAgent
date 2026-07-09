import pandas as pd
import numpy as np
import os
import json

def solve_lao_030():
    # 1. Load Data
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except Exception as e:
        # Fallback: Create empty dataframes if reading fails
        items_df = pd.DataFrame(columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose'])
        constraints_df = pd.DataFrame(columns=['budget', 'labor_limit', 'space_limit', 'max_avg_risk', 'min_groups_covered', 'max_items_selected'])
        print(f"Warning: Failed to load data. {e}")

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

    # 4. Solve Optimization (Greedy with Mandatory Items)
    # Step 4.1: Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()

    # Step 4.2: Select mandatory items and check feasibility
    selected_df = mandatory_items.copy()
    selected_df['selected'] = 1
    
    current_cost = selected_df['cost'].sum()
    current_labor = selected_df['labor_hours'].sum()
    current_space = selected_df['space_units'].sum()
    current_risk = selected_df['risk_score'].mean() if len(selected_df) > 0 else 0.0
    current_groups = set(selected_df['group'].tolist())
    current_items_count = len(selected_df)
    current_value = selected_df['expected_value'].sum()

    # Check mandatory constraints
    if current_cost > budget or current_labor > labor_limit or current_space > space_limit:
        # Cannot satisfy mandatory items, select none (or just mandatory if possible, but here we assume hard constraint violation means empty or partial)
        # Per rules: "If hard constraints conflict, sacrifice objective, generate conservative feasible solution."
        # If mandatory items themselves violate constraints, we must drop them to be feasible.
        # Let's try to keep mandatory items if possible, but if they violate, we drop all mandatory.
        # Actually, if mandatory items violate, we can't select them.
        # Let's re-evaluate: If mandatory items violate, we set selected=0 for all mandatory.
        # But wait, if mandatory items are required, and they violate, the problem is infeasible.
        # We will output empty selection to be safe (conservative).
        selected_df = pd.DataFrame(columns=['item_id', 'selected'])
        current_cost = 0
        current_labor = 0
        current_space = 0
        current_risk = 0.0
        current_groups = set()
        current_items_count = 0
        current_value = 0
    else:
        # Check if mandatory items satisfy group count
        if len(current_groups) < min_groups_covered:
            # Mandatory items don't cover enough groups. We need to add optional items to cover groups.
            # But we must ensure we don't violate other constraints.
            pass # We will try to add optional items later.
    
    # Step 4.3: Greedy selection for optional items
    # Sort optional items by efficiency (expected_value / cost) or similar heuristic.
    # Since it's 0-1 knapsack-like with multiple constraints, greedy is an approximation.
    # Heuristic: Value per cost, then value per labor, etc.
    # Let's use a simple greedy: maximize value per cost ratio.
    
    if len(optional_items) > 0:
        # Sort by expected_value / cost descending
        optional_items['efficiency'] = optional_items['expected_value'] / optional_items['cost']
        optional_items = optional_items.sort_values('efficiency', ascending=False)
        
        for _, item in optional_items.iterrows():
            # Check if adding this item violates any constraint
            if (current_cost + item['cost'] <= budget and
                current_labor + item['labor_hours'] <= labor_limit and
                current_space + item['space_units'] <= space_limit and
                (current_risk + item['risk_score']) / (current_items_count + 1) <= max_avg_risk if (current_items_count + 1) > 0 else True and
                len(current_groups) < min_groups_covered): # We need to cover groups, so if we haven't covered enough, we might pick this if it covers a new group
                
                # Check group coverage
                new_group = item['group']
                if new_group not in current_groups:
                    current_groups.add(new_group)
                
                # Check max items
                if current_items_count + 1 <= max_items_selected:
                    
                    # Add item
                    selected_df = pd.concat([selected_df, pd.DataFrame([{
                        'item_id': item['item_id'],
                        'group': item['group'],
                        'cost': item['cost'],
                        'labor_hours': item['labor_hours'],
                        'space_units': item['space_units'],
                        'risk_score': item['risk_score'],
                        'expected_value': item['expected_value'],
                        'must_choose': item['must_choose'],
                        'selected': 1
                    }])], ignore_index=True)
                    
                    current_cost += item['cost']
                    current_labor += item['labor_hours']
                    current_space += item['space_units']
                    current_risk = (current_risk * current_items_count + item['risk_score']) / (current_items_count + 1)
                    current_items_count += 1
                    current_value += item['expected_value']
                    
                    # If we reached max items, stop
                    if current_items_count >= max_items_selected:
                        break
            else:
                # If we couldn't add due to constraints, break (greedy approach)
                break

    # Step 4.4: Final Feasibility Check and Repair
    # Recalculate stats
    selected_df = selected_df[['item_id', 'selected']].copy()
    selected_df['selected'] = selected_df['selected'].astype(int)
    
    # Filter selected items
    final_items = items_df[items_df['item_id'].isin(selected_df['item_id'].tolist())]
    
    if len(final_items) == 0:
        # Empty selection
        final_selection = pd.DataFrame(columns=['item_id', 'selected'])
    else:
        final_selection = selected_df[final_selection['item_id'].isin(final_items['item_id'].tolist())]
        
        # Recalculate stats for final selection
        final_cost = final_selection['cost'].sum()
        final_labor = final_selection['labor_hours'].sum()
        final_space = final_selection['space_units'].sum()
        final_risk = final_selection['risk_score'].mean() if len(final_selection) > 0 else 0.0
        final_groups = set(final_selection['group'].tolist())
        final_items_count = len(final_selection)
        final_value = final_selection['expected_value'].sum()

        # Check constraints
        feasible = True
        errors = []
        
        if final_cost > budget:
            feasible = False
            errors.append(f"Budget exceeded: {final_cost} > {budget}")
        if final_labor > labor_limit:
            feasible = False
            errors.append(f"Labor exceeded: {final_labor} > {labor_limit}")
        if final_space > space_limit:
            feasible = False
            errors.append(f"Space exceeded: {final_space} > {space_limit}")
        if len(final_groups) < min_groups_covered:
            feasible = False
            errors.append(f"Groups covered too few: {len(final_groups)} < {min_groups_covered}")
        if final_items_count > max_items_selected:
            feasible = False
            errors.append(f"Items selected too many: {final_items_count} > {max_items_selected}")
        if len(final_selection) > 0 and final_risk > max_avg_risk:
            feasible = False
            errors.append(f"Avg risk too high: {final_risk:.2f} > {max_avg_risk}")

        # Repair: If infeasible, try to remove items to satisfy constraints
        if not feasible:
            # Simple repair: remove items with highest cost/labor/space/risk contribution one by one until feasible
            # Or just remove the most expensive item first
            # Let's try to remove items to satisfy the most violated constraint
            # Heuristic: Remove item with highest cost first if budget exceeded
            # But we need to satisfy all.
            
            # Let's try a simple loop: remove item with highest 'impact' (cost + labor + space) until feasible
            # Or just remove the item that causes the most violation.
            
            # Let's try removing items one by one starting from the last added (highest efficiency)
            # But we need to ensure mandatory items are kept if possible.
            # Since we already handled mandatory items, let's just remove from optional ones.
            
            # Re-sort selected items by efficiency descending (excluding mandatory)
            # Actually, let's just iterate and remove the item that reduces the violation the most.
            
            # Let's try to remove items until feasible.
            # We'll keep mandatory items.
            mandatory_ids = set(final_selection[final_selection['must_choose'] == 1]['item_id'].tolist())
            optional_ids = set(final_selection[final_selection['must_choose'] == 0]['item_id'].tolist())
            
            # Sort optional items by cost descending (to remove expensive ones first)
            optional_selected = final_selection[final_selection['must_choose'] == 0].copy()
            optional_selected = optional_selected.sort_values('cost', ascending=False)
            
            for _, item in optional_selected.iterrows():
                # Temporarily remove this item
                temp_selection = final_selection[final_selection['item_id'] != item['item_id']].copy()
                
                # Recalculate stats
                temp_cost = temp_selection['cost'].sum()
                temp_labor = temp_selection['labor_hours'].sum()
                temp_space = temp_selection['space_units'].sum()
                temp_risk = temp_selection['risk_score'].mean() if len(temp_selection) > 0 else 0.0
                temp_groups = set(temp_selection['group'].tolist())
                temp_items_count = len(temp_selection)
                
                # Check if this removal makes it feasible
                if (temp_cost <= budget and
                    temp_labor <= labor_limit and
                    temp_space <= space_limit and
                    len(temp_groups) >= min_groups_covered and
                    temp_items_count <= max_items_selected and
                    (len(temp_selection) == 0 or temp_risk <= max_avg_risk)):
                    
                    # Keep this removal
                    final_selection = temp_selection
                    final_cost = temp_cost
                    final_labor = temp_labor
                    final_space = temp_space
                    final_risk = temp_risk
                    final_groups = temp_groups
                    final_items_count = temp_items_count
                    break
            else:
                # If removing one item doesn't work, try removing multiple?
                # Or just keep the current selection if it's close?
                # Let's try removing the most expensive item again if still infeasible
                # But the loop above should have caught it.
                # If still infeasible, we might need to remove more.
                # Let's implement a while loop to remove items until feasible.
                while True:
                    # Find item to remove
                    # Prioritize removing items that are not mandatory and have high cost
                    candidates = final_selection[final_selection['must_choose'] == 0].copy()
                    if len(candidates) == 0:
                        break # No more optional items to remove
                    
                    # Sort by cost descending
                    candidates = candidates.sort_values('cost', ascending=False)
                    
                    removed = False
                    for _, item in candidates.iterrows():
                        temp_selection = final_selection[final_selection['item_id'] != item['item_id']].copy()
                        temp_cost = temp_selection['cost'].sum()
                        temp_labor = temp_selection['labor_hours'].sum()
                        temp_space = temp_selection['space_units'].sum()
                        temp_risk = temp_selection['risk_score'].mean() if len(temp_selection) > 0 else 0.0
                        temp_groups = set(temp_selection['group'].tolist())
                        temp_items_count = len(temp_selection)
                        
                        if (temp_cost <= budget and
                            temp_labor <= labor_limit and
                            temp_space <= space_limit and
                            len(temp_groups) >= min_groups_covered and
                            temp_items_count <= max_items_selected and
                            (len(temp_selection) == 0 or temp_risk <= max_avg_risk)):
                            
                            final_selection = temp_selection
                            final_cost = temp_cost
                            final_labor = temp_labor
                            final_space = temp_space
                            final_risk = temp_risk
                            final_groups = temp_groups
                            final_items_count = temp_items_count
                            removed = True
                            break
                    
                    if not removed:
                        break # Cannot remove more items to satisfy constraints

    # Step 4.5: Generate Output Files
    os.makedirs('submission', exist_ok=True)
    
    # 1. submission/selection.csv
    final_selection.to_csv('submission/selection.csv', index=False)
    
    # 2. submission/report.md
    report_lines = []
    report_lines.append("# Optimization Report")
    report_lines.append("")
    report_lines.append(f"Total Expected Value: {final_value}")
    report_lines.append(f"Items Selected: {len(final_selection)}")
    report_lines.append(f"Budget Used: {final_cost} / {budget}")
    report_lines.append(f"Labor Used: {final_labor} / {labor_limit}")
    report_lines.append(f"Space Used: {final_space} / {space_limit}")
    report_lines.append(f"Avg Risk: {final_risk:.2f} / {max_avg_risk}")
    report_lines.append(f"Groups Covered: {len(final_groups)} / {min_groups_covered}")
    report_lines.append("")
    report_lines.append("Constraints Status:")
    if final_cost <= budget:
        report_lines.append(f"  - Budget: OK")
    else:
        report_lines.append(f"  - Budget: VIOLATED")
    if final_labor <= labor_limit:
        report_lines.append(f"  - Labor: OK")
    else:
        report_lines.append(f"  - Labor: VIOLATED")
    if final_space <= space_limit:
        report_lines.append(f"  - Space: OK")
    else:
        report_lines.append(f"  - Space: VIOLATED")
    if len(final_groups) >= min_groups_covered:
        report_lines.append(f"  - Groups: OK")
    else:
        report_lines.append(f"  - Groups: VIOLATED")
    if len(final_selection) <= max_items_selected:
        report_lines.append(f"  - Max Items: OK")
    else:
        report_lines.append(f"  - Max Items: VIOLATED")
    if len(final_selection) > 0 and final_risk <= max_avg_risk:
        report_lines.append(f"  - Avg Risk: OK")
    else:
        report_lines.append(f"  - Avg Risk: VIOLATED")
    
    with open('submission/report.md', 'w') as f:
        f.write('\n'.join(report_lines))

if __name__ == "__main__":
    solve_lao_030()
