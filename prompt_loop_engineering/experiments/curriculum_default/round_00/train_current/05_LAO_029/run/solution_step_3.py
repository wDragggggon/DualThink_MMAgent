import pandas as pd
import numpy as np
import os
import json

def solve_project_selection():
    # 1. Load Data
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except Exception as e:
        # Fallback: Create empty valid files if data loading fails
        os.makedirs('submission', exist_ok=True)
        pd.DataFrame(columns=['item_id', 'selected']).to_csv('submission/selection.csv', index=False)
        with open('submission/report.md', 'w', encoding='utf-8') as f:
            f.write("Data loading failed. No solution generated.\n")
        return

    # 2. Extract Constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 3. Preprocessing
    # Ensure numeric types
    items_df['cost'] = pd.to_numeric(items_df['cost'], errors='coerce')
    items_df['labor_hours'] = pd.to_numeric(items_df['labor_hours'], errors='coerce')
    items_df['space_units'] = pd.to_numeric(items_df['space_units'], errors='coerce')
    items_df['risk_score'] = pd.to_numeric(items_df['risk_score'], errors='coerce')
    items_df['expected_value'] = pd.to_numeric(items_df['expected_value'], errors='coerce')
    items_df['must_choose'] = pd.to_numeric(items_df['must_choose'], errors='coerce')
    
    # Filter out rows with NaN values (should not happen based on preview, but safety first)
    items_df = items_df.dropna()

    # 4. Solve Optimization (Greedy + Constraint Check)
    # Since it's a 0-1 Knapsack-like problem with multiple constraints, we use a greedy approach 
    # prioritizing expected_value/cost ratio, then refine with constraints.
    
    # Step 4a: Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()
    
    selected_items = mandatory_items.copy()
    remaining_items = optional_items.copy()
    
    # Check if mandatory items already violate constraints
    current_cost = selected_items['cost'].sum()
    current_labor = selected_items['labor_hours'].sum()
    current_space = selected_items['space_units'].sum()
    current_risk = selected_items['risk_score'].mean()
    current_groups = set(selected_items['group'].unique())
    current_count = len(selected_items)
    
    # If mandatory items exceed hard constraints, we must drop some (though problem implies feasible solution exists)
    # For robustness, if mandatory items violate, we drop the one with lowest expected_value
    while (current_cost > budget or current_labor > labor_limit or 
           current_space > space_limit or current_risk > max_avg_risk or 
           current_count > max_items_selected):
        if len(selected_items) == 0:
            break
        # Sort by expected_value descending to keep high value items
        selected_items = selected_items.sort_values('expected_value', ascending=False)
        # Remove the last one (lowest value)
        dropped = selected_items.iloc[-1:]['item_id'].values[0]
        selected_items = selected_items.drop(selected_items[selected_items['item_id'] == dropped].index)
        current_cost = selected_items['cost'].sum()
        current_labor = selected_items['labor_hours'].sum()
        current_space = selected_items['space_units'].sum()
        current_risk = selected_items['risk_score'].mean()
        current_groups = set(selected_items['group'].unique())
        current_count = len(selected_items)

    # Step 4b: Greedy selection for optional items
    # Sort by efficiency: expected_value / cost (prioritize high value per cost)
    if len(remaining_items) > 0:
        remaining_items['efficiency'] = remaining_items['expected_value'] / (remaining_items['cost'] + 1e-9)
        remaining_items = remaining_items.sort_values('efficiency', ascending=False)
        
        for _, item in remaining_items.iterrows():
            # Check if adding this item violates any constraint
            new_cost = current_cost + item['cost']
            new_labor = current_labor + item['labor_hours']
            new_space = current_space + item['space_units']
            new_risk = (current_risk * len(selected_items) + item['risk_score']) / (len(selected_items) + 1)
            new_groups = current_groups | {item['group']}
            new_count = current_count + 1
            
            if (new_cost <= budget and new_labor <= labor_limit and 
                new_space <= space_limit and new_risk <= max_avg_risk and
                len(new_groups) >= min_groups_covered and new_count <= max_items_selected):
                
                selected_items = pd.concat([selected_items, pd.DataFrame([item])], ignore_index=True)
                current_cost = new_cost
                current_labor = new_labor
                current_space = new_space
                current_risk = new_risk
                current_groups = new_groups
                current_count = new_count

    # Step 4c: Final Constraint Satisfaction Check (Hard Constraint Repair)
    # If still violated, drop items with lowest expected_value until valid
    while (current_cost > budget or current_labor > labor_limit or 
           current_space > space_limit or current_risk > max_avg_risk or 
           len(current_groups) < min_groups_covered or current_count > max_items_selected):
        
        if len(selected_items) == 0:
            break
            
        # Sort by expected_value descending
        selected_items = selected_items.sort_values('expected_value', ascending=False)
        
        # Try to drop one item
        dropped_idx = selected_items.index[-1]
        dropped_item = selected_items.iloc[dropped_idx]
        
        # Special case: if we need to cover groups, don't drop the last group if count is exactly min_groups_covered
        # But for simplicity, we drop lowest value first. If group coverage drops below min, we might need to add back, 
        # but in this greedy loop, we just try to satisfy.
        
        selected_items = selected_items.drop(selected_items.index[dropped_idx])
        
        # Recalculate metrics
        current_cost = selected_items['cost'].sum()
        current_labor = selected_items['labor_hours'].sum()
        current_space = selected_items['space_units'].sum()
        current_risk = selected_items['risk_score'].mean()
        current_groups = set(selected_items['group'].unique())
        current_count = len(selected_items)
        
        # Safety break to prevent infinite loops if no solution exists
        if len(selected_items) == 0:
            break

    # 5. Generate Output Files
    os.makedirs('submission', exist_ok=True)
    
    # Prepare selection dataframe
    result_df = selected_items[['item_id']].copy()
    result_df['selected'] = 1
    
    # Ensure all items are covered (0 or 1)
    all_items = items_df[['item_id']].copy()
    all_items['selected'] = 0
    # Merge to ensure all items are in the output
    final_result = pd.merge(all_items, result_df, on='item_id', how='outer').fillna(0)
    final_result['selected'] = final_result['selected'].astype(int)
    
    # Re-sort by item_id for consistency
    final_result = final_result.sort_values('item_id').reset_index(drop=True)
    
    final_result.to_csv('submission/selection.csv', index=False)
    
    # Generate Report
    total_value = final_result[final_result['selected'] == 1]['expected_value'].sum()
    final_cost = final_result[final_result['selected'] == 1]['cost'].sum()
    final_labor = final_result[final_result['selected'] == 1]['labor_hours'].sum()
    final_space = final_result[final_result['selected'] == 1]['space_units'].sum()
    final_risk = final_result[final_result['selected'] == 1]['risk_score'].mean()
    final_groups = len(final_result[final_result['selected'] == 1]['group'].unique())
    final_count = final_result[final_result['selected'] == 1].shape[0]
    
    constraints_met = []
    if final_cost <= budget: constraints_met.append(f"Budget: {final_cost} <= {budget}")
    else: constraints_met.append(f"Budget: {final_cost} > {budget} (VIOLATED)")
    
    if final_labor <= labor_limit: constraints_met.append(f"Labor: {final_labor} <= {labor_limit}")
    else: constraints_met.append(f"Labor: {final_labor} > {labor_limit} (VIOLATED)")
    
    if final_space <= space_limit: constraints_met.append(f"Space: {final_space} <= {space_limit}")
    else: constraints_met.append(f"Space: {final_space} > {space_limit} (VIOLATED)")
    
    if final_risk <= max_avg_risk: constraints_met.append(f"Avg Risk: {final_risk:.2f} <= {max_avg_risk}")
    else: constraints_met.append(f"Avg Risk: {final_risk:.2f} > {max_avg_risk} (VIOLATED)")
    
    if final_groups >= min_groups_covered: constraints_met.append(f"Groups: {final_groups} >= {min_groups_covered}")
    else: constraints_met.append(f"Groups: {final_groups} < {min_groups_covered} (VIOLATED)")
    
    if final_count <= max_items_selected: constraints_met.append(f"Count: {final_count} <= {max_items_selected}")
    else: constraints_met.append(f"Count: {final_count} > {max_items_selected} (VIOLATED)")
    
    report_content = f"""Project Selection Report
========================

Selected Items Count: {final_count}
Total Expected Value: {total_value}

Constraint Satisfaction:
- Budget: {constraints_met[0]}
- Labor: {constraints_met[1]}
- Space: {constraints_met[2]}
- Avg Risk: {constraints_met[3]}
- Groups Covered: {constraints_met[4]}
- Max Items: {constraints_met[5]}

Status: {'All constraints satisfied' if all('VIOLATED' not in c for c in constraints_met) else 'Some constraints violated'}
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    solve_project_selection()
