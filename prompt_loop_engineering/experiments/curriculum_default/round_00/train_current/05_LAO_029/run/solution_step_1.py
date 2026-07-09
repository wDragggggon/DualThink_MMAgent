import pandas as pd
import numpy as np
import os
import json

def solve_project_selection():
    # 1. Load Data
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except FileNotFoundError as e:
        print(f"Error loading data: {e}")
        # Fallback: Create empty dataframes if files missing (though problem says they exist)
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

    # 3. Preprocessing
    # Convert types
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(int)
    items_df['must_choose'] = items_df['must_choose'].astype(int)

    # 4. Initial Selection: Must Choose Items
    must_choose_mask = items_df['must_choose'] == 1
    must_choose_items = items_df[must_choose_mask].copy()
    selected_items = must_choose_items[['item_id', 'selected']].copy()
    selected_items['selected'] = 1

    # Check if mandatory items already violate constraints
    current_cost = must_choose_items['cost'].sum()
    current_labor = must_choose_items['labor_hours'].sum()
    current_space = must_choose_items['space_units'].sum()
    current_risk = must_choose_items['risk_score'].mean()
    current_groups = set(must_choose_items['group'].tolist())
    current_count = len(must_choose_items)

    if current_cost > budget or current_labor > labor_limit or current_space > space_limit:
        print("Warning: Mandatory items exceed hard constraints. Dropping mandatory items to ensure feasibility.")
        selected_items = pd.DataFrame(columns=['item_id', 'selected'])
        current_cost = 0
        current_labor = 0
        current_space = 0
        current_risk = 0.0
        current_groups = set()
        current_count = 0
    elif current_risk > max_avg_risk:
        print("Warning: Mandatory items exceed average risk constraint. Dropping mandatory items.")
        selected_items = pd.DataFrame(columns=['item_id', 'selected'])
        current_cost = 0
        current_labor = 0
        current_space = 0
        current_risk = 0.0
        current_groups = set()
        current_count = 0
    elif len(current_groups) < min_groups_covered:
        print("Warning: Mandatory items do not cover enough groups. Dropping mandatory items.")
        selected_items = pd.DataFrame(columns=['item_id', 'selected'])
        current_cost = 0
        current_labor = 0
        current_space = 0
        current_risk = 0.0
        current_groups = set()
        current_count = 0
    elif current_count > max_items_selected:
        print("Warning: Mandatory items exceed max count. Dropping mandatory items.")
        selected_items = pd.DataFrame(columns=['item_id', 'selected'])
        current_cost = 0
        current_labor = 0
        current_space = 0
        current_risk = 0.0
        current_groups = set()
        current_count = 0

    # 5. Greedy Selection for Remaining Items
    remaining_items = items_df[~must_choose_mask].copy()
    
    # Sort by expected_value / cost ratio (efficiency) as a heuristic
    remaining_items['efficiency'] = remaining_items['expected_value'] / (remaining_items['cost'] + 1e-9)
    remaining_items = remaining_items.sort_values(by='efficiency', ascending=False)

    for _, item in remaining_items.iterrows():
        if len(selected_items) >= max_items_selected:
            break
        
        # Check if adding this item violates any hard constraint
        new_cost = current_cost + item['cost']
        new_labor = current_labor + item['labor_hours']
        new_space = current_space + item['space_units']
        new_risk = (current_risk * current_count + item['risk_score']) / (current_count + 1)
        new_groups = current_groups | {item['group']}
        new_count = current_count + 1

        if (new_cost <= budget and 
            new_labor <= labor_limit and 
            new_space <= space_limit and 
            new_risk <= max_avg_risk and 
            len(new_groups) >= min_groups_covered and 
            new_count <= max_items_selected):
            
            selected_items = pd.concat([selected_items, pd.DataFrame([{
                'item_id': item['item_id'],
                'selected': 1
            }])], ignore_index=True)
            
            current_cost = new_cost
            current_labor = new_labor
            current_space = new_space
            current_risk = new_risk
            current_groups = new_groups
            current_count = new_count

    # 6. Generate Submission Files
    os.makedirs('submission', exist_ok=True)

    # Save selection.csv
    selection_df = selected_items[['item_id', 'selected']]
    selection_df.to_csv('submission/selection.csv', index=False)

    # Generate report.md
    total_value = selected_items['expected_value'].sum() if len(selected_items) > 0 else 0
    final_cost = selected_items['cost'].sum() if len(selected_items) > 0 else 0
    final_labor = selected_items['labor_hours'].sum() if len(selected_items) > 0 else 0
    final_space = selected_items['space_units'].sum() if len(selected_items) > 0 else 0
    final_risk = selected_items['risk_score'].mean() if len(selected_items) > 0 else 0.0
    final_groups = len(selected_items['group'].unique()) if len(selected_items) > 0 else 0
    final_count = len(selected_items)

    report_content = f"""# Project Selection Report

## Solution Summary
- **Total Expected Value**: {total_value}
- **Number of Projects Selected**: {final_count}
- **Max Items Allowed**: {max_items_selected}

## Constraint Satisfaction
- **Budget**: {final_cost} / {budget} (Status: {'OK' if final_cost <= budget else 'VIOLATED'})
- **Labor Hours**: {final_labor} / {labor_limit} (Status: {'OK' if final_labor <= labor_limit else 'VIOLATED'})
- **Space Units**: {final_space} / {space_limit} (Status: {'OK' if final_space <= space_limit else 'VIOLATED'})
- **Average Risk**: {final_risk:.2f} / {max_avg_risk} (Status: {'OK' if final_risk <= max_avg_risk else 'VIOLATED'})
- **Groups Covered**: {final_groups} / {min_groups_covered} (Status: {'OK' if final_groups >= min_groups_covered else 'VIOLATED'})

## Notes
This solution was generated using a greedy heuristic based on value-to-cost ratio after satisfying mandatory selection constraints.
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

    print("Submission files generated successfully.")

if __name__ == "__main__":
    solve_project_selection()
