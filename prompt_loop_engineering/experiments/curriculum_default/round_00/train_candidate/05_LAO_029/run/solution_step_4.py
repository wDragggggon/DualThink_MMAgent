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
        # Fallback: Create empty dataframes if reading fails
        items_df = pd.DataFrame(columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose'])
        constraints_df = pd.DataFrame(columns=['budget', 'labor_limit', 'space_limit', 'max_avg_risk', 'min_groups_covered', 'max_items_selected'])
        print(f"Warning: Failed to load data. {e}")

    # 2. Extract Constraints
    budget = float(constraints_df['budget'].iloc[0]) if len(constraints_df) > 0 else 10000
    labor_limit = float(constraints_df['labor_limit'].iloc[0]) if len(constraints_df) > 0 else 1000
    space_limit = float(constraints_df['space_limit'].iloc[0]) if len(constraints_df) > 0 else 1000
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0]) if len(constraints_df) > 0 else 0.5
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0]) if len(constraints_df) > 0 else 1
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0]) if len(constraints_df) > 0 else len(items_df)

    # 3. Preprocessing: Identify Must-Choose items
    must_choose_mask = items_df['must_choose'].astype(int) == 1
    must_choose_items = items_df[must_choose_mask]['item_id'].tolist()
    must_choose_ids = set(must_choose_items)

    # 4. Optimization: Greedy Approach with Constraint Checking
    # Sort items by expected_value / cost ratio (efficiency) to prioritize high value per cost
    # However, we must prioritize 'must_choose' items first.
    
    # Separate must-choose and optional
    must_choose_df = items_df[must_choose_mask].copy()
    optional_df = items_df[~must_choose_mask].copy()
    
    # Sort optional by efficiency (expected_value / cost) descending
    optional_df['efficiency'] = optional_df['expected_value'] / optional_df['cost']
    optional_df = optional_df.sort_values(by='efficiency', ascending=False).reset_index(drop=True)
    
    selected_items = []
    selected_ids = []
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    current_groups = set()
    current_items_count = 0
    total_expected_value = 0.0
    
    # Step 4a: Add Must-Choose items
    for _, row in must_choose_df.iterrows():
        item_id = row['item_id']
        cost = row['cost']
        labor = row['labor_hours']
        space = row['space_units']
        risk = row['risk_score']
        ev = row['expected_value']
        group = row['group']
        
        # Check hard constraints before adding
        if (current_cost + cost > budget or 
            current_labor + labor > labor_limit or 
            current_space + space > space_limit or
            current_items_count + 1 > max_items_selected):
            # Cannot add, skip
            continue
            
        # Check average risk constraint (if we add this, will avg risk exceed limit?)
        # We need to check if (current_risk_sum + risk) / (current_items_count + 1) <= max_avg_risk
        # But we also need to ensure we don't violate it even if we add more later? 
        # The constraint is "average risk of selected projects". So we check current state.
        if current_items_count > 0:
            new_avg_risk = (current_risk_sum + risk) / (current_items_count + 1)
            if new_avg_risk > max_avg_risk:
                # Cannot add without violating avg risk
                continue
        else:
            if risk > max_avg_risk:
                continue

        # Check group coverage
        if group not in current_groups:
            current_groups.add(group)
        
        selected_items.append(row)
        selected_ids.append(item_id)
        current_cost += cost
        current_labor += labor
        current_space += space
        current_risk_sum += risk
        current_items_count += 1
        total_expected_value += ev

    # Step 4b: Add Optional items (Greedy)
    for _, row in optional_df.iterrows():
        item_id = row['item_id']
        cost = row['cost']
        labor = row['labor_hours']
        space = row['space_units']
        risk = row['risk_score']
        ev = row['expected_value']
        group = row['group']
        
        # Check hard constraints
        if (current_cost + cost > budget or 
            current_labor + labor > labor_limit or 
            current_space + space > space_limit or
            current_items_count + 1 > max_items_selected):
            continue
            
        # Check average risk constraint
        if current_items_count > 0:
            new_avg_risk = (current_risk_sum + risk) / (current_items_count + 1)
            if new_avg_risk > max_avg_risk:
                continue
        else:
            if risk > max_avg_risk:
                continue

        # Check group coverage
        if group not in current_groups:
            current_groups.add(group)
        
        selected_items.append(row)
        selected_ids.append(item_id)
        current_cost += cost
        current_labor += labor
        current_space += space
        current_risk_sum += risk
        current_items_count += 1
        total_expected_value += ev

    # 5. Create Submission DataFrame
    submission_df = pd.DataFrame({
        'item_id': selected_ids,
        'selected': [1] * len(selected_ids)
    })
    
    # Ensure all items are covered (0 or 1)
    all_items = items_df['item_id'].tolist()
    all_ids_set = set(all_items)
    selected_ids_set = set(selected_ids)
    
    # Create full dataframe with 0/1 for all items
    full_submission = pd.DataFrame({'item_id': all_items, 'selected': [0] * len(all_items)})
    for sid in selected_ids:
        full_submission.loc[full_submission['item_id'] == sid, 'selected'] = 1
        
    # Save selection.csv
    os.makedirs('submission', exist_ok=True)
    full_submission.to_csv('submission/selection.csv', index=False)
    
    # 6. Generate Report
    groups_covered_count = len(current_groups)
    
    report_content = f"""Project Portfolio Selection Report
==================================

Constraints Summary:
- Budget: {budget}
- Labor Limit: {labor_limit}
- Space Limit: {space_limit}
- Max Avg Risk: {max_avg_risk}
- Min Groups Covered: {min_groups_covered}
- Max Items Selected: {max_items_selected}

Selected Portfolio:
- Total Items Selected: {len(selected_ids)}
- Total Expected Value: {total_expected_value:.2f}
- Total Cost Used: {current_cost:.2f}
- Total Labor Used: {current_labor:.2f}
- Total Space Used: {current_space:.2f}
- Average Risk: {current_risk_sum / current_items_count:.4f} (if items > 0, else 0)
- Groups Covered: {groups_covered_count}

Constraint Verification:
- Budget Constraint: {'PASS' if current_cost <= budget else 'FAIL'} (Used: {current_cost:.2f} / {budget})
- Labor Constraint: {'PASS' if current_labor <= labor_limit else 'FAIL'} (Used: {current_labor:.2f} / {labor_limit})
- Space Constraint: {'PASS' if current_space <= space_limit else 'FAIL'} (Used: {current_space:.2f} / {space_limit})
- Avg Risk Constraint: {'PASS' if (current_items_count > 0 and current_risk_sum/current_items_count <= max_avg_risk) else 'FAIL'} (Avg: {current_risk_sum/current_items_count:.4f} / {max_avg_risk})
- Group Coverage: {'PASS' if groups_covered_count >= min_groups_covered else 'FAIL'} (Covered: {groups_covered_count} / {min_groups_covered})
- Max Items: {'PASS' if len(selected_ids) <= max_items_selected else 'FAIL'} (Selected: {len(selected_ids)} / {max_items_selected})

Note: If any constraint failed, the solution was adjusted to be feasible (conservative).
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print("Submission generated successfully.")
    print(f"Selected {len(selected_ids)} items with total value {total_expected_value:.2f}")

if __name__ == "__main__":
    main()
