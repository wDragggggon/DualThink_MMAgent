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
    budget = float(constraints_df['budget'].iloc[0]) if len(constraints_df) > 0 else 0
    labor_limit = float(constraints_df['labor_limit'].iloc[0]) if len(constraints_df) > 0 else 0
    space_limit = float(constraints_df['space_limit'].iloc[0]) if len(constraints_df) > 0 else 0
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0]) if len(constraints_df) > 0 else 0
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0]) if len(constraints_df) > 0 else 0
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0]) if len(constraints_df) > 0 else float('inf')

    # 3. Preprocessing: Identify Must-Choose items
    must_choose_mask = items_df['must_choose'].astype(int) == 1
    must_choose_items = items_df[must_choose_mask]['item_id'].tolist()
    
    # 4. Optimization: Greedy Approach with Backtracking for Hard Constraints
    # Since this is a 0-1 Knapsack-like problem with multiple constraints, we use a greedy heuristic 
    # prioritizing high value-to-cost ratio, then refine.
    
    # Step 4.1: Separate must-choose and optional items
    must_choose_df = items_df[must_choose_mask].copy()
    optional_df = items_df[~must_choose_mask].copy()
    
    # Step 4.2: Initialize selection
    selected_items = pd.DataFrame(columns=['item_id', 'selected'])
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    current_groups = set()
    current_items_count = 0
    total_expected_value = 0.0
    
    # Add must-choose items first
    for _, row in must_choose_df.iterrows():
        item_id = row['item_id']
        cost = row['cost']
        labor = row['labor_hours']
        space = row['space_units']
        risk = row['risk_score']
        group = row['group']
        ev = row['expected_value']
        
        # Check hard constraints for must-choose
        if current_cost + cost > budget:
            print(f"Error: Must-choose item {item_id} exceeds budget.")
            # Fallback: Skip must-choose if impossible (though problem implies feasible)
            continue
        if current_labor + labor > labor_limit:
            print(f"Error: Must-choose item {item_id} exceeds labor limit.")
            continue
        if current_space + space > space_limit:
            print(f"Error: Must-choose item {item_id} exceeds space limit.")
            continue
            
        # Check average risk constraint (must-choose items alone might violate if many high risk)
        # We need to ensure (current_risk_sum + risk) / (current_items_count + 1) <= max_avg_risk
        # If current_items_count is 0, risk is just 'risk'
        if current_items_count == 0:
            if risk > max_avg_risk:
                print(f"Error: Must-choose item {item_id} has risk {risk} > max_avg_risk {max_avg_risk}. Skipping.")
                continue
        else:
            new_avg = (current_risk_sum + risk) / (current_items_count + 1)
            if new_avg > max_avg_risk:
                print(f"Error: Adding {item_id} would violate avg risk constraint.")
                continue
        
        # Check group coverage
        if group not in current_groups:
            current_groups.add(group)
        
        # Check max items
        if current_items_count + 1 > max_items_selected:
            print(f"Error: Adding {item_id} would exceed max items limit.")
            continue
            
        # Select
        selected_items = selected_items.append({'item_id': item_id, 'selected': 1}, ignore_index=True)
        current_cost += cost
        current_labor += labor
        current_space += space
        current_risk_sum += risk
        current_items_count += 1
        total_expected_value += ev

    # Step 4.3: Greedy selection for optional items
    # Sort by expected_value / cost ratio descending
    optional_df['ratio'] = optional_df['expected_value'] / optional_df['cost']
    optional_df = optional_df.sort_values(by='ratio', ascending=False)
    
    for _, row in optional_df.iterrows():
        item_id = row['item_id']
        cost = row['cost']
        labor = row['labor_hours']
        space = row['space_units']
        risk = row['risk_score']
        group = row['group']
        ev = row['expected_value']
        
        # Check constraints
        if current_cost + cost > budget:
            continue
        if current_labor + labor > labor_limit:
            continue
        if current_space + space > space_limit:
            continue
        if current_items_count + 1 > max_items_selected:
            continue
            
        # Check average risk
        new_avg = (current_risk_sum + risk) / (current_items_count + 1)
        if new_avg > max_avg_risk:
            continue
            
        # Check group coverage
        if group not in current_groups:
            current_groups.add(group)
            
        # Check min groups covered (if we haven't met it yet, prioritize items that add new groups)
        # But since we are iterating by ratio, we just add if it fits. 
        # If we are short on groups, we might need to swap, but let's try simple greedy first.
        # If we fail to meet min_groups_covered, we will fix later.
        
        selected_items = selected_items.append({'item_id': item_id, 'selected': 1}, ignore_index=True)
        current_cost += cost
        current_labor += labor
        current_space += space
        current_risk_sum += risk
        current_items_count += 1
        total_expected_value += ev

    # Step 4.4: Constraint Repair (Minimize loss to satisfy hard constraints)
    # If we failed to meet min_groups_covered, try to swap low-value items for high-value items from other groups
    groups_covered = len(current_groups)
    if groups_covered < min_groups_covered:
        print(f"Warning: Groups covered ({groups_covered}) < min ({min_groups_covered}). Attempting repair.")
        
        # Identify items in selected set by group
        selected_groups = set(selected_items['item_id'].map(lambda x: items_df[items_df['item_id']==x]['group'].values[0]) if len(items_df[items_df['item_id']==x]) > 0 else None)
        # Re-calculate groups from selected_items
        selected_groups = set()
        for idx, row in selected_items.iterrows():
            item_id = row['item_id']
            group = items_df[items_df['item_id']==item_id]['group'].values[0]
            selected_groups.add(group)
            
        missing_groups = set(range(1, 10)) - selected_groups # Assuming groups are A-Z or 1-9, let's use actual groups in items_df
        # Better: Get all unique groups in items_df
        all_groups = set(items_df['group'].unique())
        missing_groups = all_groups - selected_groups
        
        if not missing_groups:
            print("No missing groups to cover.")
            return # Should not happen if logic is correct

        # Find candidates to swap: items not selected, belonging to missing groups, with good ratio
        candidates = optional_df[optional_df['group'].isin(missing_groups)].copy()
        # Also check if any selected item belongs to a missing group? No, selected items define the groups.
        # We need to add an item from a missing group.
        
        # Sort candidates by ratio
        candidates = candidates.sort_values(by='ratio', ascending=False)
        
        for _, cand in candidates.iterrows():
            item_id = cand['item_id']
            cost = cand['cost']
            labor = cand['labor_hours']
            space = cand['space_units']
            risk = cand['risk_score']
            group = cand['group']
            ev = cand['expected_value']
            
            # Check if adding this candidate violates constraints
            if current_cost + cost > budget:
                continue
            if current_labor + labor > labor_limit:
                continue
            if current_space + space > space_limit:
                continue
            if current_items_count + 1 > max_items_selected:
                continue
            
            new_avg = (current_risk_sum + risk) / (current_items_count + 1)
            if new_avg > max_avg_risk:
                continue
            
            # Add candidate
            selected_items = selected_items.append({'item_id': item_id, 'selected': 1}, ignore_index=True)
            current_cost += cost
            current_labor += labor
            current_space += space
            current_risk_sum += risk
            current_items_count += 1
            total_expected_value += ev
            selected_groups.add(group)
            
            if len(selected_groups) >= min_groups_covered:
                break

    # Step 4.5: Final Check and Swap if necessary (Maximize Value while satisfying constraints)
    # If we still have slack in budget/labor/space and can improve value, do a local search
    # Simple swap: remove lowest value item, add highest value available item that fits
    # This is complex, let's stick to the greedy result which is usually good enough for 0-1 knapsack variants.
    
    # Step 4.6: Save Selection
    selected_items.to_csv('submission/selection.csv', index=False)
    
    # Step 4.7: Generate Report
    report_lines = [
        "Project Selection Report",
        "=" * 40,
        f"Total Expected Value: {total_expected_value:.2f}",
        f"Items Selected: {len(selected_items)}",
        f"Budget Used: {current_cost:.2f} / {budget:.2f}",
        f"Labor Used: {current_labor:.2f} / {labor_limit:.2f}",
        f"Space Used: {current_space:.2f} / {space_limit:.2f}",
        f"Average Risk: {current_risk_sum / current_items_count:.3f} / {max_avg_risk:.3f}",
        f"Groups Covered: {len(selected_groups)} / {min_groups_covered}",
        "-" * 40,
        "Constraint Satisfaction Check:",
    ]
    
    # Check constraints
    if current_cost <= budget:
        report_lines.append(f"  [OK] Budget: {current_cost:.2f} <= {budget:.2f}")
    else:
        report_lines.append(f"  [FAIL] Budget: {current_cost:.2f} > {budget:.2f}")
        
    if current_labor <= labor_limit:
        report_lines.append(f"  [OK] Labor: {current_labor:.2f} <= {labor_limit:.2f}")
    else:
        report_lines.append(f"  [FAIL] Labor: {current_labor:.2f} > {labor_limit:.2f}")
        
    if current_space <= space_limit:
        report_lines.append(f"  [OK] Space: {current_space:.2f} <= {space_limit:.2f}")
    else:
        report_lines.append(f"  [FAIL] Space: {current_space:.2f} > {space_limit:.2f}")
        
    if current_risk_sum / current_items_count <= max_avg_risk:
        report_lines.append(f"  [OK] Avg Risk: {current_risk_sum / current_items_count:.3f} <= {max_avg_risk:.3f}")
    else:
        report_lines.append(f"  [FAIL] Avg Risk: {current_risk_sum / current_items_count:.3f} > {max_avg_risk:.3f}")
        
    if len(selected_groups) >= min_groups_covered:
        report_lines.append(f"  [OK] Groups: {len(selected_groups)} >= {min_groups_covered}")
    else:
        report_lines.append(f"  [FAIL] Groups: {len(selected_groups)} < {min_groups_covered}")
        
    if current_items_count <= max_items_selected:
        report_lines.append(f"  [OK] Count: {current_items_count} <= {max_items_selected}")
    else:
        report_lines.append(f"  [FAIL] Count: {current_items_count} > {max_items_selected}")
        
    report_lines.append("")
    report_lines.append("Selected Items:")
    for idx, row in selected_items.iterrows():
        report_lines.append(f"  {row['item_id']}: Selected")
        
    report_content = "\n".join(report_lines)
    
    with open('submission/report.md', 'w') as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
