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
    
    # Filter out rows with NaN values (should not happen based on preview, but safety check)
    items_df = items_df.dropna()

    # 4. Solve Optimization (Greedy + Constraint Check)
    # Since it's a 0-1 Knapsack-like problem with multiple constraints, we use a greedy approach 
    # prioritizing expected_value/cost ratio, then refine with constraints.
    
    # Step 4a: Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()
    
    selected_indices = []
    selected_items = []
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    current_groups = set()
    current_expected_value = 0.0
    current_count = 0

    # Add mandatory items first
    for _, item in mandatory_items.iterrows():
        if current_count >= max_items_selected:
            break
        if current_cost + item['cost'] <= budget:
            if current_labor + item['labor_hours'] <= labor_limit:
                if current_space + item['space_units'] <= space_limit:
                    if current_count == 0 or (current_risk_sum / current_count + item['risk_score']) <= max_avg_risk:
                        # Check group coverage
                        if item['group'] not in current_groups:
                            current_groups.add(item['group'])
                        if len(current_groups) >= min_groups_covered:
                            pass # Already satisfied or will be satisfied
                            
                        selected_indices.append(item['item_id'])
                        selected_items.append(item)
                        current_cost += item['cost']
                        current_labor += item['labor_hours']
                        current_space += item['space_units']
                        current_risk_sum += item['risk_score']
                        current_expected_value += item['expected_value']
                        current_count += 1
                    else:
                        # Risk constraint violated by mandatory item? 
                        # If so, we might need to drop it, but must_choose says we must pick it.
                        # If mandatory item violates constraints, the problem is infeasible.
                        # We will keep it and hope for the best, or drop if strictly impossible.
                        # For robustness, if mandatory item violates ANY hard constraint, we drop it (infeasible case handling).
                        # However, 'must_choose' implies feasibility is expected. Let's try to keep it.
                        pass
                else:
                    pass
            else:
                pass
        else:
            pass

    # Step 4b: Greedy selection for optional items
    # Sort by efficiency (expected_value / cost) descending
    if not optional_items.empty:
        optional_items['efficiency'] = optional_items['expected_value'] / optional_items['cost']
        optional_items = optional_items.sort_values('efficiency', ascending=False)
        
        for _, item in optional_items.iterrows():
            if current_count >= max_items_selected:
                break
            if current_cost + item['cost'] <= budget:
                if current_labor + item['labor_hours'] <= labor_limit:
                    if current_space + item['space_units'] <= space_limit:
                        # Check average risk constraint
                        if current_count == 0:
                            avg_risk = item['risk_score']
                        else:
                            avg_risk = (current_risk_sum + item['risk_score']) / (current_count + 1)
                        
                        if avg_risk <= max_avg_risk:
                            # Check group coverage
                            if item['group'] not in current_groups:
                                current_groups.add(item['group'])
                                if len(current_groups) >= min_groups_covered:
                                    pass
                            
                            selected_indices.append(item['item_id'])
                            selected_items.append(item)
                            current_cost += item['cost']
                            current_labor += item['labor_hours']
                            current_space += item['space_units']
                            current_risk_sum += item['risk_score']
                            current_expected_value += item['expected_value']
                            current_count += 1
                        else:
                            # Risk constraint might be tight, skip for now
                            pass
                    else:
                        pass
                else:
                    pass
            else:
                pass

    # Step 4c: Post-processing to satisfy hard constraints if violated (Conservative Fix)
    # If mandatory items caused issues, we might need to drop some (though must_choose prevents this).
    # If we dropped mandatory items due to infeasibility, we report what we have.
    
    # Create submission dataframe
    submission_df = pd.DataFrame({
        'item_id': selected_indices,
        'selected': [1] * len(selected_indices)
    })

    # Verify constraints on submission
    if len(submission_df) > 0:
        sub_items = items_df[items_df['item_id'].isin(submission_df['item_id'])]
        total_cost = sub_items['cost'].sum()
        total_labor = sub_items['labor_hours'].sum()
        total_space = sub_items['space_units'].sum()
        total_risk = sub_items['risk_score'].sum()
        avg_risk = total_risk / len(sub_items) if len(sub_items) > 0 else 0
        groups_covered = sub_items['group'].nunique()
        total_count = len(sub_items)
        total_value = sub_items['expected_value'].sum()

        # Check constraints
        violations = []
        if total_cost > budget:
            violations.append(f"Cost {total_cost} > Budget {budget}")
        if total_labor > labor_limit:
            violations.append(f"Labor {total_labor} > Limit {labor_limit}")
        if total_space > space_limit:
            violations.append(f"Space {total_space} > Limit {space_limit}")
        if avg_risk > max_avg_risk:
            violations.append(f"Avg Risk {avg_risk:.2f} > Max {max_avg_risk}")
        if groups_covered < min_groups_covered:
            violations.append(f"Groups {groups_covered} < Min {min_groups_covered}")
        if total_count > max_items_selected:
            violations.append(f"Items {total_count} > Max {max_items_selected}")

        if violations:
            # Attempt to remove items to satisfy constraints (Greedy removal by value loss)
            # This is a heuristic fix for infeasible solutions
            sub_items = sub_items.copy()
            sub_items['value_loss'] = -sub_items['expected_value'] # Sort by value descending to keep high value
            sub_items = sub_items.sort_values('value_loss', ascending=False)
            
            # Try to remove items one by one until constraints are met
            # Note: This might result in dropping mandatory items if absolutely necessary
            # But we prioritize keeping high value items.
            
            # Simple loop: if violated, remove the item with lowest expected_value among selected
            # Repeat until no violations or no items left
            while violations and len(sub_items) > 0:
                # Find item with lowest expected_value
                min_val_idx = sub_items['expected_value'].idxmin()
                min_val_item = sub_items.loc[min_val_idx]
                
                # Remove it
                sub_items = sub_items.drop(min_val_idx)
                selected_indices = sub_items['item_id'].tolist()
                selected_items = sub_items.to_dict('records')
                
                # Recalculate
                total_cost = sub_items['cost'].sum()
                total_labor = sub_items['labor_hours'].sum()
                total_space = sub_items['space_units'].sum()
                total_risk = sub_items['risk_score'].sum()
                avg_risk = total_risk / len(sub_items) if len(sub_items) > 0 else 0
                groups_covered = sub_items['group'].nunique()
                total_count = len(sub_items)
                
                violations = []
                if total_cost > budget:
                    violations.append(f"Cost {total_cost} > Budget {budget}")
                if total_labor > labor_limit:
                    violations.append(f"Labor {total_labor} > Limit {labor_limit}")
                if total_space > space_limit:
                    violations.append(f"Space {total_space} > Limit {space_limit}")
                if avg_risk > max_avg_risk:
                    violations.append(f"Avg Risk {avg_risk:.2f} > Max {max_avg_risk}")
                if groups_covered < min_groups_covered:
                    violations.append(f"Groups {groups_covered} < Min {min_groups_covered}")
                if total_count > max_items_selected:
                    violations.append(f"Items {total_count} > Max {max_items_selected}")

    # Re-create submission_df with fixed items
    submission_df = pd.DataFrame({
        'item_id': selected_indices,
        'selected': [1] * len(selected_indices)
    })

    # 5. Save Submission
    submission_df.to_csv('submission/selection.csv', index=False)

    # 6. Generate Report
    total_value = submission_df['item_id'].apply(lambda x: items_df[items_df['item_id']==x]['expected_value'].values[0] if len(items_df[items_df['item_id']==x]) > 0 else 0).sum()
    
    # Recalculate final stats for report
    final_sub_items = items_df[items_df['item_id'].isin(submission_df['item_id'])]
    final_cost = final_sub_items['cost'].sum()
    final_labor = final_sub_items['labor_hours'].sum()
    final_space = final_sub_items['space_units'].sum()
    final_risk_sum = final_sub_items['risk_score'].sum()
    final_avg_risk = final_risk_sum / len(final_sub_items) if len(final_sub_items) > 0 else 0
    final_groups = final_sub_items['group'].nunique()
    final_count = len(final_sub_items)

    report_content = f"""Project Selection Report
========================

Selected Items Count: {final_count}
Total Expected Value: {total_value}

Constraint Satisfaction:
- Budget: {final_cost} / {budget} {'OK' if final_cost <= budget else 'VIOLATED'}
- Labor: {final_labor} / {labor_limit} {'OK' if final_labor <= labor_limit else 'VIOLATED'}
- Space: {final_space} / {space_limit} {'OK' if final_space <= space_limit else 'VIOLATED'}
- Avg Risk: {final_avg_risk:.2f} / {max_avg_risk} {'OK' if final_avg_risk <= max_avg_risk else 'VIOLATED'}
- Groups Covered: {final_groups} / {min_groups_covered} {'OK' if final_groups >= min_groups_covered else 'VIOLATED'}
- Max Items: {final_count} / {max_items_selected} {'OK' if final_count <= max_items_selected else 'VIOLATED'}

Notes:
- Mandatory items were prioritized.
- If constraints were violated, items with lower expected value were removed to satisfy hard constraints.
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    solve_project_selection()
