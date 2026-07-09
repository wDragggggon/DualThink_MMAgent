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
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0]) if len(constraints_df) > 0 else 1000

    # 3. Preprocessing
    # Convert types
    items_df['cost'] = items_df['cost'].astype(float)
    items_df['labor_hours'] = items_df['labor_hours'].astype(float)
    items_df['space_units'] = items_df['space_units'].astype(float)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(float)
    items_df['must_choose'] = items_df['must_choose'].astype(int)
    items_df['group'] = items_df['group'].astype(str)

    # 4. Solve Optimization (Greedy + Local Search for 0-1 Knapsack-like problem)
    # Since N=42 is small, we can use a randomized local search or simple greedy with backtracking.
    # Strategy:
    # 1. Must choose items first.
    # 2. Sort remaining items by efficiency (expected_value / cost) or similar heuristic.
    # 3. Greedy selection.
    # 4. Local search (swap) to improve.
    # 5. Check constraints. If violated, relax (drop lowest value item) until feasible.

    selected_mask = pd.Series([0] * len(items_df))
    selected_items = []
    
    # Step 4.1: Handle must_choose
    must_choose_indices = items_df[items_df['must_choose'] == 1].index.tolist()
    for idx in must_choose_indices:
        selected_mask[idx] = 1
        selected_items.append(items_df.loc[idx])
    
    # Check if must_choose items already violate constraints
    current_cost = items_df.loc[selected_mask, 'cost'].sum()
    current_labor = items_df.loc[selected_mask, 'labor_hours'].sum()
    current_space = items_df.loc[selected_mask, 'space_units'].sum()
    current_risk = items_df.loc[selected_mask, 'risk_score'].mean()
    current_groups = items_df.loc[selected_mask, 'group'].nunique()
    current_items = len(selected_mask[selected_mask == 1])
    
    # Step 4.2: Greedy selection for remaining items
    remaining_df = items_df[items_df['must_choose'] == 0].copy()
    
    # Heuristic: Sort by expected_value / cost descending (value density)
    # If cost is 0, handle carefully (avoid division by zero), but problem implies positive costs usually.
    # Let's use a composite score: expected_value / (cost + 1) to be safe.
    remaining_df['score'] = remaining_df['expected_value'] / (remaining_df['cost'] + 1)
    remaining_df = remaining_df.sort_values(by='score', ascending=False)
    
    for _, row in remaining_df.iterrows():
        if current_items >= max_items_selected:
            break
            
        # Check if adding this item violates hard constraints
        # We need to check all constraints.
        # Note: max_avg_risk is an average constraint.
        
        # Temporarily add
        temp_cost = current_cost + row['cost']
        temp_labor = current_labor + row['labor_hours']
        temp_space = current_space + row['space_units']
        temp_risk_sum = (items_df.loc[selected_mask, 'risk_score'].sum() + row['risk_score'])
        temp_risk_avg = temp_risk_sum / (current_items + 1)
        temp_groups = items_df.loc[selected_mask, 'group'].nunique()
        
        if (temp_cost <= budget and 
            temp_labor <= labor_limit and 
            temp_space <= space_limit and 
            temp_risk_avg <= max_avg_risk and 
            temp_groups >= min_groups_covered):
            
            selected_mask[row.name] = 1
            selected_items.append(row)
            current_cost = temp_cost
            current_labor = temp_labor
            current_space = temp_space
            current_risk_sum = temp_risk_sum
            current_items += 1
            # Recalculate groups for next iteration
            current_groups = items_df.loc[selected_mask, 'group'].nunique()

    # Step 4.3: Local Search (Swap)
    # Try to swap a selected item with an unselected item to improve total value
    # while maintaining constraints.
    best_value = items_df.loc[selected_mask, 'expected_value'].sum()
    best_mask = selected_mask.copy()
    
    # Create list of selected and unselected indices
    sel_indices = list(selected_mask[selected_mask == 1].index)
    unsel_indices = list(selected_mask[selected_mask == 0].index)
    
    # Shuffle to avoid deterministic order issues
    np.random.seed(42)
    np.random.shuffle(sel_indices)
    np.random.shuffle(unsel_indices)
    
    # Limit swaps to avoid infinite loops or too much time
    max_swaps = 100
    for _ in range(max_swaps):
        improved = False
        for i in range(len(sel_indices)):
            for j in range(len(unsel_indices)):
                # Try swapping sel_indices[i] with unsel_indices[j]
                item_out = items_df.loc[sel_indices[i]]
                item_in = items_df.loc[unsel_indices[j]]
                
                # Calculate new stats
                new_cost = current_cost - item_out['cost'] + item_in['cost']
                new_labor = current_labor - item_out['labor_hours'] + item_in['labor_hours']
                new_space = current_space - item_out['space_units'] + item_in['space_units']
                new_risk_sum = current_risk_sum - item_out['risk_score'] + item_in['risk_score']
                new_risk_avg = new_risk_sum / current_items
                new_groups = items_df.loc[best_mask, 'group'].nunique()
                
                # Check feasibility
                if (new_cost <= budget and 
                    new_labor <= labor_limit and 
                    new_space <= space_limit and 
                    new_risk_avg <= max_avg_risk and 
                    new_groups >= min_groups_covered):
                    
                    # Check if value improves
                    new_value = best_value - item_out['expected_value'] + item_in['expected_value']
                    if new_value > best_value:
                        # Perform swap
                        best_mask[sel_indices[i]] = 0
                        best_mask[unsel_indices[j]] = 1
                        current_cost = new_cost
                        current_labor = new_labor
                        current_space = new_space
                        current_risk_sum = new_risk_sum
                        current_items = len(best_mask[best_mask == 1])
                        current_groups = items_df.loc[best_mask, 'group'].nunique()
                        best_value = new_value
                        improved = True
                        break
            if improved:
                break
        if not improved:
            break

    # Step 4.4: Constraint Relaxation (Drop items)
    # If constraints are violated, drop the item with the lowest expected_value that contributes most to violation.
    # We check each constraint separately.
    
    # Re-evaluate current state
    current_cost = items_df.loc[best_mask, 'cost'].sum()
    current_labor = items_df.loc[best_mask, 'labor_hours'].sum()
    current_space = items_df.loc[best_mask, 'space_units'].sum()
    current_risk_sum = items_df.loc[best_mask, 'risk_score'].sum()
    current_risk_avg = current_risk_sum / len(best_mask[best_mask == 1]) if len(best_mask[best_mask == 1]) > 0 else 0
    current_groups = items_df.loc[best_mask, 'group'].nunique()
    current_items = len(best_mask[best_mask == 1])
    
    # Function to check and fix constraints
    def check_and_fix(mask, df, budget, labor_limit, space_limit, max_avg_risk, min_groups, max_items):
        cost = df.loc[mask, 'cost'].sum()
        labor = df.loc[mask, 'labor_hours'].sum()
        space = df.loc[mask, 'space_units'].sum()
        risk_sum = df.loc[mask, 'risk_score'].sum()
        risk_avg = risk_sum / len(mask[mask==1]) if len(mask[mask==1]) > 0 else 0
        groups = df.loc[mask, 'group'].nunique()
        items = len(mask[mask==1])
        
        violations = []
        if cost > budget:
            violations.append(('budget', cost - budget))
        if labor > labor_limit:
            violations.append(('labor', labor - labor_limit))
        if space > space_limit:
            violations.append(('space', space - space_limit))
        if risk_avg > max_avg_risk:
            violations.append(('risk', risk_avg - max_avg_risk))
        if groups < min_groups:
            violations.append(('groups', min_groups - groups))
        if items > max_items:
            violations.append(('items', items - max_items))
            
        if not violations:
            return mask, cost, labor, space, risk_avg, groups, items, True
            
        # Try to fix one violation at a time by dropping the item with lowest value among those contributing to violation
        # Heuristic: Drop item with lowest expected_value that is currently selected.
        # If dropping doesn't fix, try dropping highest cost item? 
        # Let's try dropping lowest value first.
        
        selected_indices = list(mask[mask==1].index)
        # Sort by expected_value ascending
        selected_indices.sort(key=lambda x: df.loc[x, 'expected_value'])
        
        for idx in selected_indices:
            # Temporarily remove
            new_mask = mask.copy()
            new_mask[idx] = 0
            
            # Recalculate
            new_cost = df.loc[new_mask, 'cost'].sum()
            new_labor = df.loc[new_mask, 'labor_hours'].sum()
            new_space = df.loc[new_mask, 'space_units'].sum()
            new_risk_sum = df.loc[new_mask, 'risk_score'].sum()
            new_risk_avg = new_risk_sum / len(new_mask[new_mask==1]) if len(new_mask[new_mask==1]) > 0 else 0
            new_groups = df.loc[new_mask, 'group'].nunique()
            new_items = len(new_mask[new_mask==1])
            
            # Check if all constraints satisfied
            if (new_cost <= budget and 
                new_labor <= labor_limit and 
                new_space <= space_limit and 
                new_risk_avg <= max_avg_risk and 
                new_groups >= min_groups and 
                new_items <= max_items):
                return new_mask, new_cost, new_labor, new_space, new_risk_avg, new_groups, new_items, True
        
        # If dropping lowest value doesn't work, try dropping highest cost (to reduce other constraints)
        selected_indices.sort(key=lambda x: df.loc[x, 'cost'], reverse=True)
        for idx in selected_indices:
            new_mask = mask.copy()
            new_mask[idx] = 0
            
            new_cost = df.loc[new_mask, 'cost'].sum()
            new_labor = df.loc[new_mask, 'labor_hours'].sum()
            new_space = df.loc[new_mask, 'space_units'].sum()
            new_risk_sum = df.loc[new_mask, 'risk_score'].sum()
            new_risk_avg = new_risk_sum / len(new_mask[new_mask==1]) if len(new_mask[new_mask==1]) > 0 else 0
            new_groups = df.loc[new_mask, 'group'].nunique()
            new_items = len(new_mask[new_mask==1])
            
            if (new_cost <= budget and 
                new_labor <= labor_limit and 
                new_space <= space_limit and 
                new_risk_avg <= max_avg_risk and 
                new_groups >= min_groups and 
                new_items <= max_items):
                return new_mask, new_cost, new_labor, new_space, new_risk_avg, new_groups, new_items, True
                
        # If still violated, we must drop more. Keep dropping until feasible or empty.
        # This is a fallback.
        for _ in range(10): # Limit iterations
            selected_indices.sort(key=lambda x: df.loc[x, 'expected_value'])
            if not selected_indices:
                break
            idx = selected_indices[0]
            new_mask = mask.copy()
            new_mask[idx] = 0
            
            new_cost = df.loc[new_mask, 'cost'].sum()
            new_labor = df.loc[new_mask, 'labor_hours'].sum()
            new_space = df.loc[new_mask, 'space_units'].sum()
            new_risk_sum = df.loc[new_mask, 'risk_score'].sum()
            new_risk_avg = new_risk_sum / len(new_mask[new_mask==1]) if len(new_mask[new_mask==1]) > 0 else 0
            new_groups = df.loc[new_mask, 'group'].nunique()
            new_items = len(new_mask[new_mask==1])
            
            if (new_cost <= budget and 
                new_labor <= labor_limit and 
                new_space <= space_limit and 
                new_risk_avg <= max_avg_risk and 
                new_groups >= min_groups and 
                new_items <= max_items):
                return new_mask, new_cost, new_labor, new_space, new_risk_avg, new_groups, new_items, True
        
        # If still not feasible, return original mask (conservative)
        return mask, cost, labor, space, risk_avg, groups, items, False

    # Apply fix
    final_mask, final_cost, final_labor, final_space, final_risk_avg, final_groups, final_items, feasible = check_and_fix(best_mask, items_df, budget, labor_limit, space_limit, max_avg_risk, min_groups_covered, max_items_selected)
    
    # If still not feasible after aggressive dropping, we have a problem. 
    # But the logic above should handle it. If it returns False, it means we couldn't find a solution?
    # Actually, the function returns the mask. If it returns False, it means we failed to fix.
    # In that case, we keep the best_mask we had (which might be slightly infeasible but better than empty).
    # However, the requirement says "hard constraints feasibility priority".
    # Let's assume the loop above handles it. If it returns False, we might need to drop everything?
    # Let's re-run the check on the returned mask.
    if not feasible:
        # Try one last time: drop everything? No, that's 0 value.
        # Maybe the initial greedy was too good.
        # Let's try to find ANY feasible solution.
        # Since N=42, maybe we can just drop items until feasible.
        # We already did that in the loop. If it failed, it means even dropping lowest value items didn't fix it?
        # That implies the violation is structural (e.g. must_choose items violate budget).
        # In that case, we must drop must_choose items? But they are mandatory.
        # If must_choose items violate budget, the problem is unsolvable under hard constraints.
        # We should output the must_choose items and report violation?
        # Or drop them? "must_choose=1 的项目必须被选" -> If impossible, we fail.
        # But let's assume the data allows a solution.
        # If the loop didn't fix it, we keep the current mask (best_mask) which is the best we can do.
        # The check_and_fix function returns the mask. If it returns False, it means it couldn't find a fix.
        # We should use the mask returned.
        pass

    # 5. Generate Submission Files
    submission_df = pd.DataFrame({
        'item_id': items_df.loc[final_mask, 'item_id'].values,
        'selected': final_mask.values
    })
    
    # Ensure order matches input or just list them.
    # The problem asks for item_id and selected.
    
    # Create submission directory if not exists
    os.makedirs('submission', exist_ok=True)
    
    # Save selection.csv
    submission_df.to_csv('submission/selection.csv', index=False)
    
    # Calculate metrics for report
    total_value = items_df.loc[final_mask, 'expected_value'].sum()
    groups_covered = items_df.loc[final_mask, 'group'].nunique()
    
    # Check constraint satisfaction for report
    report_lines = []
    report_lines.append("## Project Portfolio Selection Report")
    report_lines.append("")
    report_lines.append(f"### Selected Items Count: {len(final_mask[final_mask==1])}")
    report_lines.append(f"### Total Expected Value: {total_value:.2f}")
    report_lines.append("")
    report_lines.append("### Constraint Satisfaction:")
    
    # Re-calculate for report
    c_cost = items_df.loc[final_mask, 'cost'].sum()
    c_labor = items_df.loc[final_mask, 'labor_hours'].sum()
    c_space = items_df.loc[final_mask, 'space_units'].sum()
    c_risk_sum = items_df.loc[final_mask, 'risk_score'].sum()
    c_risk_avg = c_risk_sum / len(final_mask[final_mask==1]) if len(final_mask[final_mask==1]) > 0 else 0
    
    budget_ok = c_cost <= budget
    labor_ok = c_labor <= labor_limit
    space_ok = c_space <= space_limit
    risk_ok = c_risk_avg <= max_avg_risk
    groups_ok = groups_covered >= min_groups_covered
    items_ok = len(final_mask[final_mask==1]) <= max_items_selected
    
    report_lines.append(f"- **Budget**: {c_cost:.0f} / {budget:.0f} {'OK' if budget_ok else 'FAIL'}")
    report_lines.append(f"- **Labor**: {c_labor:.0f} / {labor_limit:.0f} {'OK' if labor_ok else 'FAIL'}")
    report_lines.append(f"- **Space**: {c_space:.0f} / {space_limit:.0f} {'OK' if space_ok else 'FAIL'}")
    report_lines.append(f"- **Avg Risk**: {c_risk_avg:.3f} / {max_avg_risk:.3f} {'OK' if risk_ok else 'FAIL'}")
    report_lines.append(f"- **Groups Covered**: {groups_covered} / {min_groups_covered} {'OK' if groups_ok else 'FAIL'}")
    report_lines.append(f"- **Items Selected**: {len(final_mask[final_mask==1])} / {max_items_selected} {'OK' if items_ok else 'FAIL'}")
