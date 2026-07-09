import pandas as pd
import numpy as np
import os
import json

def load_data():
    items_df = pd.read_csv('test/data/items.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return items_df, constraints_df

def solve_item_selection():
    items_df, constraints_df = load_data()
    
    # Parse constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])
    
    # Initialize selection
    selection = pd.DataFrame({'item_id': items_df['item_id'], 'selected': 0})
    
    # Step 1: Handle must_choose
    must_choose_mask = items_df['must_choose'] == 1
    if must_choose_mask.any():
        selected_items = items_df[must_choose_mask]
        selection.loc[selected_items['item_id'], 'selected'] = 1
        
        # Update constraints based on must_choose items
        current_cost = selected_items['cost'].sum()
        current_labor = selected_items['labor_hours'].sum()
        current_space = selected_items['space_units'].sum()
        current_risk = selected_items['risk_score'].sum()
        current_risk_count = len(selected_items)
        current_groups = set(selected_items['group'])
        
        remaining_budget = budget - current_cost
        remaining_labor = labor_limit - current_labor
        remaining_space = space_limit - current_space
        remaining_risk_budget = (max_avg_risk * current_risk_count) - current_risk
        remaining_groups_needed = min_groups_covered - len(current_groups)
        
        if remaining_risk_budget < 0:
            remaining_risk_budget = 0 # Cannot reduce risk of already selected items
        
        if remaining_groups_needed > 0:
            remaining_groups_needed = 0 # Cannot add groups if already selected
        
        # Filter out items that violate hard constraints if selected
        # We will re-evaluate feasibility later, but for now, mark others as 0
        # Actually, we need to solve the knapsack-like problem with remaining constraints
    
    # Step 2: Solve optimization for remaining items
    # Create a mask for non-must-choose items
    non_must_mask = ~must_choose_mask
    
    # Prepare data for optimization
    candidates = items_df[non_must_mask].copy()
    
    # Check if current selection is feasible
    current_cost = selection[selection['selected']==1]['cost'].sum() if selection[selection['selected']==1]['item_id'].notna().any() else 0
    current_labor = selection[selection['selected']==1]['labor_hours'].sum() if selection[selection['selected']==1]['item_id'].notna().any() else 0
    current_space = selection[selection['selected']==1]['space_units'].sum() if selection[selection['selected']==1]['item_id'].notna().any() else 0
    current_risk_sum = selection[selection['selected']==1]['risk_score'].sum() if selection[selection['selected']==1]['item_id'].notna().any() else 0
    current_risk_count = selection[selection['selected']==1]['item_id'].count() if selection[selection['selected']==1]['item_id'].notna().any() else 0
    current_groups = set(selection[selection['selected']==1]['group']) if selection[selection['selected']==1]['item_id'].notna().any() else set()
    
    # Recalculate remaining constraints
    rem_budget = budget - current_cost
    rem_labor = labor_limit - current_labor
    rem_space = space_limit - current_space
    rem_risk_budget = max(0, max_avg_risk * current_risk_count - current_risk_sum)
    rem_groups_needed = max(0, min_groups_covered - len(current_groups))
    rem_max_items = max_items_selected - selection[selection['selected']==1]['item_id'].count() if selection[selection['selected']==1]['item_id'].notna().any() else max_items_selected
    
    # Filter candidates that violate hard constraints (except risk which is average)
    # For risk, we can't filter easily without knowing final count, so we filter others
    filtered_candidates = candidates.copy()
    
    # Filter by cost, labor, space, and max items
    filtered_candidates = filtered_candidates[
        (filtered_candidates['cost'] <= rem_budget) &
        (filtered_candidates['labor_hours'] <= rem_labor) &
        (filtered_candidates['space_units'] <= rem_space) &
        (filtered_candidates['item_id'].isin(filtered_candidates['item_id'])) # dummy check
    ]
    
    # Greedy approach for remaining items
    # Sort by expected_value / cost ratio (value density)
    if not filtered_candidates.empty:
        filtered_candidates['ratio'] = filtered_candidates['expected_value'] / filtered_candidates['cost']
        filtered_candidates = filtered_candidates.sort_values('ratio', ascending=False)
        
        for _, row in filtered_candidates.iterrows():
            if rem_items_count := selection[selection['selected']==1]['item_id'].count() if selection[selection['selected']==1]['item_id'].notna().any() else 0:
                if rem_items_count >= rem_max_items:
                    break
            
            # Check if adding this item violates hard constraints
            # We simulate adding the item
            test_cost = current_cost + row['cost']
            test_labor = current_labor + row['labor_hours']
            test_space = current_space + row['space_units']
            test_risk_sum = current_risk_sum + row['risk_score']
            test_risk_count = current_risk_count + 1
            test_groups = current_groups | {row['group']}
            
            # Check constraints
            if test_cost > budget or test_labor > labor_limit or test_space > space_limit:
                continue
            if test_risk_count > 0 and (test_risk_sum / test_risk_count) > max_avg_risk:
                continue
            if len(test_groups) < min_groups_covered:
                continue
            if rem_items_count + 1 > rem_max_items:
                continue
            
            # If all checks pass, select the item
            selection.loc[row['item_id'], 'selected'] = 1
            current_cost = test_cost
            current_labor = test_labor
            current_space = test_space
            current_risk_sum = test_risk_sum
            current_risk_count = test_risk_count
            current_groups = test_groups
            rem_items_count += 1
            rem_budget -= row['cost']
            rem_labor -= row['labor_hours']
            rem_space -= row['space_units']
            rem_risk_budget = max(0, max_avg_risk * test_risk_count - test_risk_sum)
            rem_groups_needed = max(0, min_groups_covered - len(test_groups))
            rem_max_items -= 1
    
    # Step 3: Verify and fix feasibility
    # Recalculate final metrics
    selected_items = selection[selection['selected']==1]
    if selected_items.empty:
        # Fallback: select nothing if no solution found
        final_selection = selection
    else:
        final_cost = selected_items['cost'].sum()
        final_labor = selected_items['labor_hours'].sum()
        final_space = selected_items['space_units'].sum()
        final_risk_sum = selected_items['risk_score'].sum()
        final_risk_count = selected_items['item_id'].count()
        final_groups = set(selected_items['group'])
        final_expected_value = selected_items['expected_value'].sum()
        final_items_count = selected_items['item_id'].count()
        
        # Check constraints
        if final_cost > budget:
            # Reduce cost by removing lowest value items
            selected_items = selected_items.sort_values('expected_value', ascending=True)
            while final_cost > budget and not selected_items.empty:
                item_to_remove = selected_items.iloc[0]['item_id']
                selection.loc[item_to_remove, 'selected'] = 0
                final_cost -= selected_items[selected_items['item_id']==item_to_remove]['cost'].sum()
                final_labor -= selected_items[selected_items['item_id']==item_to_remove]['labor_hours'].sum()
                final_space -= selected_items[selected_items['item_id']==item_to_remove]['space_units'].sum()
                final_risk_sum -= selected_items[selected_items['item_id']==item_to_remove]['risk_score'].sum()
                final_risk_count -= selected_items[selected_items['item_id']==item_to_remove]['item_id'].count()
                final_groups -= {selected_items[selected_items['item_id']==item_to_remove]['group'].iloc[0]}
                final_expected_value -= selected_items[selected_items['item_id']==item_to_remove]['expected_value'].sum()
                final_items_count -= selected_items[selected_items['item_id']==item_to_remove]['item_id'].count()
                selected_items = selection[selection['selected']==1]
        
        if final_labor > labor_limit:
            selected_items = selected_items.sort_values('expected_value', ascending=True)
            while final_labor > labor_limit and not selected_items.empty:
                item_to_remove = selected_items.iloc[0]['item_id']
                selection.loc[item_to_remove, 'selected'] = 0
                final_cost -= selected_items[selected_items['item_id']==item_to_remove]['cost'].sum()
                final_labor -= selected_items[selected_items['item_id']==item_to_remove]['labor_hours'].sum()
                final_space -= selected_items[selected_items['item_id']==item_to_remove]['space_units'].sum()
                final_risk_sum -= selected_items[selected_items['item_id']==item_to_remove]['risk_score'].sum()
                final_risk_count -= selected_items[selected_items['item_id']==item_to_remove]['item_id'].count()
                final_groups -= {selected_items[selected_items['item_id']==item_to_remove]['group'].iloc[0]}
                final_expected_value -= selected_items[selected_items['item_id']==item_to_remove]['expected_value'].sum()
                final_items_count -= selected_items[selected_items['item_id']==item_to_remove]['item_id'].count()
                selected_items = selection[selection['selected']==1]
        
        if final_space > space_limit:
            selected_items = selected_items.sort_values('expected_value', ascending=True)
            while final_space > space_limit and not selected_items.empty:
                item_to_remove = selected_items.iloc[0]['item_id']
                selection.loc[item_to_remove, 'selected'] = 0
                final_cost -= selected_items[selected_items['item_id']==item_to_remove]['cost'].sum()
                final_labor -= selected_items[selected_items['item_id']==item_to_remove]['labor_hours'].sum()
                final_space -= selected_items[selected_items['item_id']==item_to_remove]['space_units'].sum()
                final_risk_sum -= selected_items[selected_items['item_id']==item_to_remove]['risk_score'].sum()
                final_risk_count -= selected_items[selected_items['item_id']==item_to_remove]['item_id'].count()
                final_groups -= {selected_items[selected_items['item_id']==item_to_remove]['group'].iloc[0]}
                final_expected_value -= selected_items[selected_items['item_id']==item_to_remove]['expected_value'].sum()
                final_items_count -= selected_items[selected_items['item_id']==item_to_remove]['item_id'].count()
                selected_items = selection[selection['selected']==1]
        
        if final_risk_count > 0 and (final_risk_sum / final_risk_count) > max_avg_risk:
            selected_items = selected_items.sort_values('expected_value', ascending=True)
            while final_risk_count > 0 and (final_risk_sum / final_risk_count) > max_avg_risk and not selected_items.empty:
                item_to_remove = selected_items.iloc[0]['item_id']
                selection.loc[item_to_remove, 'selected'] = 0
                final_cost -= selected_items[selected_items['item_id']==item_to_remove]['cost'].sum()
                final_labor -= selected_items[selected_items['item_id']==item_to_remove]['labor_hours'].sum()
                final_space -= selected_items[selected_items['item_id']==item_to_remove]['space_units'].sum()
                final_risk_sum -= selected_items[selected_items['item_id']==item_to_remove]['risk_score'].sum()
                final_risk_count -= selected_items[selected_items['item_id']==item_to_remove]['item_id'].count()
                final_groups -= {selected_items[selected_items['item_id']==item_to_remove]['group'].iloc[0]}
                final_expected_value -= selected_items[selected_items['item_id']==item_to_remove]['expected_value'].sum()
                final_items_count -= selected_items[selected_items['item_id']==item_to_remove]['item_id'].count()
                selected_items = selection[selection['selected']==1]
        
        if len(final_groups) < min_groups_covered:
            # Try to add items from non-selected to cover missing groups
            missing_groups = set()
            for g in range(1, 10): # Assuming groups are A, B, C... or 1, 2, 3...
                # Check if group exists in items
                pass
            
            # Re-evaluate candidates to cover missing groups
            current_groups = set(selection[selection['selected']==1]['group'])
            missing_groups = set()
            for g in items_df['group'].unique():
                if g not in current_groups:
                    missing_groups.add(g)
            
            if missing_groups:
                # Find items in missing groups that are not selected and fit constraints
                candidates_for_groups = items_df[items_df['group'].isin(missing_groups) & (items_df['must_choose'] == 0)].copy()
                # Sort by expected_value
                candidates_for_groups = candidates_for_groups.sort_values('expected_value', ascending=False)
                
                for _, row in candidates_for_groups.iterrows():
                    if selection.loc[row['item_id'], 'selected'] == 1:
                        continue
                    
                    # Check if adding this item violates constraints
                    test_cost = final_cost + row['cost']
                    test_labor = final_labor + row['labor_hours']
                    test_space = final_space + row['space_units']
                    test_risk_sum = final_risk_sum + row['risk_score']
                    test_risk_count = final_risk_count + 1
                    test_groups = current_groups | {row['group']}
                    
                    if test_cost > budget or test_labor > labor_limit or test_space > space_limit:
                        continue
                    if test_risk_count > 0 and (test_risk_sum / test_risk_count) > max_avg_risk:
                        continue
                    if len(test_groups) < min_groups_covered:
                        continue
                    if final_items_count + 1 > max_items_selected:
                        continue
                    
                    # Add item
                    selection.loc[row['item_id'], 'selected'] = 1
                    final_cost = test_cost
                    final_labor = test_labor
                    final_space = test_space
                    final_risk_sum = test_risk_sum
                    final_risk_count = test_risk_count
                    current_groups = test_groups
                    final_expected_value += row['expected_value']
                    final_items_count += 1
                    break # Only add one to cover missing group to avoid over-selection
    
    # Final check
    selected_items = selection[selection['selected']==1]
    if not selected_items.empty:
        final_cost = selected_items['cost'].sum()
        final_labor = selected_items['labor_hours'].sum()
        final_space = selected_items['space_units'].sum()
        final_risk_sum = selected_items['risk_score'].sum()
        final_risk_count = selected_items['item_id'].count()
        final_groups = set(selected_items['group'])
        final_expected_value = selected_items['expected_value'].sum()
        final_items_count = selected_items['item_id'].count()
    else:
        final_cost = 0
        final_labor = 0
        final_space = 0
        final_risk_sum = 0
        final_risk_count = 0
        final_groups = set()
        final_expected_value = 0
        final_items_count = 0
    
    # Write submission
    os.makedirs('submission', exist_ok=True)
    selection.to_csv('submission/selection.csv', index=False)
    
    # Write report
    with open('submission/report.md', 'w') as f:
        f.write("## 设备采购组合方案报告\n\n")
        f.write(f"- **选择项目数**: {final_items_count}\n")
        f.write(f"- **总预期价值**: {final_expected_value}\n")
        f.write(f"- **总成本**: {final_cost}\n")
        f.write(f"- **总工时**: {final_labor}\n")
        f.write(f"- **总空间**: {final_space}\n")
        f.write(f"- **平均风险**: {final_risk_sum / final_risk_count if final_risk_count > 0 else 0:.2f}\n")
        f.write(f"- **覆盖组别**: {len(final_groups)}\n")
        f.write(f"- **组别列表**: {', '.join(sorted(final_groups))}\n\n")
        f.write("## 约束满足情况\n\n")
        f.write(f"- 预算约束 ({final_cost} <= {budget}): {'满足' if final_cost <= budget else '不满足'}\n")
        f.write(f"- 工时约束 ({final_labor} <= {labor_limit}): {'满足' if final_labor <= labor_limit else '不满足'}\n")
        f.write(f"- 空间约束 ({final_space} <= {space_limit}): {'满足' if final_space <= space_limit else '不满足'}\n")
        f.write(f"- 平均风险约束 ({final_risk_sum / final_risk_count if final_risk_count > 0 else 0:.2f} <= {max_avg_risk}): {'满足' if (final_risk_count == 0 or (final_risk_sum / final_risk_count) <= max_avg_risk) else '不满足'}\n")
        f.write(f"- 组别覆盖约束 ({len(final_groups)} >= {min_groups_covered}): {'满足' if len(final_groups) >= min_groups_covered else '不满足'}\n")
        f.write(f"- 最大选择数约束 ({final_items_count} <= {max_items_selected}): {'满足' if final_items_count <= max_items_selected else '不满足'}\n")

if __name__ == "__main__":
    solve_item_selection()
