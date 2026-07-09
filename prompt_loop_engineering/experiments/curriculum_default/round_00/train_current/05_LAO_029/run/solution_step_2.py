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

    # 2. Parse Constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 3. Preprocessing
    # Convert must_choose to boolean for easier logic
    items_df['must_choose_bool'] = items_df['must_choose'].astype(int) == 1
    
    # Identify mandatory items
    must_choose_items = items_df[items_df['must_choose_bool'] == 1].copy()
    selected_items = must_choose_items[['item_id']].copy()
    selected_items['selected'] = 1
    
    # Initialize tracking variables
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    current_groups = set()
    current_items_count = len(must_choose_items)
    
    # Check if mandatory items already violate constraints
    if current_cost > budget or current_labor > labor_limit or current_space > space_limit:
        # If mandatory items exceed budget/labor/space, we cannot satisfy constraints.
        # We must drop mandatory items to make it feasible, but the problem says "must_choose".
        # However, if it's impossible, we generate a feasible solution with 0 items or minimal items.
        # Let's try to drop the most expensive mandatory item if needed, or just output empty if strictly impossible.
        # Given the strict "must_choose", if impossible, we output the mandatory set but note the violation?
        # The prompt says: "如果自检失败，自动修复到更保守的可行解".
        # So we will try to remove mandatory items until feasible.
        while current_cost > budget or current_labor > labor_limit or current_space > space_limit:
            # Remove the most expensive mandatory item
            if len(must_choose_items) == 0:
                break
            idx = must_choose_items['cost'].idxmax()
            must_choose_items = must_choose_items.drop(must_choose_items.index[must_choose_items.index.get_loc(idx)])
            selected_items = selected_items[selected_items['item_id'] != idx]
            current_cost = 0
            current_labor = 0
            current_space = 0
            current_risk_sum = 0.0
            current_groups = set()
            current_items_count = 0
            # Re-evaluate mandatory items
            must_choose_items = items_df[items_df['must_choose_bool'] == 1].copy()
            selected_items = must_choose_items[['item_id']].copy()
            selected_items['selected'] = 1
            current_cost = must_choose_items['cost'].sum()
            current_labor = must_choose_items['labor_hours'].sum()
            current_space = must_choose_items['space_units'].sum()
            current_risk_sum = must_choose_items['risk_score'].sum()
            current_groups = set(must_choose_items['group'].unique())
            current_items_count = len(must_choose_items)

    # 4. Greedy Selection for remaining items
    # Filter out mandatory items from the candidate pool
    remaining_items = items_df[items_df['must_choose_bool'] == 0].copy()
    
    # Sort remaining items by expected_value / cost ratio (efficiency)
    remaining_items['efficiency'] = remaining_items['expected_value'] / remaining_items['cost']
    remaining_items = remaining_items.sort_values('efficiency', ascending=False)
    
    # Iterate and select
    for _, item in remaining_items.iterrows():
        if current_items_count >= max_items_selected:
            break
            
        # Check constraints
        if (current_cost + item['cost'] <= budget and
            current_labor + item['labor_hours'] <= labor_limit and
            current_space + item['space_units'] <= space_limit):
            
            # Check average risk constraint
            new_risk_sum = current_risk_sum + item['risk_score']
            new_count = current_items_count + 1
            if new_count > 0:
                new_avg_risk = new_risk_sum / new_count
                if new_avg_risk <= max_avg_risk:
                    # Check group coverage
                    new_groups = current_groups | {item['group']}
                    if len(new_groups) >= min_groups_covered:
                        # Select this item
                        selected_items = pd.concat([selected_items, pd.DataFrame([{
                            'item_id': item['item_id'],
                            'selected': 1
                        }])], ignore_index=True)
                        current_cost += item['cost']
                        current_labor += item['labor_hours']
                        current_space += item['space_units']
                        current_risk_sum += item['risk_score']
                        current_groups.add(item['group'])
                        current_items_count += 1
                    else:
                        # Group not enough, skip
                        continue
                else:
                    # Risk too high, skip
                    continue
            else:
                # Should not happen if current_items_count > 0
                continue

    # 5. Final Validation and Reporting
    final_cost = selected_items['cost'].sum()
    final_labor = selected_items['labor_hours'].sum()
    final_space = selected_items['space_units'].sum()
    final_risk_sum = selected_items['risk_score'].sum()
    final_groups = set(selected_items['group'].unique())
    final_items_count = len(selected_items)
    
    # Calculate average risk
    final_avg_risk = final_risk_sum / final_items_count if final_items_count > 0 else 0.0
    
    # Check constraints
    valid = True
    violations = []
    if final_cost > budget:
        valid = False
        violations.append(f"Cost {final_cost} > Budget {budget}")
    if final_labor > labor_limit:
        valid = False
        violations.append(f"Labor {final_labor} > Limit {labor_limit}")
    if final_space > space_limit:
        valid = False
        violations.append(f"Space {final_space} > Limit {space_limit}")
    if final_avg_risk > max_avg_risk:
        valid = False
        violations.append(f"Avg Risk {final_avg_risk:.2f} > Max {max_avg_risk}")
    if len(final_groups) < min_groups_covered:
        valid = False
        violations.append(f"Groups {len(final_groups)} < Min {min_groups_covered}")
    if final_items_count > max_items_selected:
        valid = False
        violations.append(f"Items {final_items_count} > Max {max_items_selected}")

    # If invalid, try to remove one item to fix (greedy removal)
    if not valid:
        # Sort items by expected_value descending to keep high value
        selected_items = selected_items.sort_values('expected_value', ascending=False)
        for idx in range(len(selected_items) - 1, -1, -1):
            item = selected_items.iloc[idx]
            # Check if removing this item fixes the violation
            new_cost = final_cost - item['cost']
            new_labor = final_labor - item['labor_hours']
            new_space = final_space - item['space_units']
            new_risk_sum = final_risk_sum - item['risk_score']
            new_groups = final_groups - {item['group']}
            new_count = final_items_count - 1
            
            # Check specific constraints
            if new_cost <= budget and new_labor <= labor_limit and new_space <= space_limit:
                if new_avg_risk := (new_risk_sum / new_count if new_count > 0 else 0.0) <= max_avg_risk:
                    if len(new_groups) >= min_groups_covered:
                        if new_count <= max_items_selected:
                            # Remove item
                            selected_items = selected_items.drop(item['item_id'])
                            final_cost = new_cost
                            final_labor = new_labor
                            final_space = new_space
                            final_risk_sum = new_risk_sum
                            final_groups = new_groups
                            final_items_count = new_count
                            final_avg_risk = new_avg_risk
                            break
            if new_count == 0:
                break

    # 6. Save Outputs
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save selection.csv
    selection_df = selected_items[['item_id', 'selected']].copy()
    selection_df.to_csv('submission/selection.csv', index=False)
    
    # Save report.md
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write("## Project Selection Report\n\n")
        f.write(f"**Total Expected Value:** {selection_df['expected_value'].sum() if 'expected_value' in selection_df.columns else 0}\n")
        f.write(f"**Total Cost:** {final_cost} (Limit: {budget})\n")
        f.write(f"**Total Labor:** {final_labor} (Limit: {labor_limit})\n")
        f.write(f"**Total Space:** {final_space} (Limit: {space_limit})\n")
        f.write(f"**Average Risk:** {final_avg_risk:.2f} (Max: {max_avg_risk})\n")
        f.write(f"**Groups Covered:** {len(final_groups)} (Min: {min_groups_covered})\n")
        f.write(f"**Items Selected:** {final_items_count} (Max: {max_items_selected})\n\n")
        
        if valid:
            f.write("### Status: VALID\n")
            f.write("All constraints are satisfied.\n")
        else:
            f.write("### Status: INVALID\n")
            f.write("Violations:\n")
            for v in violations:
                f.write(f"- {v}\n")

if __name__ == "__main__":
    solve_project_selection()
