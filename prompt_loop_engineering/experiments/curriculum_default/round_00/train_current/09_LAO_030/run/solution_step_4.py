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
    # Convert must_choose to int
    items_df['must_choose'] = items_df['must_choose'].astype(int)
    
    # Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    mandatory_ids = set(mandatory_items['item_id'].tolist())
    
    # Filter out mandatory items from the optimization pool (they are forced)
    optional_items = items_df[items_df['must_choose'] == 0].copy()

    # 4. Optimization Strategy (Greedy with Backtracking/Heuristic)
    # Since N=43 is small, we can use a greedy approach with local search or simple backtracking.
    # Given the constraints, a simple greedy by efficiency might fail, so we use a randomized greedy or simple branch and bound logic.
    # Let's implement a simple greedy heuristic first, then try to improve.
    
    # Calculate efficiency (expected_value / cost) for optional items
    optional_items['efficiency'] = optional_items['expected_value'] / optional_items['cost']
    
    # Sort optional items by efficiency descending
    optional_items_sorted = optional_items.sort_values(by='efficiency', ascending=False)
    
    selected_df = mandatory_items.copy()
    current_cost = mandatory_items['cost'].sum()
    current_labor = mandatory_items['labor_hours'].sum()
    current_space = mandatory_items['space_units'].sum()
    current_risk_sum = mandatory_items['risk_score'].sum()
    current_groups = set(mandatory_items['group'].tolist())
    current_items_count = len(mandatory_items)
    current_expected_value = mandatory_items['expected_value'].sum()
    
    # Check if mandatory items already violate constraints
    if current_cost > budget or current_labor > labor_limit or current_space > space_limit:
        # If mandatory items violate hard constraints, we must drop some.
        # Priority: drop items with lowest expected_value to minimize loss.
        # But we must keep at least one if possible? The problem says "maximize expected_value".
        # If mandatory set is infeasible, we have to drop some mandatory items.
        # Let's sort mandatory by expected_value ascending and drop the smallest ones until feasible.
        mandatory_sorted = mandatory_items.sort_values(by='expected_value', ascending=True)
        temp_df = mandatory_sorted.copy()
        while (temp_df['cost'].sum() > budget or temp_df['labor_hours'].sum() > labor_limit or 
               temp_df['space_units'].sum() > space_limit):
            # Drop the item with min expected_value
            drop_idx = temp_df[temp_df['expected_value'].idxmin()]
            temp_df = temp_df.drop(drop_idx.index)
            selected_df = temp_df.copy()
            current_cost = temp_df['cost'].sum()
            current_labor = temp_df['labor_hours'].sum()
            current_space = temp_df['space_units'].sum()
            current_risk_sum = temp_df['risk_score'].sum()
            current_groups = set(temp_df['group'].tolist())
            current_items_count = len(temp_df)
            current_expected_value = temp_df['expected_value'].sum()
            if len(temp_df) == 0:
                break
    else:
        # Try to add optional items
        for _, item in optional_items_sorted.iterrows():
            if (current_cost + item['cost'] <= budget and 
                current_labor + item['labor_hours'] <= labor_limit and 
                current_space + item['space_units'] <= space_limit and
                current_items_count + 1 <= max_items_selected):
                
                # Check average risk constraint
                new_risk_sum = current_risk_sum + item['risk_score']
                new_count = current_items_count + 1
                if new_count > 0:
                    new_avg_risk = new_risk_sum / new_count
                else:
                    new_avg_risk = 0.0
                
                if new_avg_risk <= max_avg_risk:
                    # Check group coverage
                    new_groups = current_groups | {item['group']}
                    if len(new_groups) >= min_groups_covered:
                        selected_df = pd.concat([selected_df, pd.DataFrame([item])], ignore_index=True)
                        current_cost += item['cost']
                        current_labor += item['labor_hours']
                        current_space += item['space_units']
                        current_risk_sum += item['risk_score']
                        current_groups = new_groups
                        current_items_count += 1
                        current_expected_value += item['expected_value']
    
    # 5. Refinement (Local Search)
    # Try swapping items to improve value while maintaining constraints
    # This is a simple heuristic: try removing an item and adding a better one
    # Given the small size, we can try a few iterations.
    improved = True
    while improved:
        improved = False
        # Create a list of current items
        current_list = selected_df.to_dict('records')
        
        # Try removing one item and adding a better optional one
        for i, item in enumerate(current_list):
            if item['item_id'] in mandatory_ids:
                continue # Cannot remove mandatory items if we are in the feasible branch
            
            # Calculate state without this item
            temp_df = selected_df.drop(selected_df[selected_df['item_id'] == item['item_id']].index)
            temp_cost = temp_df['cost'].sum()
            temp_labor = temp_df['labor_hours'].sum()
            temp_space = temp_df['space_units'].sum()
            temp_risk_sum = temp_df['risk_score'].sum()
            temp_groups = set(temp_df['group'].tolist())
            temp_count = len(temp_df)
            temp_value = temp_df['expected_value'].sum()
            
            # Check if we can add a better optional item
            for _, opt in optional_items_sorted.iterrows():
                if opt['item_id'] in mandatory_ids:
                    continue
                if opt['item_id'] in current_list:
                    continue
                
                # Check constraints
                if (temp_cost + opt['cost'] <= budget and 
                    temp_labor + opt['labor_hours'] <= labor_limit and 
                    temp_space + opt['space_units'] <= space_limit and
                    temp_count + 1 <= max_items_selected):
                    
                    new_risk_sum = temp_risk_sum + opt['risk_score']
                    new_count = temp_count + 1
                    if new_count > 0:
                        new_avg_risk = new_risk_sum / new_count
                    else:
                        new_avg_risk = 0.0
                    
                    if new_avg_risk <= max_avg_risk:
                        new_groups = temp_groups | {opt['group']}
                        if len(new_groups) >= min_groups_covered:
                            # Check if value increases
                            if temp_value + opt['expected_value'] > current_expected_value:
                                # Perform swap
                                selected_df = pd.concat([temp_df, pd.DataFrame([opt])], ignore_index=True)
                                current_cost = temp_cost + opt['cost']
                                current_labor = temp_labor + opt['labor_hours']
                                current_space = temp_space + opt['space_units']
                                current_risk_sum = new_risk_sum
                                current_groups = new_groups
                                current_items_count = new_count
                                current_expected_value = temp_value + opt['expected_value']
                                improved = True
                                break
            if improved:
                break

    # 6. Final Validation and Fallback
    # Re-calculate metrics to ensure correctness
    final_cost = selected_df['cost'].sum()
    final_labor = selected_df['labor_hours'].sum()
    final_space = selected_df['space_units'].sum()
    final_risk_sum = selected_df['risk_score'].sum()
    final_groups = set(selected_df['group'].tolist())
    final_count = len(selected_df)
    final_value = selected_df['expected_value'].sum()
    
    if final_count > 0:
        final_avg_risk = final_risk_sum / final_count
    else:
        final_avg_risk = 0.0

    # Check constraints
    valid = True
    errors = []
    if final_cost > budget:
        valid = False
        errors.append(f"Budget exceeded: {final_cost} > {budget}")
    if final_labor > labor_limit:
        valid = False
        errors.append(f"Labor exceeded: {final_labor} > {labor_limit}")
    if final_space > space_limit:
        valid = False
        errors.append(f"Space exceeded: {final_space} > {space_limit}")
    if final_avg_risk > max_avg_risk:
        valid = False
        errors.append(f"Avg Risk exceeded: {final_avg_risk:.2f} > {max_avg_risk}")
    if len(final_groups) < min_groups_covered:
        valid = False
        errors.append(f"Groups covered too few: {len(final_groups)} < {min_groups_covered}")
    if final_count > max_items_selected:
        valid = False
        errors.append(f"Items selected too many: {final_count} > {max_items_selected}")

    # If invalid, try to fix by removing items one by one until valid
    if not valid:
        # Sort items by expected_value descending to keep high value items
        selected_df = selected_df.sort_values(by='expected_value', ascending=False)
        temp_df = selected_df.copy()
        while not valid and len(temp_df) > 0:
            # Remove the item with lowest expected_value
            drop_idx = temp_df[temp_df['expected_value'].idxmin()]
            temp_df = temp_df.drop(drop_idx.index)
            
            # Recalculate
            final_cost = temp_df['cost'].sum()
            final_labor = temp_df['labor_hours'].sum()
            final_space = temp_df['space_units'].sum()
            final_risk_sum = temp_df['risk_score'].sum()
            final_groups = set(temp_df['group'].tolist())
            final_count = len(temp_df)
            final_value = temp_df['expected_value'].sum()
            
            if final_count > 0:
                final_avg_risk = final_risk_sum / final_count
            else:
                final_avg_risk = 0.0
            
            valid = True
            if final_cost > budget:
                valid = False
            if final_labor > labor_limit:
                valid = False
            if final_space > space_limit:
                valid = False
            if final_avg_risk > max_avg_risk:
                valid = False
            if len(final_groups) < min_groups_covered:
                valid = False
            if final_count > max_items_selected:
                valid = False
            
            if len(temp_df) == 0:
                break

    # 7. Generate Output Files
    os.makedirs('submission', exist_ok=True)
    
    # selection.csv
    output_df = selected_df[['item_id', 'selected']].copy()
    output_df['selected'] = output_df['selected'].astype(int)
    output_df.to_csv('submission/selection.csv', index=False)
    
    # report.md
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write("## Solution Report\n\n")
        f.write(f"**Total Expected Value:** {final_value}\n")
        f.write(f"**Items Selected:** {final_count}\n")
        f.write(f"**Groups Covered:** {len(final_groups)}\n")
        f.write(f"**Budget Used:** {final_cost} / {budget}\n")
        f.write(f"**Labor Used:** {final_labor} / {labor_limit}\n")
        f.write(f"**Space Used:** {final_space} / {space_limit}\n")
        f.write(f"**Avg Risk:** {final_avg_risk:.2f} / {max_avg_risk}\n")
        
        if valid:
            f.write("\n**Status:** All constraints satisfied.\n")
        else:
            f.write(f"\n**Status:** Constraints violated. Errors: {', '.join(errors)}\n")
            f.write("Attempting to fix by removing lowest value items...\n")
            # If still invalid after removal, report final state
            if not valid:
                f.write(f"Final State (after removal): Value={final_value}, Groups={len(final_groups)}\n")

if __name__ == "__main__":
    solve_lao_030()
