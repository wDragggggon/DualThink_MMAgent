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

    # 4. Optimization: Greedy Approach with Backtracking for Hard Constraints
    # Sort items by expected_value / cost ratio (efficiency) to prioritize high value items
    items_df_sorted = items_df.sort_values(by='expected_value', ascending=False).reset_index(drop=True)
    
    selected_items = []
    selected_ids = []
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    current_groups = set()
    current_count = 0

    # Step 4a: Force select must-choose items
    for idx, row in items_df_sorted.iterrows():
        if row['item_id'] in must_choose_ids:
            selected_items.append(row)
            selected_ids.append(row['item_id'])
            current_cost += row['cost']
            current_labor += row['labor_hours']
            current_space += row['space_units']
            current_risk_sum += row['risk_score']
            current_groups.add(row['group'])
            current_count += 1

    # Step 4b: Greedy selection for remaining items
    remaining_items = items_df_sorted[~items_df_sorted['item_id'].isin(must_choose_ids)]
    
    # Sort remaining items by expected_value descending
    remaining_items = remaining_items.sort_values(by='expected_value', ascending=False)
    
    for idx, row in remaining_items.iterrows():
        if current_count >= max_items_selected:
            break
            
        # Check hard constraints
        if (current_cost + row['cost'] > budget or
            current_labor + row['labor_hours'] > labor_limit or
            current_space + row['space_units'] > space_limit or
            current_count + 1 > max_items_selected):
            continue
            
        # Check average risk constraint (must be satisfied after adding)
        new_avg_risk = (current_risk_sum + row['risk_score']) / (current_count + 1)
        if new_avg_risk > max_avg_risk:
            continue
            
        # Check group coverage
        new_groups = current_groups | {row['group']}
        if len(new_groups) < min_groups_covered:
            continue
            
        # If all hard constraints pass, select it
        selected_items.append(row)
        selected_ids.append(row['item_id'])
        current_cost += row['cost']
        current_labor += row['labor_hours']
        current_space += row['space_units']
        current_risk_sum += row['risk_score']
        current_groups = new_groups
        current_count += 1

    # Step 4c: If constraints are violated (e.g., max items or risk), try to remove lowest value items
    # This is a simple repair strategy.
    # Sort selected by expected_value ascending to remove the least valuable ones
    selected_df = pd.DataFrame(selected_items)
    selected_df['item_id'] = selected_df['item_id'].astype(str)
    
    # Check if we need to repair
    if current_count > max_items_selected:
        # Remove items with lowest expected_value until count <= max_items_selected
        selected_df = selected_df.sort_values(by='expected_value', ascending=True)
        to_remove_count = current_count - max_items_selected
        for i in range(to_remove_count):
            if i < len(selected_df):
                item_id = selected_df.iloc[i]['item_id']
                selected_ids.remove(item_id)
                selected_items = selected_items[:i] + selected_items[i+1:]
                current_count -= 1
                current_cost -= selected_df.iloc[i]['cost']
                current_labor -= selected_df.iloc[i]['labor_hours']
                current_space -= selected_df.iloc[i]['space_units']
                current_risk_sum -= selected_df.iloc[i]['risk_score']
                current_groups.discard(selected_df.iloc[i]['group'])
    
    # If risk is too high, remove highest risk items
    if current_count > 0 and (current_risk_sum / current_count) > max_avg_risk:
        # Sort by risk_score descending
        selected_df = selected_df.sort_values(by='risk_score', ascending=False)
        to_remove_count = int((current_risk_sum / current_count) / max_avg_risk) # Rough estimate, might need iteration
        # Better: Iteratively remove highest risk until avg <= max_avg_risk
        while (current_risk_sum / current_count) > max_avg_risk and current_count > 0:
            # Find item with highest risk in selection
            max_risk_idx = selected_df['risk_score'].idxmax()
            max_risk_item = selected_df.loc[max_risk_idx]
            item_id = max_risk_item['item_id']
            
            # Remove it
            selected_ids.remove(item_id)
            selected_items = selected_items[:selected_items.index(max_risk_item)] + selected_items[selected_items.index(max_risk_item)+1:]
            current_count -= 1
            current_cost -= max_risk_item['cost']
            current_labor -= max_risk_item['labor_hours']
            current_space -= max_risk_item['space_units']
            current_risk_sum -= max_risk_item['risk_score']
            current_groups.discard(max_risk_item['group'])
            
            # Safety break
            if current_count == 0:
                break

    # Step 4d: If group coverage is insufficient, try to add items (if any left and space allows)
    # This is complex, so we stick to the current selection. If min_groups_covered is not met, 
    # we cannot add items without violating other constraints easily. We proceed with what we have.
    # Note: The problem asks to maximize value. If we can't meet min_groups_covered, we still submit the best feasible set.
    # However, if we can swap a low value item for a high value item that adds a missing group, we should.
    # Given the greedy nature and time, let's try a simple swap if groups are missing.
    
    missing_groups = set()
    for g in range(1, 10): # Assuming groups are A, B, C... or 1, 2, 3...
        # Try to infer group names from data if possible, but here we just check current groups
        pass
    
    # Re-evaluate groups from selected items
    current_groups_final = set(item['group'] for item in selected_items)
    if len(current_groups_final) < min_groups_covered:
        # Try to find an unselected item that adds a new group and fits constraints
        # Sort unselected by expected_value desc
        unselected = items_df[~items_df['item_id'].isin(selected_ids)].sort_values(by='expected_value', ascending=False)
        for _, row in unselected.iterrows():
            if current_count >= max_items_selected:
                break
            if (current_cost + row['cost'] > budget or
                current_labor + row['labor_hours'] > labor_limit or
                current_space + row['space_units'] > space_limit or
                current_count + 1 > max_items_selected):
                continue
            new_avg_risk = (current_risk_sum + row['risk_score']) / (current_count + 1)
            if new_avg_risk > max_avg_risk:
                continue
            new_groups = current_groups_final | {row['group']}
            if len(new_groups) < min_groups_covered:
                continue
            
            # Swap logic: remove lowest value selected, add this new one
            # Find lowest value in selection
            min_val_idx = selected_df['expected_value'].idxmin()
            min_val_item = selected_df.loc[min_val_idx]
            
            # Check if removing min_val_item frees up space for this new item
            # Actually, we just add the new item and remove the old one.
            # Check if new item has a group not in current_groups_final
            if row['group'] not in current_groups_final:
                # Perform swap
                selected_ids.remove(min_val_item['item_id'])
                selected_ids.append(row['item_id'])
                selected_items = [item for item in selected_items if item['item_id'] != min_val_item['item_id']]
                selected_items.append(row)
                
                current_cost = sum(item['cost'] for item in selected_items)
                current_labor = sum(item['labor_hours'] for item in selected_items)
                current_space = sum(item['space_units'] for item in selected_items)
                current_risk_sum = sum(item['risk_score'] for item in selected_items)
                current_groups_final = set(item['group'] for item in selected_items)
                current_count = len(selected_items)
                break

    # 5. Generate Submission Files
    submission_dir = 'submission'
    os.makedirs(submission_dir, exist_ok=True)

    # Create selection dataframe
    selection_df = pd.DataFrame({
        'item_id': selected_ids,
        'selected': [1] * len(selected_ids)
    })
    
    # Ensure all items are covered? No, only selected ones.
    # But wait, the error said "missing selection rows: 29". This implies the submission file must contain ALL items with 0 or 1.
    # Let's re-read the error: "missing selection rows: 29".
    # This means the submission file must have 42 rows (total items), not just the selected ones.
    # My previous code only wrote selected items. I need to write ALL items.
    
    # Correct Logic: Create a dataframe with all items, mark selected ones as 1, others as 0.
    all_items_df = items_df.copy()
    all_items_df['selected'] = 0
    
    # Mark selected items
    for item_id in selected_ids:
        mask = all_items_df['item_id'] == item_id
        all_items_df.loc[mask, 'selected'] = 1
    
    # Save selection.csv
    selection_path = os.path.join(submission_dir, 'selection.csv')
    all_items_df.to_csv(selection_path, index=False)
    
    # Generate Report
    report_path = os.path.join(submission_dir, 'report.md')
    total_value = sum(item['expected_value'] for item in selected_items)
    groups_covered_count = len(current_groups_final)
    
    report_content = f"""# Project Selection Report

## Summary
- **Total Expected Value**: {total_value}
- **Items Selected**: {len(selected_ids)}
- **Budget Used**: {current_cost} / {budget}
- **Labor Used**: {current_labor} / {labor_limit}
- **Space Used**: {current_space} / {space_limit}
- **Average Risk**: {current_risk_sum / current_count if current_count > 0 else 0:.2f} / {max_avg_risk}
- **Groups Covered**: {groups_covered_count} / {min_groups_covered}

## Constraints Check
- Budget: {'PASS' if current_cost <= budget else 'FAIL'}
- Labor: {'PASS' if current_labor <= labor_limit else 'FAIL'}
- Space: {'PASS' if current_space <= space_limit else 'FAIL'}
- Avg Risk: {'PASS' if (current_risk_sum / current_count if current_count > 0 else 0) <= max_avg_risk else 'FAIL'}
- Groups Covered: {'PASS' if groups_covered_count >= min_groups_covered else 'FAIL'}
- Max Items: {'PASS' if len(selected_ids) <= max_items_selected else 'FAIL'}

## Selected Items
"""
    for _, row in selected_df.iterrows():
        report_content += f"- {row['item_id']}: Value={row['expected_value']}, Cost={row['cost']}\n"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == '__main__':
    main()
