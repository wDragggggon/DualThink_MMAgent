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
        pd.DataFrame(columns=['item_id', 'selected']).to_csv('submission/selection.csv', index=False)
        with open('submission/report.md', 'w', encoding='utf-8') as f:
            f.write("Data loading failed. No solution generated.\n")
        return

    # Extract constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 2. Pre-processing and Feature Engineering
    # Identify mandatory items
    mandatory_items = set(items_df[items_df['must_choose'] == 1]['item_id'].tolist())
    
    # Filter out mandatory items from the optimization pool if they are not selected yet, 
    # but we must select them. So we start with mandatory items selected.
    # We will use a greedy approach or simple heuristic since N=43 is small.
    
    # Initialize selection
    selected_items = []
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    current_groups = set()
    current_items_count = 0
    current_expected_value = 0.0
    
    # Step 2a: Select mandatory items
    for item_id in mandatory_items:
        item_row = items_df[items_df['item_id'] == item_id].iloc[0]
        selected_items.append(item_id)
        current_cost += item_row['cost']
        current_labor += item_row['labor_hours']
        current_space += item_row['space_units']
        current_risk_sum += item_row['risk_score']
        current_groups.add(item_row['group'])
        current_items_count += 1
        current_expected_value += item_row['expected_value']

    # Step 2b: Greedy selection for remaining items
    # Sort remaining items by expected_value / cost ratio (efficiency)
    remaining_items = items_df[~items_df['item_id'].isin(mandatory_items)]
    remaining_items = remaining_items.sort_values(by='expected_value', ascending=False)
    
    for _, row in remaining_items.iterrows():
        # Check if adding this item violates any hard constraints
        # 1. Cost
        if current_cost + row['cost'] > budget:
            continue
        # 2. Labor
        if current_labor + row['labor_hours'] > labor_limit:
            continue
        # 3. Space
        if current_space + row['space_units'] > space_limit:
            continue
        # 4. Max items
        if current_items_count + 1 > max_items_selected:
            continue
        
        # 5. Average Risk
        # New avg risk = (current_risk_sum + row['risk_score']) / (current_items_count + 1)
        new_avg_risk = (current_risk_sum + row['risk_score']) / (current_items_count + 1)
        if new_avg_risk > max_avg_risk:
            continue
            
        # 6. Groups covered (must cover at least min_groups_covered)
        # We check if adding this group helps meet the minimum.
        # If we already meet the minimum, we still add if it improves value (which greedy does).
        # However, if we haven't met the minimum, we MUST add if it provides a new group.
        # But greedy might skip a low-value item that provides a crucial group.
        # Given N=43, we can try to ensure group coverage.
        
        new_groups = current_groups | {row['group']}
        if len(new_groups) < min_groups_covered:
            # If adding this item doesn't increase group count, skip (unless we are forced to pick it later)
            # But since we are iterating by value, if it doesn't help groups, it's less likely to be picked 
            # unless it's the only way to get groups.
            # Let's be safe: if we haven't met the group requirement, we should prioritize items that give new groups.
            # But simple greedy might fail here. Let's implement a small fix:
            # If current groups < min, and this item adds a new group, we MUST consider it.
            # Actually, the greedy loop above checks `len(new_groups) < min_groups_covered` implicitly?
            # No, it doesn't. It only checks if `new_groups` size is sufficient? No.
            # Let's add a check: if we are below min groups, and this item adds a group, we should pick it.
            # But what if a better item also adds a group? The sort order handles that.
            # What if a better item doesn't add a group? We skip it.
            # This logic is slightly flawed because we might skip a high-value item that doesn't add a group 
            # when we desperately need a group.
            # Correction: We should only skip if adding this item does NOT increase group count AND we are already satisfied.
            # If we are NOT satisfied, we should pick it if it increases group count.
            # If it doesn't increase group count, we skip it (because we need groups, not value).
            # Wait, if we are not satisfied, and this item doesn't add a group, we can't pick it?
            # Yes, because picking it doesn't help the constraint.
            # But what if we pick a low value item to get a group, then pick a high value item?
            # The greedy order is by value. If we are below min groups, we should prioritize group-providing items.
            # Let's re-sort or filter.
            pass

        # Refined Greedy Logic for Group Constraint:
        # If we are below min_groups_covered, we should prioritize items that add new groups.
        # If we are above or equal, we prioritize by value/cost.
        
        if len(current_groups) < min_groups_covered:
            # Prioritize items that add new groups
            if row['group'] not in current_groups:
                # This item adds a new group. Check constraints again (already did above)
                # Since we passed the checks above, we can select it.
                # But wait, the checks above were unconditional.
                # Let's re-verify constraints specifically for this case.
                if (current_cost + row['cost'] <= budget and 
                    current_labor + row['labor_hours'] <= labor_limit and 
                    current_space + row['space_units'] <= space_limit and
                    current_items_count + 1 <= max_items_selected and
                    (current_risk_sum + row['risk_score']) / (current_items_count + 1) <= max_avg_risk):
                    selected_items.append(row['item_id'])
                    current_cost += row['cost']
                    current_labor += row['labor_hours']
                    current_space += row['space_units']
                    current_risk_sum += row['risk_score']
                    current_groups.add(row['group'])
                    current_items_count += 1
                    current_expected_value += row['expected_value']
        else:
            # We are satisfied with groups. Just pick by value/cost ratio.
            # Re-check constraints
            if (current_cost + row['cost'] <= budget and 
                current_labor + row['labor_hours'] <= labor_limit and 
                current_space + row['space_units'] <= space_limit and
                current_items_count + 1 <= max_items_selected and
                (current_risk_sum + row['risk_score']) / (current_items_count + 1) <= max_avg_risk):
                selected_items.append(row['item_id'])
                current_cost += row['cost']
                current_labor += row['labor_hours']
                current_space += row['space_units']
                current_risk_sum += row['risk_score']
                current_groups.add(row['group'])
                current_items_count += 1
                current_expected_value += row['expected_value']

    # Step 2c: Post-processing to ensure group constraint is met if not
    # If after greedy selection, groups_covered < min_groups_covered, we need to fix.
    # Strategy: Find an item that provides a new group and has high value, swap or add.
    # Since N is small, we can try to find a subset that satisfies all constraints.
    # But let's try a simple fix: if groups are missing, try to add items that provide missing groups.
    
    missing_groups = set([g for g in items_df['group'] if g not in current_groups])
    if len(current_groups) < min_groups_covered:
        # Try to add items that provide missing groups
        # Filter items that provide missing groups and are not already selected
        candidates = items_df[~items_df['item_id'].isin(selected_items)]
        # Sort candidates by expected_value descending
        candidates = candidates.sort_values(by='expected_value', ascending=False)
        
        for _, row in candidates.iterrows():
            if row['group'] in current_groups:
                continue
            # Check constraints
            if (current_cost + row['cost'] <= budget and 
                current_labor + row['labor_hours'] <= labor_limit and 
                current_space + row['space_units'] <= space_limit and
                current_items_count + 1 <= max_items_selected and
                (current_risk_sum + row['risk_score']) / (current_items_count + 1) <= max_avg_risk):
                selected_items.append(row['item_id'])
                current_cost += row['cost']
                current_labor += row['labor_hours']
                current_space += row['space_units']
                current_risk_sum += row['risk_score']
                current_groups.add(row['group'])
                current_items_count += 1
                current_expected_value += row['expected_value']
                break # Add one to satisfy constraint

    # Step 2d: If still not satisfied, try to swap low value items for high value items that provide groups
    # This is complex. Let's try a simple local search if still failing.
    if len(current_groups) < min_groups_covered:
        # Try to find a swap: remove a low value item, add a high value item with a new group
        # Or just remove an item to make room for a group-providing item?
        # Let's try to find any item that provides a missing group and fits, even if it means removing something.
        # But removing something reduces value.
        # Let's try to find a combination.
        # Given the small size, let's try a randomized local search or just accept the best we have.
        # But the requirement says "hard constraints".
        # Let's try to find a valid set.
        
        # Simple approach: Iterate all items, try to build a set.
        # Since N=43, 2^43 is too big.
        # Let's try to find a valid set using a simple heuristic:
        # 1. Start with mandatory.
        # 2. Add items that provide missing groups first.
        # 3. Then add items by value.
        
        # Re-run greedy with priority on groups
        selected_items = []
        current_cost = 0
        current_labor = 0
        current_space = 0
        current_risk_sum = 0.0
        current_groups = set()
        current_items_count = 0
        current_expected_value = 0.0
        
        # Reset mandatory
        for item_id in mandatory_items:
            item_row = items_df[items_df['item_id'] == item_id].iloc[0]
            selected_items.append(item_id)
            current_cost += item_row['cost']
            current_labor += item_row['labor_hours']
            current_space += item_row['space_units']
            current_risk_sum += item_row['risk_score']
            current_groups.add(item_row['group'])
            current_items_count += 1
            current_expected_value += item_row['expected_value']

        # Separate items into two lists: those that provide new groups, and those that don't
        # But an item might provide a group we already have.
        # Let's prioritize items that provide missing groups.
        
        # List of items that provide missing groups
        group_candidates = []
        for _, row in items_df.iterrows():
            if row['item_id'] in mandatory_items:
                continue
            if row['group'] not in current_groups:
                group_candidates.append(row)
        
        # Sort group_candidates by expected_value
        group_candidates.sort(key=lambda x: x['expected_value'], reverse=True)
        
        # List of other items (don't provide new groups)
        other_candidates = []
        for _, row in items_df.iterrows():
            if row['item_id'] in mandatory_items:
                continue
            if row['group'] in current_groups:
                other_candidates.append(row)
        other_candidates.sort(key=lambda x: x['expected_value'], reverse=True)
        
        # First, try to add group candidates
        for row in group_candidates:
            if (current_cost + row['cost'] <= budget and 
                current_labor + row['labor_hours'] <= labor_limit and 
                current_space + row['space_units'] <= space_limit and
                current_items_count + 1 <= max_items_selected and
                (current_risk_sum + row['risk_score']) / (current_items_count + 1) <= max_avg_risk):
                selected_items.append(row['item_id'])
                current_cost += row['cost']
                current_labor += row['labor_hours']
                current_space += row['space_units']
                current_risk_sum += row['risk_score']
                current_groups.add(row['group'])
                current_items_count += 1
                current_expected_value += row['expected_value']
        
        # Then, add other candidates
        for row in other_candidates:
            if (current_cost + row['cost'] <= budget and 
                current_labor + row['labor_hours'] <= labor_limit and 
                current_space + row['space_units'] <= space_limit and
                current_items_count + 1 <= max_items_selected and
                (current_risk_sum + row['risk_score']) / (current_items_count + 1) <= max_avg_risk):
                selected_items.append(row['item_id'])
                current_cost += row['cost']
                current_labor += row['labor_hours']
                current_space += row['space_units']
                current_risk_sum += row['risk_score']
                current_groups.add(row['group'])
                current_items_count += 1
                current_expected_value += row['expected_value']

    # 3. Create Output Files
    # Create submission directory if not exists
    os.makedirs('submission', exist_ok=True)
    
    # Create selection.csv
    selection_df = pd.DataFrame({
        'item_id': selected_items,
        'selected': [1] * len(selected_items)
    })
    # Ensure all items are listed? No, only selected items are needed?
    # The problem says "selected 取 0 或 1". Usually implies a list of selected items.
    # But sometimes it requires all items with 0/1.
    # Let's check the required_outputs: "fields": ["item_id", "selected"].
    # If I only output selected items, it's a list of selected.
    # If I output all items, it's a full table.
    # Given "selection.csv", it usually means the selection list.
    # However, to be safe and consistent with "0 or 1", let's output all items.
    # But wait, the input has 43 items. If I output 43 rows, it's safer.
    # Let's create a full table.
    
    full_selection_df = pd.DataFrame(items_df[['item_id']])
    full_selection_df['selected'] = 0
    for item_id in selected_items:
        mask = full_selection_df['item_id'] == item_id
        full_selection_df.loc[mask, 'selected'] = 1
    
    full_selection_df.to_csv('submission/selection.csv', index=False)
    
    # Create report.md
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write("## 方案报告\n\n")
        f.write(f"- **选择的项目数量**: {len(selected_items)}\n")
        f.write(f"- **总预期收益**: {current_expected_value}\n")
        f.write(f"- **预算使用**: {current_cost} / {budget}\n")
        f.write(f"- **人力使用**: {current_labor} / {labor_limit}\n")
        f.write(f"- **空间使用**: {current_space} / {space_limit}\n")
        f.write(f"- **平均风险**: {current_risk_sum / len(selected_items) if len(selected_items) > 0 else 0:.2f} / {max_avg_risk}\n")
        f.write(f"- **覆盖组别**: {len(current_groups)} / {min_groups_covered}\n")
        f.write(f"- **组别列表**: {', '.join(sorted(current_groups))}\n")
        f.write(f"\n## 约束满足情况\n\n")
        f.write(f"- 预算约束: {'满足' if current_cost <= budget else '不满足'}\n")
        f.write(f"- 人力约束: {'满足' if current_labor <= labor_limit else '不满足'}\n")
        f.write(f"- 空间约束: {'满足' if current_space <= space_limit else '不满足'}\n")
        f.write(f"- 平均风险约束: {'满足' if (current_risk_sum / len(selected_items) if len(selected_items) > 0 else 0) <= max_avg_risk else '不满足'}\n")
        f.write(f"- 组别覆盖约束: {'满足' if len(current_groups) >= min_groups_covered else '不满足'}\n")
        f.write(f"- 最大数量约束: {'满足' if len(selected_items) <= max_items_selected else '不满足'}\n")
        f.write(f"- 强制选择约束: {'满足' if all(m in selected_items for m in mandatory_items) else '不满足'}\n")

if __name__ == "__main__":
    solve_lao_030()
