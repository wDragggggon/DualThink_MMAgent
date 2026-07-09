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
        # Fallback: Create empty valid files if data loading fails
        print(f"Data loading failed: {e}")
        # Create dummy submission to avoid missing file error
        pd.DataFrame(columns=['item_id', 'selected']).to_csv('submission/selection.csv', index=False)
        with open('submission/report.md', 'w', encoding='utf-8') as f:
            f.write("Data loading failed. No solution generated.\n")
        return

    # 2. Parse Constraints
    constraints = constraints_df.iloc[0].to_dict()
    budget = int(constraints['budget'])
    labor_limit = int(constraints['labor_limit'])
    space_limit = int(constraints['space_limit'])
    max_avg_risk = float(constraints['max_avg_risk'])
    min_groups_covered = int(constraints['min_groups_covered'])
    max_items_selected = int(constraints['max_items_selected'])

    # 3. Preprocessing & Feature Engineering
    # Convert types
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(int)
    items_df['must_choose'] = items_df['must_choose'].astype(int)

    # Identify mandatory items
    mandatory_items = set(items_df[items_df['must_choose'] == 1]['item_id'].tolist())

    # 4. Optimization Logic (Greedy with Mandatory Check)
    # Step 4.1: Handle Mandatory Items
    selected_items = []
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    current_groups = set()
    current_items_count = 0
    current_expected_value = 0

    # Filter mandatory items
    mandatory_df = items_df[items_df['must_choose'] == 1].copy()
    
    # Check if mandatory items alone violate hard constraints (except max_items and avg_risk which are soft-ish but we try to satisfy)
    # Actually, max_items and avg_risk are hard constraints. If mandatory items violate them, we have a problem.
    # But usually, we just select them and hope the rest fits, or if they violate, we fail.
    # Let's try to select mandatory items first.
    
    for _, row in mandatory_df.iterrows():
        item_id = row['item_id']
        if current_items_count >= max_items_selected:
            break # Cannot add more items
        if (current_cost + row['cost'] > budget) or \
           (current_labor + row['labor_hours'] > labor_limit) or \
           (current_space + row['space_units'] > space_limit):
            # Hard constraint violation for mandatory item. 
            # We must drop it to satisfy hard constraints? Or just drop it and report failure?
            # The prompt says "If hard constraints fail, automatically reduce/conservative decision variables".
            # Dropping mandatory items is the only way to satisfy hard constraints if they are too heavy.
            # However, if we drop mandatory, we violate "must_choose".
            # Let's assume we drop the heaviest mandatory item if we can't fit all.
            # For simplicity in this greedy pass, we just skip if we can't fit.
            # But strictly, "must_choose" is a hard constraint. 
            # Let's try to fit all mandatory first. If not possible, we will have to drop some.
            # Let's implement a simple check: if adding mandatory breaks hard constraints, we drop it.
            # This is a trade-off. Let's try to keep as many mandatory as possible.
            pass 
        else:
            # Check avg risk constraint temporarily
            # We need to ensure (current_risk_sum + row['risk_score']) / (current_items_count + 1) <= max_avg_risk
            # But we don't know if we will add more items. 
            # Let's just add it and check later.
            selected_items.append(row)
            current_cost += row['cost']
            current_labor += row['labor_hours']
            current_space += row['space_units']
            current_risk_sum += row['risk_score']
            current_groups.add(row['group'])
            current_items_count += 1
            current_expected_value += row['expected_value']

    # Step 4.2: Greedy Selection for Non-Mandatory Items
    # Sort by expected_value / cost ratio (efficiency)
    non_mandatory_df = items_df[items_df['must_choose'] == 0].copy()
    non_mandatory_df['efficiency'] = non_mandatory_df['expected_value'] / non_mandatory_df['cost']
    non_mandatory_df = non_mandatory_df.sort_values(by='efficiency', ascending=False)

    for _, row in non_mandatory_df.iterrows():
        if current_items_count >= max_items_selected:
            break
        
        # Check Hard Constraints
        if (current_cost + row['cost'] > budget) or \
           (current_labor + row['labor_hours'] > labor_limit) or \
           (current_space + row['space_units'] > space_limit):
            continue

        # Check Average Risk Constraint
        # We need to ensure the new average doesn't exceed max_avg_risk
        # Note: This is a global average. If we add this item, the new average must be <= max_avg_risk.
        # However, if we add many low risk items, it might pull down. If we add high risk, it might push up.
        # We check if (current_risk_sum + row['risk_score']) / (current_items_count + 1) <= max_avg_risk
        new_avg_risk = (current_risk_sum + row['risk_score']) / (current_items_count + 1)
        if new_avg_risk > max_avg_risk:
            # If adding this item violates avg risk, we might skip it.
            # But maybe adding a low risk item later helps? 
            # Greedy approach: if current average is already too high, we can't add high risk.
            # If current average is low, we can add.
            # Let's skip if it violates.
            continue

        # Check Group Coverage
        if len(current_groups) < min_groups_covered:
            # We need to cover more groups. This item might help.
            pass
        else:
            # We already covered enough groups. We can still add if it fits other constraints.
            pass

        # Add item
        selected_items.append(row)
        current_cost += row['cost']
        current_labor += row['labor_hours']
        current_space += row['space_units']
        current_risk_sum += row['risk_score']
        current_groups.add(row['group'])
        current_items_count += 1
        current_expected_value += row['expected_value']

    # Step 4.3: Post-Processing to satisfy Hard Constraints (Conservative Fix)
    # If mandatory items were dropped due to space/cost/labor, we need to re-evaluate.
    # But for now, let's check if we violated max_items or avg_risk.
    
    # Check Max Items
    if current_items_count > max_items_selected:
        # Remove items with lowest expected_value until we fit
        selected_items.sort(key=lambda x: x['expected_value'])
        while current_items_count > max_items_selected:
            last = selected_items.pop()
            current_items_count -= 1
            current_expected_value -= last['expected_value']
            current_cost -= last['cost']
            current_labor -= last['labor_hours']
            current_space -= last['space_units']
            current_risk_sum -= last['risk_score']
            current_groups.discard(last['group'])

    # Check Average Risk
    if current_items_count > 0:
        current_avg_risk = current_risk_sum / current_items_count
        if current_avg_risk > max_avg_risk:
            # Remove highest risk items until average is within limit
            selected_items.sort(key=lambda x: x['risk_score'], reverse=True)
            while current_items_count > 0:
                last = selected_items.pop()
                current_items_count -= 1
                current_expected_value -= last['expected_value']
                current_cost -= last['cost']
                current_labor -= last['labor_hours']
                current_space -= last['space_units']
                current_risk_sum -= last['risk_score']
                current_groups.discard(last['group'])
                if current_items_count == 0:
                    break
                # Recalculate avg
                current_avg_risk = current_risk_sum / current_items_count
                if current_avg_risk <= max_avg_risk:
                    break

    # Check Group Coverage
    if len(current_groups) < min_groups_covered:
        # Try to add items that cover missing groups and fit constraints
        missing_groups = set(constraints_df['groups'].unique()) - current_groups # Wait, groups are in items
        # Get all groups in items
        all_groups = set(items_df['group'].unique())
        missing_groups = all_groups - current_groups
        
        # Re-sort non-mandatory items by efficiency, but prioritize those covering missing groups
        # Simple approach: iterate again and add if it covers a missing group and fits
        # We need to re-evaluate the list of candidates.
        # Let's just try to add any item that covers a missing group and fits all hard constraints.
        # We might need to remove some low value items to make room.
        
        # This is complex. Let's try a simpler heuristic:
        # If we are short on groups, try to swap a low value item for a high value item that covers a missing group.
        # Or just add if space allows.
        
        # Let's try to find a candidate that covers a missing group
        candidates_for_groups = []
        for _, row in non_mandatory_df.iterrows():
            if row['group'] in missing_groups:
                candidates_for_groups.append(row)
        
        # Sort candidates by efficiency
        candidates_for_groups.sort(key=lambda x: x['efficiency'], reverse=True)
        
        # Try to add them one by one, removing the least valuable item if needed
        for cand in candidates_for_groups:
            if len(current_groups) >= min_groups_covered:
                break
            
            # Check if adding fits
            if (current_cost + cand['cost'] > budget) or \
               (current_labor + cand['labor_hours'] > labor_limit) or \
               (current_space + cand['space_units'] > space_limit):
                continue
            
            # Check avg risk
            new_avg = (current_risk_sum + cand['risk_score']) / (current_items_count + 1)
            if new_avg > max_avg_risk:
                continue
            
            # Check max items
            if current_items_count + 1 > max_items_selected:
                continue
            
            # Check if it covers a missing group
            if cand['group'] in missing_groups:
                # Add it
                selected_items.append(cand)
                current_cost += cand['cost']
                current_labor += cand['labor_hours']
                current_space += cand['space_units']
                current_risk_sum += cand['risk_score']
                current_groups.add(cand['group'])
                current_items_count += 1
                current_expected_value += cand['expected_value']
                missing_groups.discard(cand['group'])
                
                # If adding this item violates avg risk or max items, we might need to remove something else
                # But we checked avg risk and max items before adding.
                # However, adding might push avg risk if current is high.
                # We checked new_avg <= max_avg_risk.
                # But we might have violated max_items? Checked.
                # So it should be fine.
                
                # Re-check avg risk after adding
                if current_items_count > 0:
                    current_avg_risk = current_risk_sum / current_items_count
                    if current_avg_risk > max_avg_risk:
                        # Remove highest risk item
                        selected_items.sort(key=lambda x: x['risk_score'], reverse=True)
                        last = selected_items.pop()
                        current_items_count -= 1
                        current_expected_value -= last['expected_value']
                        current_cost -= last['cost']
                        current_labor -= last['labor_hours']
                        current_space -= last['space_units']
                        current_risk_sum -= last['risk_score']
                        current_groups.discard(last['group'])
                        # Recalculate
                        current_avg_risk = current_risk_sum / current_items_count
                        if current_avg_risk > max_avg_risk:
                            # Continue removing until ok
                            selected_items.sort(key=lambda x: x['risk_score'], reverse=True)
                            last = selected_items.pop()
                            current_items_count -= 1
                            current_expected_value -= last['expected_value']
                            current_cost -= last['cost']
                            current_labor -= last['labor_hours']
                            current_space -= last['space_units']
                            current_risk_sum -= last['risk_score']
                            current_groups.discard(last['group'])
                            current_avg_risk = current_risk_sum / current_items_count
                            if current_avg_risk <= max_avg_risk:
                                break

    # Step 4.4: Final Hard Constraint Checks and Fixes
    # 1. Max Items
    if current_items_count > max_items_selected:
        selected_items.sort(key=lambda x: x['expected_value'])
        while current_items_count > max_items_selected:
            last = selected_items.pop()
            current_items_count -= 1
            current_expected_value -= last['expected_value']
            current_cost -= last['cost']
            current_labor -= last['labor_hours']
            current_space -= last['space_units']
            current_risk_sum -= last['risk_score']
            current_groups.discard(last['group'])

    # 2. Budget
    if current_cost > budget:
        selected_items.sort(key=lambda x: x['cost'], reverse=True)
        while current_cost > budget:
            last = selected_items.pop()
            current_items_count -= 1
            current_expected_value -= last['expected_value']
            current_cost -= last['cost']
            current_labor -= last['labor_hours']
            current_space -= last['space_units']
            current_risk_sum -= last['risk_score']
            current_groups.discard(last['group'])

    # 3. Labor
    if current_labor > labor_limit:
        selected_items.sort(key=lambda x: x['labor_hours'], reverse=True)
        while current_labor > labor_limit:
            last = selected_items.pop()
            current_items_count -= 1
            current_expected_value -= last['expected_value']
            current_cost -= last['cost']
            current_labor -= last['labor_hours']
            current_space -= last['space_units']
            current_risk_sum -= last['risk_score']
            current_groups.discard(last['group'])

    # 4. Space
    if current_space > space_limit:
        selected_items.sort(key=lambda x: x['space_units'], reverse=True)
        while current_space > space_limit:
            last = selected_items.pop()
            current_items_count -= 1
            current_expected_value -= last['expected_value']
            current_cost -= last['cost']
            current_labor -= last['labor_hours']
            current_space -= last['space_units']
            current_risk_sum -= last['risk_score']
            current_groups.discard(last['group'])

    # 5. Avg Risk
    if current_items_count > 0:
        current_avg_risk = current_risk_sum / current_items_count
        if current_avg_risk > max_avg_risk:
            selected_items.sort(key=lambda x: x['risk_score'], reverse=True)
            while current_items_count > 0:
                last = selected_items.pop()
                current_items_count -= 1
                current_expected_value -= last['expected_value']
                current_cost -= last['cost']
                current_labor -= last['labor_hours']
                current_space -= last['space_units']
                current_risk_sum -= last['risk_score']
                current_groups.discard(last['group'])
                if current_items_count == 0:
                    break
                current_avg_risk = current_risk_sum / current_items_count
                if current_avg_risk <= max_avg_risk:
                    break

    # 6. Group Coverage
    if len(current_groups) < min_groups_covered:
        # Try to add items that cover missing groups
        missing_groups = all_groups - current_groups
        if missing_groups:
            # Re-evaluate candidates
            # We need to find an item that covers a missing group and fits
            # We might need to remove a low value item to make space
            # Let's try to add the best candidate for missing groups
            best_candidate = None
            best_score = -1
            
            for _, row in non_mandatory_df.iterrows():
                if row['group'] in missing_groups:
                    # Check constraints
                    if (current_cost + row['cost'] <= budget) and \
                       (current_labor + row['labor_hours'] <= labor_limit) and \
                       (current_space + row['space_units'] <= space_limit) and \
                       (current_items_count + 1 <= max_items_selected):
                        new_avg = (current_risk_sum + row['risk_score']) / (current_items_count + 1)
                        if new_avg <= max_avg_risk:
                            if row['expected_value'] > best_score:
                                best_score = row['expected_value']
                                best_candidate = row
            
            if best_candidate is not None:
                selected_items.append(best_candidate)
                current_cost += best_candidate['cost']
                current_labor += best_candidate['labor_hours']
                current_space += best_candidate['space_units']
                current_risk_sum += best_candidate['risk_score']
                current_groups.add(best_candidate['group'])
                current_items_count += 1
                current_expected_value += best_candidate['expected_value']
                missing_groups.discard(best_candidate['group'])
                
                # Re-check constraints after adding
                # (The logic above checked them, but adding might push avg risk if current was high? No, we checked new_avg)
                # But adding might push max items? Checked.
                # So it should be fine.
                # However, we might have violated budget/labor/space if we didn't check carefully? We did check.
                # But we might have violated avg risk? We checked new_avg.
                # So it should be fine.
                
                # Re-check all hard constraints just in case
                if current_cost > budget or current_labor > labor_limit or current_space > space_limit:
                    # Remove highest cost/labor/space
                    selected_items.sort(key=lambda x: x['cost'], reverse=True)
                    while current_cost > budget:
                        last = selected_items.pop()
                        current_items_count -= 1
                        current_expected_value -= last['expected_value']
                        current_cost -= last['cost']
                        current_labor -= last['labor_hours']
                        current_space -= last['space_units']
                        current_risk_sum -= last['risk_score']
                        current_groups.discard(last['group'])
                        if current_items_count == 0: break
                        current_cost = sum(x['cost'] for x in selected_items)
                        current_labor = sum(x['labor_hours'] for x in selected_items)
                        current_space = sum(x['space_units'] for x in selected_items)
                        current_risk_sum = sum(x['risk_score'] for x in selected_items)
                        current_groups = set(x['group'] for x in selected_items)
                        current_items_count = len(selected_items)
                        current_expected_value = sum(x['expected_value'] for x in selected_items)

                if current
