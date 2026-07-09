import pandas as pd
import numpy as np
import os
import json

def solve_ad_campaign():
    # 1. Load Data
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except Exception as e:
        # Fallback: Create empty dataframes if reading fails
        items_df = pd.DataFrame(columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose'])
        constraints_df = pd.DataFrame(columns=['budget', 'labor_limit', 'space_limit', 'max_avg_risk', 'min_groups_covered', 'max_items_selected'])
        print(f"Error loading data: {e}")

    # 2. Extract Constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 3. Preprocessing
    items_df['must_choose'] = items_df['must_choose'].astype(int)
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(int)

    # 4. Solve Optimization (Greedy with Mandatory Items First)
    # Step 4.1: Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()

    selected_items = mandatory_items[['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value']].copy()
    remaining_budget = budget
    remaining_labor = labor_limit
    remaining_space = space_limit
    current_avg_risk = 0.0
    current_groups = set()
    current_items_count = len(mandatory_items)
    current_total_value = mandatory_items['expected_value'].sum()

    # Check if mandatory items already violate constraints
    if len(mandatory_items) > max_items_selected:
        # Cannot satisfy max_items_selected constraint with mandatory items.
        # We must drop some mandatory items to satisfy the constraint.
        # Strategy: Drop the one with lowest expected_value.
        mandatory_items_sorted = mandatory_items.sort_values('expected_value', ascending=True)
        drop_count = len(mandatory_items_sorted) - max_items_selected
        if drop_count > 0:
            dropped_ids = mandatory_items_sorted.head(drop_count)['item_id'].tolist()
            # Remove dropped items from selection
            mask = ~items_df['item_id'].isin(dropped_ids)
            selected_items = selected_items[mask]
            remaining_budget = budget
            remaining_labor = labor_limit
            remaining_space = space_limit
            current_avg_risk = 0.0
            current_groups = set()
            current_items_count = len(selected_items)
            current_total_value = selected_items['expected_value'].sum()
            print(f"Warning: Dropped mandatory items to satisfy max_items_selected constraint. Dropped: {dropped_ids}")

    # Check mandatory constraints
    if selected_items['cost'].sum() > remaining_budget:
        print("Warning: Mandatory items exceed budget. Dropping lowest value mandatory items.")
        # Sort by value desc, keep top max_items_selected
        selected_items_sorted = selected_items.sort_values('expected_value', ascending=False)
        keep_count = min(len(selected_items_sorted), max_items_selected)
        selected_items = selected_items_sorted.head(keep_count)
        remaining_budget = budget
        remaining_labor = labor_limit
        remaining_space = space_limit
        current_avg_risk = 0.0
        current_groups = set()
        current_items_count = len(selected_items)
        current_total_value = selected_items['expected_value'].sum()

    if selected_items['labor_hours'].sum() > remaining_labor:
        print("Warning: Mandatory items exceed labor limit. Dropping lowest value mandatory items.")
        selected_items_sorted = selected_items.sort_values('expected_value', ascending=False)
        keep_count = min(len(selected_items_sorted), max_items_selected)
        selected_items = selected_items_sorted.head(keep_count)
        remaining_budget = budget
        remaining_labor = labor_limit
        remaining_space = space_limit
        current_avg_risk = 0.0
        current_groups = set()
        current_items_count = len(selected_items)
        current_total_value = selected_items['expected_value'].sum()

    if selected_items['space_units'].sum() > remaining_space:
        print("Warning: Mandatory items exceed space limit. Dropping lowest value mandatory items.")
        selected_items_sorted = selected_items.sort_values('expected_value', ascending=False)
        keep_count = min(len(selected_items_sorted), max_items_selected)
        selected_items = selected_items_sorted.head(keep_count)
        remaining_budget = budget
        remaining_labor = labor_limit
        remaining_space = space_limit
        current_avg_risk = 0.0
        current_groups = set()
        current_items_count = len(selected_items)
        current_total_value = selected_items['expected_value'].sum()

    # Step 4.2: Greedy selection for optional items
    # Sort optional items by expected_value / cost ratio (efficiency)
    optional_items['efficiency'] = optional_items['expected_value'] / optional_items['cost']
    optional_items_sorted = optional_items.sort_values('efficiency', ascending=False)

    for _, item in optional_items_sorted.iterrows():
        if current_items_count >= max_items_selected:
            break
        
        # Check constraints
        if (item['cost'] > remaining_budget or 
            item['labor_hours'] > remaining_labor or 
            item['space_units'] > remaining_space):
            continue
            
        # Check average risk constraint
        # New avg risk = (current_risk_sum + item_risk) / (current_count + 1)
        # We need: (current_risk_sum + item_risk) / (current_count + 1) <= max_avg_risk
        # => current_risk_sum + item_risk <= max_avg_risk * (current_count + 1)
        # => item_risk <= max_avg_risk * (current_count + 1) - current_risk_sum
        
        if current_items_count == 0:
            new_avg_risk = item['risk_score']
        else:
            new_avg_risk = (current_avg_risk * current_items_count + item['risk_score']) / (current_items_count + 1)
        
        if new_avg_risk > max_avg_risk:
            continue

        # Check groups
        if item['group'] not in current_groups:
            new_groups_count = len(current_groups) + 1
        else:
            new_groups_count = len(current_groups)

        if new_groups_count < min_groups_covered:
            continue

        # Select item
        selected_items = pd.concat([selected_items, pd.DataFrame([item])], ignore_index=True)
        remaining_budget -= item['cost']
        remaining_labor -= item['labor_hours']
        remaining_space -= item['space_units']
        current_avg_risk = new_avg_risk
        current_groups.add(item['group'])
        current_items_count += 1
        current_total_value += item['expected_value']

    # Step 4.3: Final Constraint Check and Repair
    # Recalculate stats
    final_items = selected_items
    final_groups = set(final_items['group'])
    final_avg_risk = final_items['risk_score'].mean() if len(final_items) > 0 else 0.0
    final_groups_count = len(final_groups)
    final_items_count = len(final_items)
    final_total_value = final_items['expected_value'].sum()
    final_budget_used = final_items['cost'].sum()
    final_labor_used = final_items['labor_hours'].sum()
    final_space_used = final_items['space_units'].sum()

    # Repair: If groups covered too few, try to add items that cover new groups
    # This is a simple heuristic: iterate through all items (including previously selected ones if not fully optimal, but usually we just add new ones)
    # Since we already did a greedy pass, let's try to add any remaining item that covers a new group and fits constraints
    all_candidates = items_df.copy()
    all_candidates['efficiency'] = all_candidates['expected_value'] / all_candidates['cost']
    all_candidates_sorted = all_candidates.sort_values('efficiency', ascending=False)

    for _, cand in all_candidates_sorted.iterrows():
        if cand['item_id'] in final_items['item_id'].tolist():
            continue
        if final_items_count >= max_items_selected:
            break
        
        # Check basic constraints
        if (cand['cost'] > remaining_budget or 
            cand['labor_hours'] > remaining_labor or 
            cand['space_units'] > remaining_space):
            continue
            
        # Check risk
        if final_items_count == 0:
            new_avg_risk = cand['risk_score']
        else:
            new_avg_risk = (final_avg_risk * final_items_count + cand['risk_score']) / (final_items_count + 1)
        
        if new_avg_risk > max_avg_risk:
            continue

        # Check groups
        if cand['group'] in final_groups:
            continue
            
        # Select
        final_items = pd.concat([final_items, pd.DataFrame([cand])], ignore_index=True)
        remaining_budget -= cand['cost']
        remaining_labor -= cand['labor_hours']
        remaining_space -= cand['space_units']
        final_avg_risk = new_avg_risk
        final_groups.add(cand['group'])
        final_items_count += 1
        final_total_value += cand['expected_value']

    # Final Repair: If still groups too few, try to swap or add more carefully
    # Simple fallback: If groups < min, try to find an item that adds a group and fits
    # We already did this in the loop, but let's ensure we didn't miss anything due to strict ordering
    # Re-scan all items to find one that adds a missing group and fits
    missing_groups = set()
    for g in items_df['group'].unique():
        if g not in final_groups:
            missing_groups.add(g)
    
    if len(missing_groups) > 0 and final_groups_count < min_groups_covered:
        # Try to add an item for each missing group
        for group in missing_groups:
            candidates_for_group = items_df[items_df['group'] == group].copy()
            # Sort by efficiency
            candidates_for_group['efficiency'] = candidates_for_group['expected_value'] / candidates_for_group['cost']
            candidates_for_group_sorted = candidates_for_group.sort_values('efficiency', ascending=False)
            
            for _, cand in candidates_for_group_sorted.iterrows():
                if cand['item_id'] in final_items['item_id'].tolist():
                    continue
                if final_items_count >= max_items_selected:
                    break
                
                # Check constraints
                if (cand['cost'] > remaining_budget or 
                    cand['labor_hours'] > remaining_labor or 
                    cand['space_units'] > remaining_space):
                    continue
                    
                # Check risk
                if final_items_count == 0:
                    new_avg_risk = cand['risk_score']
                else:
                    new_avg_risk = (final_avg_risk * final_items_count + cand['risk_score']) / (final_items_count + 1)
                
                if new_avg_risk > max_avg_risk:
                    continue
                
                # Select
                final_items = pd.concat([final_items, pd.DataFrame([cand])], ignore_index=True)
                remaining_budget -= cand['cost']
                remaining_labor -= cand['labor_hours']
                remaining_space -= cand['space_units']
                final_avg_risk = new_avg_risk
                final_groups.add(cand['group'])
                final_items_count += 1
                final_total_value += cand['expected_value']
                break # Move to next group

    # Final Repair: If still groups too few, we might need to drop a low value item to add a high value item for a new group
    # This is complex, let's try a simple swap: drop lowest value item, add highest value item for missing group
    if final_groups_count < min_groups_covered:
        # Find missing groups again
        missing_groups = set()
        for g in items_df['group'].unique():
            if g not in final_groups:
                missing_groups.add(g)
        
        if len(missing_groups) > 0:
            # Identify item to drop: lowest expected_value among selected
            if len(final_items) > 0:
                drop_idx = final_items['expected_value'].idxmin()
                drop_item = final_items.loc[drop_idx]
                
                # Identify item to add: highest expected_value for a missing group that fits
                for group in missing_groups:
                    candidates = items_df[items_df['group'] == group]
                    if len(candidates) == 0:
                        continue
                    # Sort by efficiency
                    candidates['efficiency'] = candidates['expected_value'] / candidates['cost']
                    candidates_sorted = candidates.sort_values('efficiency', ascending=False)
                    
                    for _, cand in candidates_sorted.iterrows():
                        if cand['item_id'] in final_items['item_id'].tolist():
                            continue
                        
                        # Check if adding fits
                        if (cand['cost'] > remaining_budget or 
                            cand['labor_hours'] > remaining_labor or 
                            cand['space_units'] > remaining_space):
                            continue
                            
                        # Check risk
                        if final_items_count == 0:
                            new_avg_risk = cand['risk_score']
                        else:
                            new_avg_risk = (final_avg_risk * final_items_count + cand['risk_score']) / (final_items_count + 1)
                        
                        if new_avg_risk > max_avg_risk:
                            continue
                        
                        # Perform swap
                        final_items = final_items.drop(final_items[final_items['item_id'] == drop_item['item_id']].index)
                        final_items = pd.concat([final_items, pd.DataFrame([cand])], ignore_index=True)
                        remaining_budget -= cand['cost'] + drop_item['cost']
                        remaining_labor -= cand['labor_hours'] + drop_item['labor_hours']
                        remaining_space -= cand['space_units'] + drop_item['space_units']
                        final_avg_risk = new_avg_risk
                        final_groups.add(cand['group'])
                        final_items_count += 1
                        final_total_value = final_items['expected_value'].sum()
                        final_budget_used = final_items['cost'].sum()
                        final_labor_used = final_items['labor_hours'].sum()
                        final_space_used = final_items['space_units'].sum()
                        break
                break

    # Final Validation
    # Recalculate all stats to be sure
    final_groups = set(final_items['group'])
    final_avg_risk = final_items['risk_score'].mean() if len(final_items) > 0 else 0.0
    final_groups_count = len(final_groups)
    final_items_count = len(final_items)
    final_total_value = final_items['expected_value'].sum()
    final_budget_used = final_items['cost'].sum()
    final_labor_used = final_items['labor_hours'].sum()
    final_space_used = final_items['space_units'].sum()

    # Create Submission CSV
    submission_df = pd.DataFrame({
        'item_id': final_items['item_id'],
        'selected': 1
    })
    
    # Ensure all items are in the dataframe (0 or 1)
    all_items_df = items_df.copy()
    all_items_df['selected'] = 0
    all_items_df.loc[all_items_df['item_id'].isin(final_items['item_id']), 'selected'] = 1
    
    submission_df = all_items_df[['item_id', 'selected']]
    submission_df.to_csv('submission/selection.csv', index=False)

    # Create Report
    report_lines = [
        "=== 广告投放组合优化报告 ===",
        "",
        "约束条件:",
        f"- 预算 (Budget): {budget}",
        f"- 人力工时 (Labor Limit): {labor_limit}",
        f"- 空间单位 (Space Limit): {space_limit}",
        f"- 最大平均风险 (Max Avg Risk): {max_avg_risk}",
        f"- 最少覆盖组别 (Min Groups): {min_groups_covered}",
        f"- 最多选择数量 (Max Items): {max_items_selected}",
        "",
        "方案统计:",
        f"- 选择项目数: {final_items_count}",
        f"- 总预期收益: {final_total_value}",
        f"- 预算使用: {final_budget_used} / {budget}",
        f"- 人力使用: {final_labor_used} / {labor_limit}",
        f"- 空间使用: {final_space_used} / {space_limit}",
        f"- 平均风险: {final_avg_risk:.2f}",
        f"- 覆盖组别: {final_groups_count} ({', '.join(sorted(final_groups))})",
        "",
        "约束满足情况:",
        f"- 预算约束: {'满足' if final_budget_used <= budget else '违反'}",
        f"- 人力约束: {'满足' if final_labor_used <= labor_limit else '违反'}",
        f"- 空间约束: {'满足' if final_space_used <= space_limit else '违反'}",
        f"- 风险约束: {'满足' if final_avg_risk <= max_avg_risk else '违反'}",
        f"- 组别约束: {'满足' if final_groups_count >= min_groups_covered else '违反'}",
        f"- 数量约束: {'满足' if final_items_count <= max_items_selected else '违反'}",
        "",
        "选择的项目列表:",
    ]
    
    for _, row in final_items.iterrows():
        report_lines.append(f"- {row['item_id']}: 收益={row['expected_value']}, 成本={row['cost']}, 组别={row['group']}")
    
    report_content = "\n".join(report_lines)
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

    print("Generation complete.")
    print(f"Groups covered: {final_groups_count} (Required: {min_groups_covered})")

if __name__ == "__main__":
    solve_ad_campaign()
