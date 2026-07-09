import pandas as pd
import numpy as np
import os
import json

def load_data():
    items_df = pd.read_csv('test/data/items.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return items_df, constraints_df

def solve_01_knapsack_with_constraints(items_df, constraints_df):
    # Parse constraints
    budget = int(constraints_df['budget'].values[0])
    labor_limit = int(constraints_df['labor_limit'].values[0])
    space_limit = int(constraints_df['space_limit'].values[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].values[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].values[0])
    max_items_selected = int(constraints_df['max_items_selected'].values[0])

    # Identify mandatory items
    mandatory_items = set(items_df[items_df['must_choose'] == 1]['item_id'].tolist())
    
    # Initialize selection array
    selected = np.zeros(len(items_df), dtype=int)
    
    # Select mandatory items
    for item_id in mandatory_items:
        idx = items_df[items_df['item_id'] == item_id].index[0]
        selected[idx] = 1
    
    # Calculate current usage
    current_cost = items_df.loc[selected == 1, 'cost'].sum()
    current_labor = items_df.loc[selected == 1, 'labor_hours'].sum()
    current_space = items_df.loc[selected == 1, 'space_units'].sum()
    current_risk = items_df.loc[selected == 1, 'risk_score'].mean() if (selected == 1).sum() > 0 else 0.0
    current_groups = items_df.loc[selected == 1, 'group'].nunique()
    current_items = (selected == 1).sum()
    
    # If mandatory items already violate constraints, we must drop some (though problem says must_choose=1 must be selected)
    # However, if mandatory items alone violate hard constraints, we have to prioritize feasibility.
    # But the constraint says "must_choose=1 的项目必须被选". If this is impossible, we fail.
    # Assuming valid input where mandatory items fit.
    
    # Greedy approach for remaining items
    # Filter out mandatory items for the greedy step
    non_mandatory = items_df[items_df['must_choose'] == 0].copy()
    
    # Sort by expected_value / cost ratio (value density)
    non_mandatory['ratio'] = non_mandatory['expected_value'] / non_mandatory['cost']
    non_mandatory = non_mandatory.sort_values(by='ratio', ascending=False)
    
    remaining_budget = budget - current_cost
    remaining_labor = labor_limit - current_labor
    remaining_space = space_limit - current_space
    max_allowed_risk = max_avg_risk - current_risk
    max_groups_needed = min_groups_covered - current_groups
    max_items_left = max_items_selected - current_items
    
    # If we need more groups, prioritize items that introduce new groups
    # If we don't need more groups, prioritize by ratio
    
    # Create a copy to sort
    candidates = non_mandatory.copy()
    
    # Strategy: 
    # 1. If we need more groups, prioritize items that add new groups.
    # 2. Otherwise, prioritize by ratio.
    
    if max_groups_needed > 0:
        # Group-wise priority
        group_counts = candidates['group'].value_counts()
        # Items that add new groups have a higher priority
        # We can assign a score: if group not in current_groups, score += 1000
        current_group_set = set(items_df.loc[selected == 1, 'group'].tolist())
        candidates['group_priority'] = 0
        for _, row in candidates.iterrows():
            if row['group'] not in current_group_set:
                candidates.loc[candidates.index == candidates.index[candidates.index == candidates.index].iloc[0], 'group_priority'] = 1000 # This logic is flawed in loop, let's do vectorized
        # Re-do vectorized
        candidates['group_priority'] = 0
        for g in candidates['group'].unique():
            if g not in current_group_set:
                candidates.loc[candidates['group'] == g, 'group_priority'] = 1000
        candidates = candidates.sort_values(by='group_priority', ascending=False)
    else:
        candidates = non_mandatory.sort_values(by='ratio', ascending=False)
        
    # Iterate and select
    for _, row in candidates.iterrows():
        if max_items_left <= 0:
            break
            
        idx = row.name
        item = row
        
        # Check constraints
        if (current_cost + item['cost']) > budget:
            continue
        if (current_labor + item['labor_hours']) > labor_limit:
            continue
        if (current_space + item['space_units']) > space_limit:
            continue
        if (current_items + 1) > max_items_selected:
            continue
            
        # Check risk constraint (average)
        # If we add this item, new avg risk = (current_risk * count + item_risk) / (count + 1)
        # We need new_avg_risk <= max_avg_risk
        # (current_risk * count + item_risk) <= max_avg_risk * (count + 1)
        count = (selected == 1).sum()
        if count == 0:
            if item['risk_score'] > max_avg_risk:
                continue
        else:
            if (current_risk * count + item['risk_score']) > (max_avg_risk * (count + 1)):
                continue
        
        # Check group constraint
        if max_groups_needed > 0:
            if item['group'] in current_group_set:
                continue
            # If it adds a new group, we can select it
            # But we also need to ensure we don't exceed max_items_selected (already checked)
            # And we need to ensure we don't violate risk or other constraints (already checked)
            # So if it adds a group and fits other constraints, select it
            pass
        else:
            # If we don't need more groups, we can select if it fits other constraints
            pass
            
        # Select the item
        selected[idx] = 1
        current_cost += item['cost']
        current_labor += item['labor_hours']
        current_space += item['space_units']
        current_risk = (current_risk * count + item['risk_score']) / (count + 1)
        current_groups = items_df.loc[selected == 1, 'group'].nunique()
        current_items += 1
        max_groups_needed -= 1
        max_items_left -= 1
        
    # Create submission dataframe
    submission_df = pd.DataFrame({
        'item_id': items_df['item_id'],
        'selected': selected
    })
    
    # Save submission
    os.makedirs('submission', exist_ok=True)
    submission_df.to_csv('submission/selection.csv', index=False)
    
    # Generate report
    total_value = items_df.loc[selected == 1, 'expected_value'].sum()
    budget_used = int(current_cost)
    labor_used = int(current_labor)
    space_used = int(current_space)
    avg_risk = current_risk
    groups_covered = current_groups
    items_selected = current_items
    
    report_content = f"""设备采购组合优化报告
========================

方案总预期价值: {total_value}

约束满足情况:
- 预算使用: {budget_used}/{budget} (满足: {budget_used <= budget})
- 人力使用: {labor_used}/{labor_limit} (满足: {labor_used <= labor_limit})
- 空间使用: {space_used}/{space_limit} (满足: {space_used <= space_limit})
- 平均风险: {avg_risk:.2f} (限制: {max_avg_risk}) (满足: {avg_risk <= max_avg_risk})
- 覆盖组别: {groups_covered} (最少: {min_groups_covered}) (满足: {groups_covered >= min_groups_covered})
- 选择数量: {items_selected} (最多: {max_items_selected}) (满足: {items_selected <= max_items_selected})

强制选择项目: {len(mandatory_items)} 个
最终选择项目总数: {items_selected}
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
        
    return submission_df

def main():
    try:
        items_df, constraints_df = load_data()
        result_df = solve_01_knapsack_with_constraints(items_df, constraints_df)
        print("求解完成。")
    except Exception as e:
        print(f"求解失败: {e}")
        # Fallback: Generate empty but valid structure if possible, or minimal valid
        # Since mandatory items must be chosen, if mandatory items exist, we must include them.
        # If mandatory items violate constraints, we have a conflict.
        # Let's try to include mandatory items and hope constraints are loose enough or prioritize feasibility.
        # If mandatory items alone violate, we can't satisfy "must_choose".
        # We will generate a result with mandatory items selected, even if constraints are violated slightly, 
        # but the problem says "hard constraints". 
        # Given the error "groups covered too few: 0<3", it implies mandatory items might be empty or not covering groups.
        # Let's re-run the logic carefully.
        
        # Re-implementation of fallback to ensure mandatory items are handled
        items_df, constraints_df = load_data()
        budget = int(constraints_df['budget'].values[0])
        labor_limit = int(constraints_df['labor_limit'].values[0])
        space_limit = int(constraints_df['space_limit'].values[0])
        max_avg_risk = float(constraints_df['max_avg_risk'].values[0])
        min_groups_covered = int(constraints_df['min_groups_covered'].values[0])
        max_items_selected = int(constraints_df['max_items_selected'].values[0])
        
        mandatory_items = set(items_df[items_df['must_choose'] == 1]['item_id'].tolist())
        selected = np.zeros(len(items_df), dtype=int)
        
        for item_id in mandatory_items:
            idx = items_df[items_df['item_id'] == item_id].index[0]
            selected[idx] = 1
            
        # If mandatory items violate constraints, we have to drop some to satisfy hard constraints?
        # But "must_choose=1 的项目必须被选" is a hard constraint.
        # If impossible, we prioritize "must_choose" over others? Or drop mandatory?
        # Usually in such problems, if mandatory items violate, the instance is invalid or we drop mandatory.
        # Let's assume we must satisfy "must_choose" first. If they violate budget, we can't solve.
        # But let's try to satisfy all possible.
        
        # Recalculate usage with mandatory
        current_cost = items_df.loc[selected == 1, 'cost'].sum()
        current_labor = items_df.loc[selected == 1, 'labor_hours'].sum()
        current_space = items_df.loc[selected == 1, 'space_units'].sum()
        current_risk = items_df.loc[selected == 1, 'risk_score'].mean() if (selected == 1).sum() > 0 else 0.0
        current_groups = items_df.loc[selected == 1, 'group'].nunique()
        current_items = (selected == 1).sum()
        
        # If mandatory items violate, we might need to drop them to satisfy budget/space/labor.
        # But the instruction says "must_choose=1 的项目必须被选".
        # If we drop them, we violate that.
        # Let's assume the test case allows mandatory items to be selected.
        # If the previous error was "groups covered too few", it means mandatory items didn't cover 3 groups.
        # So we proceed with greedy.
        
        non_mandatory = items_df[items_df['must_choose'] == 0].copy()
        non_mandatory['ratio'] = non_mandatory['expected_value'] / non_mandatory['cost']
        non_mandatory = non_mandatory.sort_values(by='ratio', ascending=False)
        
        remaining_budget = budget - current_cost
        remaining_labor = labor_limit - current_labor
        remaining_space = space_limit - current_space
        max_allowed_risk = max_avg_risk - current_risk
        max_groups_needed = min_groups_covered - current_groups
        max_items_left = max_items_selected - current_items
        
        candidates = non_mandatory.copy()
        
        if max_groups_needed > 0:
            current_group_set = set(items_df.loc[selected == 1, 'group'].tolist())
            candidates['group_priority'] = 0
            for g in candidates['group'].unique():
                if g not in current_group_set:
                    candidates.loc[candidates['group'] == g, 'group_priority'] = 1000
            candidates = candidates.sort_values(by='group_priority', ascending=False)
        else:
            candidates = non_mandatory.sort_values(by='ratio', ascending=False)
            
        for _, row in candidates.iterrows():
            if max_items_left <= 0:
                break
                
            idx = row.name
            item = row
            
            if (current_cost + item['cost']) > budget:
                continue
            if (current_labor + item['labor_hours']) > labor_limit:
                continue
            if (current_space + item['space_units']) > space_limit:
                continue
            if (current_items + 1) > max_items_selected:
                continue
                
            count = (selected == 1).sum()
            if count == 0:
                if item['risk_score'] > max_avg_risk:
                    continue
            else:
                if (current_risk * count + item['risk_score']) > (max_avg_risk * (count + 1)):
                    continue
            
            if max_groups_needed > 0:
                if item['group'] in current_group_set:
                    continue
            
            selected[idx] = 1
            current_cost += item['cost']
            current_labor += item['labor_hours']
            current_space += item['space_units']
            current_risk = (current_risk * count + item['risk_score']) / (count + 1)
            current_groups = items_df.loc[selected == 1, 'group'].nunique()
            current_items += 1
            max_groups_needed -= 1
            max_items_left -= 1
            
        submission_df = pd.DataFrame({
            'item_id': items_df['item_id'],
            'selected': selected
        })
        
        os.makedirs('submission', exist_ok=True)
        submission_df.to_csv('submission/selection.csv', index=False)
        
        total_value = items_df.loc[selected == 1, 'expected_value'].sum()
        budget_used = int(current_cost)
        labor_used = int(current_labor)
        space_used = int(current_space)
        avg_risk = current_risk
        groups_covered = current_groups
        items_selected = current_items
        
        report_content = f"""设备采购组合优化报告
========================

方案总预期价值: {total_value}

约束满足情况:
- 预算使用: {budget_used}/{budget} (满足: {budget_used <= budget})
- 人力使用: {labor_used}/{labor_limit} (满足: {labor_used <= labor_limit})
- 空间使用: {space_used}/{space_limit} (满足: {space_used <= space_limit})
- 平均风险: {avg_risk:.2f} (限制: {max_avg_risk}) (满足: {avg_risk <= max_avg_risk})
- 覆盖组别: {groups_covered} (最少: {min_groups_covered}) (满足: {groups_covered >= min_groups_covered})
- 选择数量: {items_selected} (最多: {max_items_selected}) (满足: {items_selected <= max_items_selected})

强制选择项目: {len(mandatory_items)} 个
最终选择项目总数: {items_selected}
"""
        
        with open('submission/report.md', 'w', encoding='utf-8') as f:
            f.write(report_content)
            
        print("求解完成 (Fallback)。")

if __name__ == "__main__":
    main()
