import pandas as pd
import numpy as np
import os
import json

def load_data():
    # Load items and constraints
    items_path = "test/data/items.csv"
    constraints_path = "test/data/constraints.csv"
    
    try:
        items_df = pd.read_csv(items_path)
    except Exception as e:
        print(f"Error loading items: {e}")
        items_df = pd.DataFrame(columns=["item_id", "group", "cost", "labor_hours", "space_units", "risk_score", "expected_value", "must_choose"])
        
    try:
        constraints_df = pd.read_csv(constraints_path)
    except Exception as e:
        print(f"Error loading constraints: {e}")
        constraints_df = pd.DataFrame(columns=["budget", "labor_limit", "space_limit", "max_avg_risk", "min_groups_covered", "max_items_selected"])
        
    return items_df, constraints_df

def solve_knapsack(items_df, constraints_df):
    # Initialize selection array
    n = len(items_df)
    selected = np.zeros(n, dtype=int)
    
    # 1. Handle must_choose constraints
    must_choose_mask = items_df['must_choose'] == 1
    if must_choose_mask.any():
        selected[must_choose_mask] = 1
        items_df = items_df[must_choose_mask]
        n = len(items_df)
        selected = selected[:n]
        
    # 2. Greedy approach based on expected_value / cost ratio (Value Density)
    # Sort by value density descending
    if len(items_df) > 0:
        items_df = items_df.copy()
        items_df['density'] = items_df['expected_value'] / items_df['cost']
        items_df = items_df.sort_values(by='density', ascending=False)
        
        # Reset index to match original item_ids if needed, but we work with current subset
        current_items = items_df.reset_index(drop=True)
        
        # Greedy selection
        for idx, row in current_items.iterrows():
            if selected[idx] == 1:
                continue
                
            # Check constraints before adding
            cost = row['cost']
            labor = row['labor_hours']
            space = row['space_units']
            risk = row['risk_score']
            group = row['group']
            
            # Temporarily add to check
            # We need to track current totals
            # Since we are iterating, we can just check against current totals
            # But we need to know current totals. Let's maintain them.
            pass

    # Re-implementing with explicit tracking
    if len(items_df) == 0:
        return selected, items_df
    
    # Re-sort original items by density
    items_df = items_df.copy()
    items_df['density'] = items_df['expected_value'] / items_df['cost']
    items_df = items_df.sort_values(by='density', ascending=False)
    
    # Reset index to align with original order for selection array
    items_df = items_df.reset_index(drop=True)
    
    # Initialize tracking variables
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    selected_groups = set()
    selected_count = 0
    
    # We need to map back to original indices. 
    # Let's create a mapping from the sorted index to the original index.
    # But since we reset index, we lost original index. 
    # Let's store original index before sorting.
    
    # Better approach: Keep original index, sort, then iterate.
    items_df = items_df.copy()
    items_df['density'] = items_df['expected_value'] / items_df['cost']
    items_df = items_df.sort_values(by='density', ascending=False)
    
    # Get original indices
    original_indices = items_df.index.tolist()
    
    # Sort indices based on density
    sorted_indices = items_df.index.tolist()
    
    # Re-sort the dataframe to match sorted_indices
    items_df_sorted = items_df.iloc[sorted_indices].reset_index(drop=True)
    
    # Now iterate
    for idx, row in items_df_sorted.iterrows():
        if selected[idx] == 1:
            continue
            
        cost = row['cost']
        labor = row['labor_hours']
        space = row['space_units']
        risk = row['risk_score']
        group = row['group']
        
        # Check hard constraints
        if (current_cost + cost > constraints_df['budget'].iloc[0]) or \
           (current_labor + labor > constraints_df['labor_limit'].iloc[0]) or \
           (current_space + space > constraints_df['space_limit'].iloc[0]):
            continue
            
        # Check average risk constraint
        # (current_risk_sum + risk) / (selected_count + 1) <= max_avg_risk
        max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
        if selected_count > 0:
            new_avg_risk = (current_risk_sum + risk) / (selected_count + 1)
            if new_avg_risk > max_avg_risk:
                continue
        else:
            if risk > max_avg_risk:
                continue
                
        # Check group coverage
        if group not in selected_groups:
            selected_groups.add(group)
            
        # Check max items
        max_items = int(constraints_df['max_items_selected'].iloc[0])
        if selected_count + 1 > max_items:
            continue
            
        # Select this item
        selected[idx] = 1
        current_cost += cost
        current_labor += labor
        current_space += space
        current_risk_sum += risk
        selected_count += 1
        
    return selected, items_df

def generate_submission(selected, items_df, constraints_df):
    # Create submission dataframe
    submission_df = pd.DataFrame({
        'item_id': items_df['item_id'].values,
        'selected': selected
    })
    
    # Ensure columns exist
    if 'item_id' not in submission_df.columns:
        submission_df['item_id'] = []
    if 'selected' not in submission_df.columns:
        submission_df['selected'] = []
        
    # Save to file
    os.makedirs("submission", exist_ok=True)
    submission_df.to_csv("submission/selection.csv", index=False)
    
    # Generate report
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups = int(constraints_df['min_groups_covered'].iloc[0])
    max_items = int(constraints_df['max_items_selected'].iloc[0])
    
    total_cost = int(selected[selected==1].sum() * 0) # Placeholder, calculate properly
    # Recalculate totals from selected items
    selected_mask = selected == 1
    if len(selected_mask) > 0:
        selected_items = items_df[selected_mask]
        total_cost = int(selected_items['cost'].sum())
        total_labor = int(selected_items['labor_hours'].sum())
        total_space = int(selected_items['space_units'].sum())
        total_risk = float(selected_items['risk_score'].sum())
        avg_risk = total_risk / len(selected_items) if len(selected_items) > 0 else 0
        covered_groups = len(selected_items['group'].unique())
        total_value = int(selected_items['expected_value'].sum())
    else:
        total_cost = 0
        total_labor = 0
        total_space = 0
        total_risk = 0
        avg_risk = 0
        covered_groups = 0
        total_value = 0
        
    report = f"""# 公益物资装箱方案报告

## 方案概览
- 选择项目数量：{len(selected[selected==1])}
- 总预期价值：{total_value}

## 约束满足情况
- 预算约束 (limit: {budget}, used: {total_cost}): {'满足' if total_cost <= budget else '违反'}
- 人力约束 (limit: {labor_limit}, used: {total_labor}): {'满足' if total_labor <= labor_limit else '违反'}
- 空间约束 (limit: {space_limit}, used: {total_space}): {'满足' if total_space <= space_limit else '违反'}
- 平均风险 (limit: {max_avg_risk}, actual: {avg_risk:.2f}): {'满足' if avg_risk <= max_avg_risk else '违反'}
- 覆盖组别 (min: {min_groups}, actual: {covered_groups}): {'满足' if covered_groups >= min_groups else '违反'}
- 最大数量 (limit: {max_items}, actual: {len(selected[selected==1])}): {'满足' if len(selected[selected==1]) <= max_items else '违反'}

## 结论
{'方案可行' if (total_cost <= budget and total_labor <= labor_limit and total_space <= space_limit and avg_risk <= max_avg_risk and covered_groups >= min_groups and len(selected[selected==1]) <= max_items) else '方案不可行，需调整'}
"""
    
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report)
        
    return submission_df

def main():
    # Load data
    items_df, constraints_df = load_data()
    
    if len(items_df) == 0 or len(constraints_df) == 0:
        # Fallback for empty data
        print("Warning: Empty data loaded. Generating empty submission.")
        submission_df = pd.DataFrame(columns=["item_id", "selected"])
        os.makedirs("submission", exist_ok=True)
        submission_df.to_csv("submission/selection.csv", index=False)
        with open("submission/report.md", "w", encoding="utf-8") as f:
            f.write("No data available.\n")
        return

    # Solve
    selected, items_df = solve_knapsack(items_df, constraints_df)
    
    # Generate submission
    submission_df = generate_submission(selected, items_df, constraints_df)
    
    # Final check
    print("Submission generated successfully.")

if __name__ == "__main__":
    main()
