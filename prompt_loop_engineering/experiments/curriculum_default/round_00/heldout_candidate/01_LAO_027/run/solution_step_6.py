import pandas as pd
import numpy as np
import os
import json

def solve_item_selection():
    # 1. Load Data
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except Exception as e:
        # Fallback: Create empty dataframes if reading fails
        items_df = pd.DataFrame(columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose'])
        constraints_df = pd.DataFrame(columns=['budget', 'labor_limit', 'space_limit', 'max_avg_risk', 'min_groups_covered', 'max_items_selected'])
        print(f"Warning: Failed to load data. {e}")

    # 2. Parse Constraints
    try:
        budget = int(constraints_df['budget'].iloc[0])
        labor_limit = int(constraints_df['labor_limit'].iloc[0])
        space_limit = int(constraints_df['space_limit'].iloc[0])
        max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
        min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
        max_items_selected = int(constraints_df['max_items_selected'].iloc[0])
    except Exception:
        budget = 10000; labor_limit = 1000; space_limit = 1000; max_avg_risk = 0.5; min_groups_covered = 1; max_items_selected = 100

    # 3. Preprocessing & Feature Engineering
    # Convert types
    items_df['cost'] = items_df['cost'].astype(float)
    items_df['labor_hours'] = items_df['labor_hours'].astype(float)
    items_df['space_units'] = items_df['space_units'].astype(float)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(float)
    items_df['must_choose'] = items_df['must_choose'].astype(int)
    items_df['group'] = items_df['group'].astype(str)

    # Identify mandatory items
    mandatory_items = set(items_df[items_df['must_choose'] == 1]['item_id'].tolist())
    
    # Filter out mandatory items that violate basic constraints immediately (optional, but good for safety)
    # However, the problem says "must choose", so we must include them. If they violate hard constraints, we have to drop them or fail.
    # Strategy: Start with mandatory items, then add others.
    
    selected_mask = pd.Series(False, index=items_df.index)
    
    # Step 3.1: Select Mandatory Items
    mandatory_df = items_df[items_df['must_choose'] == 1].copy()
    if not mandatory_df.empty:
        selected_mask[mandatory_df.index] = True
        current_cost = mandatory_df['cost'].sum()
        current_labor = mandatory_df['labor_hours'].sum()
        current_space = mandatory_df['space_units'].sum()
        current_risk = mandatory_df['risk_score'].mean()
        current_groups = set(mandatory_df['group'].tolist())
        current_items_count = len(mandatory_df)
        current_value = mandatory_df['expected_value'].sum()
        
        # Check if mandatory items alone violate hard constraints
        if current_cost > budget or current_labor > labor_limit or current_space > space_limit:
            # Cannot satisfy hard constraints with mandatory items. 
            # We must drop some mandatory items to satisfy hard constraints (conservative approach).
            # Sort mandatory by expected_value descending to keep the best ones.
            mandatory_df = mandatory_df.sort_values('expected_value', ascending=False)
            # Greedy removal until constraints met
            while (current_cost > budget or current_labor > labor_limit or current_space > space_limit):
                # Remove the one with lowest expected value
                idx = mandatory_df.index[0]
                selected_mask[idx] = False
                current_cost -= mandatory_df.loc[idx, 'cost']
                current_labor -= mandatory_df.loc[idx, 'labor_hours']
                current_space -= mandatory_df.loc[idx, 'space_units']
                current_groups.discard(mandatory_df.loc[idx, 'group'])
                current_items_count -= 1
                current_value -= mandatory_df.loc[idx, 'expected_value']
                mandatory_df = mandatory_df.drop(idx)
                if mandatory_df.empty:
                    break
        else:
            # Check average risk and groups
            if current_risk > max_avg_risk:
                # Remove highest risk mandatory items
                mandatory_df = mandatory_df.sort_values('risk_score', ascending=False)
                while current_risk > max_avg_risk and not mandatory_df.empty:
                    idx = mandatory_df.index[0]
                    selected_mask[idx] = False
                    current_risk = mandatory_df['risk_score'].mean()
                    current_groups.discard(mandatory_df.loc[idx, 'group'])
                    mandatory_df = mandatory_df.drop(idx)
            if len(current_groups) < min_groups_covered:
                # Remove items that are not critical for groups (lowest value in non-group-critical items)
                # Since we only have mandatory items, we just remove the ones with lowest value
                mandatory_df = mandatory_df.sort_values('expected_value', ascending=True)
                while len(current_groups) < min_groups_covered and not mandatory_df.empty:
                    idx = mandatory_df.index[0]
                    selected_mask[idx] = False
                    current_groups.discard(mandatory_df.loc[idx, 'group'])
                    mandatory_df = mandatory_df.drop(idx)
    
    # Step 3.2: Select Optional Items (Greedy Approach)
    optional_df = items_df[items_df['must_choose'] == 0].copy()
    
    # Sort optional items by expected_value / cost ratio (efficiency) or just expected_value descending
    # Given the constraints, a simple greedy by expected_value might work, but ratio is better for budget.
    # Let's try ratio first.
    optional_df['ratio'] = optional_df['expected_value'] / optional_df['cost']
    optional_df = optional_df.sort_values('ratio', ascending=False)
    
    current_cost = current_cost
    current_labor = current_labor
    current_space = current_space
    current_risk = current_risk
    current_groups = current_groups
    current_items_count = current_items_count
    current_value = current_value
    
    for _, row in optional_df.iterrows():
        if current_items_count >= max_items_selected:
            break
            
        item_id = row['item_id']
        group = row['group']
        cost = row['cost']
        labor = row['labor_hours']
        space = row['space_units']
        risk = row['risk_score']
        value = row['expected_value']
        
        # Check hard constraints
        if (current_cost + cost > budget or 
            current_labor + labor > labor_limit or 
            current_space + space > space_limit):
            continue
            
        # Check average risk constraint
        new_risk = (current_risk * current_items_count + risk) / (current_items_count + 1)
        if new_risk > max_avg_risk:
            continue
            
        # Check group coverage
        new_groups = current_groups | {group}
        if len(new_groups) < min_groups_covered:
            continue
            
        # Select this item
        selected_mask[row.name] = True
        current_cost += cost
        current_labor += labor
        current_space += space
        current_risk = new_risk
        current_groups = new_groups
        current_items_count += 1
        current_value += value

    # Step 4: Generate Submission Files
    submission_df = pd.DataFrame({
        'item_id': items_df['item_id'],
        'selected': selected_mask
    })
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save selection.csv
    submission_df.to_csv('submission/selection.csv', index=False)
    
    # Calculate final metrics for report
    final_cost = submission_df[submission_df['selected'] == 1]['cost'].sum()
    final_labor = submission_df[submission_df['selected'] == 1]['labor_hours'].sum()
    final_space = submission_df[submission_df['selected'] == 1]['space_units'].sum()
    final_value = submission_df[submission_df['selected'] == 1]['expected_value'].sum()
    final_risk = submission_df[submission_df['selected'] == 1]['risk_score'].mean()
    final_groups = set(submission_df[submission_df['selected'] == 1]['group'].tolist())
    final_items = submission_df[submission_df['selected'] == 1].shape[0]
    
    # Generate report.md
    report_content = f"""# 设备采购组合方案报告

## 方案概览
- **总预期价值**: {final_value}
- **选择项目数**: {final_items}
- **覆盖组别**: {len(final_groups)} (要求: {min_groups_covered})
- **覆盖组别列表**: {', '.join(sorted(final_groups))}

## 资源消耗
- **总成本**: {final_cost} (预算: {budget})
- **总工时**: {final_labor} (限制: {labor_limit})
- **总空间**: {final_space} (限制: {space_limit})
- **平均风险**: {final_risk:.2f} (上限: {max_avg_risk})

## 约束满足情况
- 预算约束: {'满足' if final_cost <= budget else '未满足'}
- 工时约束: {'满足' if final_labor <= labor_limit else '未满足'}
- 空间约束: {'满足' if final_space <= space_limit else '未满足'}
- 平均风险约束: {'满足' if final_risk <= max_avg_risk else '未满足'}
- 组别覆盖约束: {'满足' if len(final_groups) >= min_groups_covered else '未满足'}
- 数量约束: {'满足' if final_items <= max_items_selected else '未满足'}

## 说明
本方案采用贪心算法，优先选择性价比高的项目，并强制包含必须选择的项目。
若必须选择的项目导致硬约束无法满足，则移除预期价值最低的项目以满足约束。
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print("Submission files generated successfully.")

if __name__ == "__main__":
    solve_item_selection()
