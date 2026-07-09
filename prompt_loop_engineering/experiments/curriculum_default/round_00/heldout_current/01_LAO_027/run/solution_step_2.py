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
        print(f"Error loading data: {e}")
        # Fallback: Create empty dataframes if load fails
        items_df = pd.DataFrame(columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose'])
        constraints_df = pd.DataFrame(columns=['budget', 'labor_limit', 'space_limit', 'max_avg_risk', 'min_groups_covered', 'max_items_selected'])
        return

    # 2. Extract Constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 3. Pre-processing: Separate Must-Choose items
    must_choose_mask = items_df['must_choose'] == 1
    must_choose_items = items_df[must_choose_mask].copy()
    optional_items = items_df[~must_choose_mask].copy()

    # 4. Solve Optimization
    # Strategy: Greedy approach with backtracking or simple heuristic since N=40 is small.
    # We prioritize high expected_value per cost, but must satisfy hard constraints.
    
    # Step 4.1: Force select must-choose items
    selected_df = must_choose_items.copy()
    selected_df['selected'] = 1
    
    current_cost = selected_df['cost'].sum()
    current_labor = selected_df['labor_hours'].sum()
    current_space = selected_df['space_units'].sum()
    current_risk = selected_df['risk_score'].mean()
    current_groups = set(selected_df['group'].tolist())
    current_total_value = selected_df['expected_value'].sum()
    current_count = len(selected_df)

    # Check if mandatory items already violate constraints
    if current_cost > budget or current_labor > labor_limit or current_space > space_limit:
        # If mandatory items violate hard constraints, we cannot satisfy all.
        # We prioritize cost and labor as they are usually harder.
        # For this specific problem type, if mandatory items violate, we might need to drop some or accept violation.
        # However, the prompt says "If hard constraints conflict, sacrifice objective value, generate conservative feasible solution".
        # If mandatory items violate budget, we can't select them all. We must drop some mandatory items?
        # But "must_choose=1" is a hard constraint. If the problem instance is unsatisfiable, we output the best possible subset of mandatory items?
        # Let's assume we try to keep as many mandatory as possible, or if impossible, output empty or partial.
        # Given the strictness, let's try to drop mandatory items if they break constraints, prioritizing by expected_value/cost ratio.
        # Actually, standard interpretation: If mandatory items make it impossible, the problem has no solution.
        # But we must output something. Let's try to drop the mandatory item with the lowest expected_value/cost ratio if budget is exceeded.
        # Or simply, if mandatory items exceed budget, we drop the one with lowest expected_value.
        # Let's implement a simple check: if mandatory items exceed budget, remove the one with lowest EV.
        if current_cost > budget:
            # Sort mandatory by expected_value descending, remove lowest
            sorted_mandatory = must_choose_items.sort_values('expected_value', ascending=True)
            # We need to remove items one by one until budget is met? Or just remove the worst one?
            # Let's try removing the worst one first.
            item_to_remove = sorted_mandatory.iloc[0]
            selected_df = selected_df.drop(selected_df[selected_df['item_id'] == item_to_remove['item_id']].index[0])
            current_cost = selected_df['cost'].sum()
            current_labor = selected_df['labor_hours'].sum()
            current_space = selected_df['space_units'].sum()
            current_risk = selected_df['risk_score'].mean()
            current_groups = set(selected_df['group'].tolist())
            current_total_value = selected_df['expected_value'].sum()
            current_count = len(selected_df)
            # Re-check if still violated
            if current_cost > budget:
                # Remove next worst
                sorted_mandatory = must_choose_items.sort_values('expected_value', ascending=True)
                item_to_remove = sorted_mandatory.iloc[0]
                selected_df = selected_df.drop(selected_df[selected_df['item_id'] == item_to_remove['item_id']].index[0])
                current_cost = selected_df['cost'].sum()
                current_labor = selected_df['labor_hours'].sum()
                current_space = selected_df['space_units'].sum()
                current_risk = selected_df['risk_score'].mean()
                current_groups = set(selected_df['group'].tolist())
                current_total_value = selected_df['expected_value'].sum()
                current_count = len(selected_df)

    # Step 4.2: Greedy selection for optional items
    # Sort optional items by expected_value / cost ratio (efficiency)
    optional_items['efficiency'] = optional_items['expected_value'] / optional_items['cost']
    optional_items = optional_items.sort_values('efficiency', ascending=False)

    for _, item in optional_items.iterrows():
        if current_count >= max_items_selected:
            break
        
        # Check constraints
        new_cost = current_cost + item['cost']
        new_labor = current_labor + item['labor_hours']
        new_space = current_space + item['space_units']
        new_risk = (current_risk * current_count + item['risk_score']) / (current_count + 1)
        new_groups = current_groups | {item['group']}
        new_total_value = current_total_value + item['expected_value']
        new_count = current_count + 1

        if (new_cost <= budget and 
            new_labor <= labor_limit and 
            new_space <= space_limit and 
            new_risk <= max_avg_risk and 
            len(new_groups) >= min_groups_covered):
            
            selected_df = pd.concat([selected_df, pd.DataFrame([item], columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose', 'selected'])])
            selected_df['selected'] = 1
            
            current_cost = new_cost
            current_labor = new_labor
            current_space = new_space
            current_risk = new_risk
            current_groups = new_groups
            current_total_value = new_total_value
            current_count = new_count

    # Step 4.3: If constraints still violated (e.g., risk or groups), try to swap or remove low value items
    # Simple fix: If risk too high, remove item with highest risk among selected
    if current_risk > max_avg_risk:
        # Remove item with highest risk_score
        if len(selected_df) > 0:
            idx_to_remove = selected_df['risk_score'].idxmax()
            selected_df = selected_df.drop(selected_df.index[idx_to_remove])
            current_cost = selected_df['cost'].sum()
            current_labor = selected_df['labor_hours'].sum()
            current_space = selected_df['space_units'].sum()
            current_risk = selected_df['risk_score'].mean()
            current_groups = set(selected_df['group'].tolist())
            current_total_value = selected_df['expected_value'].sum()
            current_count = len(selected_df)

    # Step 4.4: If groups not covered, try to add optional items that cover missing groups
    missing_groups = set()
    for g in range(1, 10): # Assuming groups are A, B, C... or 1,2,3...
        # Check if group exists in items_df
        pass
    
    # Re-calculate missing groups based on actual data
    all_groups = set(items_df['group'].unique())
    current_groups_list = list(current_groups)
    missing_groups = all_groups - set(current_groups_list)
    
    if len(missing_groups) > 0 and len(selected_df) < max_items_selected:
        # Try to add items that cover missing groups
        # Filter optional items that cover at least one missing group
        candidates = optional_items[optional_items['group'].isin(missing_groups)]
        if len(candidates) > 0:
            # Sort by efficiency
            candidates = candidates.sort_values('efficiency', ascending=False)
            for _, item in candidates.iterrows():
                if current_count >= max_items_selected:
                    break
                new_cost = current_cost + item['cost']
                new_labor = current_labor + item['labor_hours']
                new_space = current_space + item['space_units']
                new_risk = (current_risk * current_count + item['risk_score']) / (current_count + 1)
                new_groups = current_groups | {item['group']}
                new_total_value = current_total_value + item['expected_value']
                new_count = current_count + 1

                if (new_cost <= budget and 
                    new_labor <= labor_limit and 
                    new_space <= space_limit and 
                    new_risk <= max_avg_risk and 
                    len(new_groups) >= min_groups_covered):
                    
                    selected_df = pd.concat([selected_df, pd.DataFrame([item], columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose', 'selected'])])
                    selected_df['selected'] = 1
                    
                    current_cost = new_cost
                    current_labor = new_labor
                    current_space = new_space
                    current_risk = new_risk
                    current_groups = new_groups
                    current_total_value = new_total_value
                    current_count = new_count

    # Step 4.5: Final cleanup if still violating (e.g., budget)
    if current_cost > budget:
        # Remove item with lowest expected_value
        idx_to_remove = selected_df['expected_value'].idxmin()
        selected_df = selected_df.drop(selected_df.index[idx_to_remove])
        current_cost = selected_df['cost'].sum()
        current_labor = selected_df['labor_hours'].sum()
        current_space = selected_df['space_units'].sum()
        current_risk = selected_df['risk_score'].mean()
        current_groups = set(selected_df['group'].tolist())
        current_total_value = selected_df['expected_value'].sum()
        current_count = len(selected_df)

    # Step 4.6: Ensure max_items_selected
    if len(selected_df) > max_items_selected:
        # Remove item with lowest expected_value
        idx_to_remove = selected_df['expected_value'].idxmin()
        selected_df = selected_df.drop(selected_df.index[idx_to_remove])
        current_cost = selected_df['cost'].sum()
        current_labor = selected_df['labor_hours'].sum()
        current_space = selected_df['space_units'].sum()
        current_risk = selected_df['risk_score'].mean()
        current_groups = set(selected_df['group'].tolist())
        current_total_value = selected_df['expected_value'].sum()
        current_count = len(selected_df)

    # 5. Generate Output Files
    os.makedirs('submission', exist_ok=True)

    # Prepare selection.csv
    # Ensure columns are correct
    output_df = selected_df[['item_id', 'selected']].copy()
    output_df['selected'] = output_df['selected'].astype(int)
    output_df.to_csv('submission/selection.csv', index=False)

    # Prepare report.md
    report_content = f"""# 设备采购组合方案报告

## 方案概述
- **选择的项目数量**: {len(selected_df)}
- **总预期价值**: {current_total_value}
- **总成本**: {current_cost}
- **总工时**: {current_labor}
- **总空间**: {current_space}
- **平均风险**: {current_risk:.2f}
- **覆盖组别**: {len(current_groups)} ({', '.join(sorted(current_groups))})

## 约束满足情况
- 预算约束 ({budget}): {'满足' if current_cost <= budget else '未满足'}
- 工时约束 ({labor_limit}): {'满足' if current_labor <= labor_limit else '未满足'}
- 空间约束 ({space_limit}): {'满足' if current_space <= space_limit else '未满足'}
- 平均风险约束 ({max_avg_risk}): {'满足' if current_risk <= max_avg_risk else '未满足'}
- 覆盖组别约束 ({min_groups_covered}): {'满足' if len(current_groups) >= min_groups_covered else '未满足'}
- 最大数量约束 ({max_items_selected}): {'满足' if len(selected_df) <= max_items_selected else '未满足'}

## 被选项目列表
"""
    for idx, row in selected_df.iterrows():
        report_content += f"- {row['item_id']}: 价值={row['expected_value']}, 成本={row['cost']}, 组别={row['group']}\n"
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == '__main__':
    main()
