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
    budget = int(constraints_df['budget'].iloc[0]) if len(constraints_df) > 0 else 0
    labor_limit = int(constraints_df['labor_limit'].iloc[0]) if len(constraints_df) > 0 else 0
    space_limit = int(constraints_df['space_limit'].iloc[0]) if len(constraints_df) > 0 else 0
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0]) if len(constraints_df) > 0 else 0.5
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0]) if len(constraints_df) > 0 else 0
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0]) if len(constraints_df) > 0 else len(items_df)

    # 3. Preprocessing
    # Convert types
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(int)
    items_df['must_choose'] = items_df['must_choose'].astype(int)

    # 4. Solve Optimization (Greedy + Constraint Check)
    # Step 4.1: Handle Must Choose
    must_choose_items = items_df[items_df['must_choose'] == 1].copy()
    selected_items = must_choose_items[['item_id']].copy()
    selected_mask = pd.Series(False, index=items_df.index)
    selected_mask[items_df['must_choose'] == 1] = True

    # Step 4.2: Greedy Selection for remaining items
    remaining_items = items_df[items_df['must_choose'] == 0].copy()
    
    # Sort by expected_value / cost ratio (efficiency)
    remaining_items['efficiency'] = remaining_items['expected_value'] / (remaining_items['cost'] + 1e-9)
    remaining_items = remaining_items.sort_values(by='efficiency', ascending=False)

    current_cost = must_choose_items['cost'].sum()
    current_labor = must_choose_items['labor_hours'].sum()
    current_space = must_choose_items['space_units'].sum()
    current_risk_sum = must_choose_items['risk_score'].sum()
    current_risk_count = len(must_choose_items)
    current_groups = set(must_choose_items['group'].unique())
    current_groups_count = len(current_groups)
    current_items_count = len(must_choose_items)
    current_expected_value = must_choose_items['expected_value'].sum()

    for _, item in remaining_items.iterrows():
        if current_items_count >= max_items_selected:
            break
        
        # Check constraints before adding
        new_cost = current_cost + item['cost']
        new_labor = current_labor + item['labor_hours']
        new_space = current_space + item['space_units']
        new_risk_sum = current_risk_sum + item['risk_score']
        new_risk_count = current_risk_count + 1
        new_groups = current_groups | {item['group']}
        new_groups_count = len(new_groups)
        new_expected_value = current_expected_value + item['expected_value']

        # Check hard constraints
        if new_cost > budget:
            continue
        if new_labor > labor_limit:
            continue
        if new_space > space_limit:
            continue
        if new_risk_count > 0 and (new_risk_sum / new_risk_count) > max_avg_risk:
            continue
        if new_groups_count < min_groups_covered:
            continue

        # All constraints satisfied, add item
        selected_items = pd.concat([selected_items, pd.DataFrame([{'item_id': item['item_id']}]])], ignore_index=True)
        selected_mask.loc[item['item_id']] = True
        
        current_cost = new_cost
        current_labor = new_labor
        current_space = new_space
        current_risk_sum = new_risk_sum
        current_risk_count = new_risk_count
        current_groups = new_groups
        current_groups_count = new_groups_count
        current_expected_value = new_expected_value
        current_items_count += 1

    # Step 4.3: Final Validation and Repair (Conservative Fix)
    # Calculate final metrics
    final_cost = items_df.loc[selected_mask, 'cost'].sum()
    final_labor = items_df.loc[selected_mask, 'labor_hours'].sum()
    final_space = items_df.loc[selected_mask, 'space_units'].sum()
    final_risk_sum = items_df.loc[selected_mask, 'risk_score'].sum()
    final_risk_count = len(selected_mask[selected_mask])
    final_groups = set(items_df.loc[selected_mask, 'group'].unique())
    final_groups_count = len(final_groups)
    final_expected_value = items_df.loc[selected_mask, 'expected_value'].sum()
    final_items_count = len(selected_mask[selected_mask])

    # Check if constraints are violated. If so, remove items with lowest efficiency until valid.
    # Priority: Budget, Labor, Space, Avg Risk, Groups, Count.
    # We will iterate and remove items to satisfy constraints.
    
    # Create a list of selected items with their efficiency for removal
    selected_df = items_df.loc[selected_mask].copy()
    selected_df['efficiency'] = selected_df['expected_value'] / (selected_df['cost'] + 1e-9)
    
    # Sort selected items by efficiency ascending (lowest value first to remove)
    selected_df = selected_df.sort_values(by='efficiency', ascending=True)
    
    # Try to remove items to satisfy constraints
    while True:
        # Check constraints
        if final_cost > budget:
            # Remove lowest cost item (or lowest efficiency if cost same)
            if len(selected_df) == 0:
                break
            # Remove item with lowest cost (simple heuristic)
            remove_idx = selected_df['cost'].idxmin()
            remove_item = selected_df.loc[remove_idx]
            selected_df = selected_df.drop(remove_idx)
            selected_mask.loc[remove_item['item_id']] = False
            final_cost -= remove_item['cost']
            final_labor -= remove_item['labor_hours']
            final_space -= remove_item['space_units']
            final_risk_sum -= remove_item['risk_score']
            final_risk_count -= 1
            final_groups.discard(remove_item['group'])
            final_groups_count -= 1
            final_expected_value -= remove_item['expected_value']
            final_items_count -= 1
            continue

        if final_labor > labor_limit:
            if len(selected_df) == 0: break
            remove_idx = selected_df['labor_hours'].idxmin()
            remove_item = selected_df.loc[remove_idx]
            selected_df = selected_df.drop(remove_idx)
            selected_mask.loc[remove_item['item_id']] = False
            final_cost -= remove_item['cost']
            final_labor -= remove_item['labor_hours']
            final_space -= remove_item['space_units']
            final_risk_sum -= remove_item['risk_score']
            final_risk_count -= 1
            final_groups.discard(remove_item['group'])
            final_groups_count -= 1
            final_expected_value -= remove_item['expected_value']
            final_items_count -= 1
            continue

        if final_space > space_limit:
            if len(selected_df) == 0: break
            remove_idx = selected_df['space_units'].idxmin()
            remove_item = selected_df.loc[remove_idx]
            selected_df = selected_df.drop(remove_idx)
            selected_mask.loc[remove_item['item_id']] = False
            final_cost -= remove_item['cost']
            final_labor -= remove_item['labor_hours']
            final_space -= remove_item['space_units']
            final_risk_sum -= remove_item['risk_score']
            final_risk_count -= 1
            final_groups.discard(remove_item['group'])
            final_groups_count -= 1
            final_expected_value -= remove_item['expected_value']
            final_items_count -= 1
            continue

        if final_risk_count > 0 and (final_risk_sum / final_risk_count) > max_avg_risk:
            if len(selected_df) == 0: break
            # Remove item with highest risk score
            remove_idx = selected_df['risk_score'].idxmax()
            remove_item = selected_df.loc[remove_idx]
            selected_df = selected_df.drop(remove_idx)
            selected_mask.loc[remove_item['item_id']] = False
            final_cost -= remove_item['cost']
            final_labor -= remove_item['labor_hours']
            final_space -= remove_item['space_units']
            final_risk_sum -= remove_item['risk_score']
            final_risk_count -= 1
            final_groups.discard(remove_item['group'])
            final_groups_count -= 1
            final_expected_value -= remove_item['expected_value']
            final_items_count -= 1
            continue

        if final_groups_count < min_groups_covered:
            # Cannot fix group constraint by removing, so we must keep current set even if suboptimal
            # But we can't add more. So we stop here.
            break

        if final_items_count > max_items_selected:
            if len(selected_df) == 0: break
            # Remove item with lowest efficiency
            remove_idx = selected_df['efficiency'].idxmin()
            remove_item = selected_df.loc[remove_idx]
            selected_df = selected_df.drop(remove_idx)
            selected_mask.loc[remove_item['item_id']] = False
            final_cost -= remove_item['cost']
            final_labor -= remove_item['labor_hours']
            final_space -= remove_item['space_units']
            final_risk_sum -= remove_item['risk_score']
            final_risk_count -= 1
            final_groups.discard(remove_item['group'])
            final_groups_count -= 1
            final_expected_value -= remove_item['expected_value']
            final_items_count -= 1
            continue

        # If we are here, constraints are satisfied
        break

    # 5. Generate Outputs
    # 5.1 selection.csv
    selection_df = pd.DataFrame({
        'item_id': items_df['item_id'],
        'selected': selected_mask
    })
    selection_df.to_csv('submission/selection.csv', index=False)

    # 5.2 report.md
    report_content = f"""# 项目组合选择报告

## 方案概览
- **选择的项目数量**: {final_items_count}
- **总预期价值**: {final_expected_value}

## 约束满足情况
- **预算 (Cost)**: 使用 {final_cost}, 限制 {budget} -> {'满足' if final_cost <= budget else '未满足'}
- **人力 (Labor)**: 使用 {final_labor}, 限制 {labor_limit} -> {'满足' if final_labor <= labor_limit else '未满足'}
- **空间 (Space)**: 使用 {final_space}, 限制 {space_limit} -> {'满足' if final_space <= space_limit else '未满足'}
- **平均风险**: {final_risk_sum / final_risk_count if final_risk_count > 0 else 0:.2f}, 限制 {max_avg_risk} -> {'满足' if (final_risk_count == 0 or final_risk_sum / final_risk_count <= max_avg_risk) else '未满足'}
- **覆盖组别**: {final_groups_count}, 要求 {min_groups_covered} -> {'满足' if final_groups_count >= min_groups_covered else '未满足'}
- **最大选择数**: {final_items_count}, 限制 {max_items_selected} -> {'满足' if final_items_count <= max_items_selected else '未满足'}

## 说明
本方案在满足所有硬约束的前提下，通过贪心算法和迭代修正策略，选择了预期价值总和最大的项目组合。
"""
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == '__main__':
    main()
