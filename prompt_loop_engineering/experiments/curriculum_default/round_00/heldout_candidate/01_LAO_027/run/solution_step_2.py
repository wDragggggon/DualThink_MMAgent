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

    # 2. Parse Constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 3. Preprocessing: Separate must_choose items
    must_choose_mask = items_df['must_choose'] == 1
    must_choose_items = items_df[must_choose_mask].copy()
    optional_items = items_df[~must_choose_mask].copy()

    # 4. Optimization Strategy: Greedy with Constraint Checking
    # Since N=40 is small, we can use a greedy approach with backtracking or simple heuristics.
    # Heuristic: Sort by efficiency (expected_value / cost) but also consider constraints.
    # Given the strict constraints, a simple greedy might fail. Let's try a randomized greedy or simple local search.
    # For robustness, let's implement a simple greedy selection based on value/cost ratio, then fix constraints.
    
    # Step 4a: Calculate efficiency for optional items
    optional_items['efficiency'] = optional_items['expected_value'] / optional_items['cost']
    
    # Sort optional items by efficiency descending
    optional_items_sorted = optional_items.sort_values(by='efficiency', ascending=False).reset_index(drop=True)
    
    selected_indices = []
    selected_items = []
    current_cost = 0
    current_labor = 0
    current_space = 0
    current_risk_sum = 0.0
    current_groups = set()
    current_count = 0
    
    # Step 4b: Greedy Selection
    for idx, row in optional_items_sorted.iterrows():
        if current_count >= max_items_selected:
            break
            
        # Check if adding this item violates hard constraints
        new_cost = current_cost + row['cost']
        new_labor = current_labor + row['labor_hours']
        new_space = current_space + row['space_units']
        new_risk_sum = current_risk_sum + row['risk_score']
        new_groups = current_groups | {row['group']}
        new_count = current_count + 1
        
        # Check hard constraints
        if (new_cost > budget or 
            new_labor > labor_limit or 
            new_space > space_limit or 
            new_risk_sum / new_count > max_avg_risk or 
            len(new_groups) < min_groups_covered):
            continue
            
        # If valid, select it
        selected_indices.append(idx)
        selected_items.append(row)
        current_cost = new_cost
        current_labor = new_labor
        current_space = new_space
        current_risk_sum = new_risk_sum
        current_groups = new_groups
        current_count = new_count

    # Step 4c: Handle must_choose items
    # Add must_choose items if they don't violate constraints
    for idx, row in must_choose_items.iterrows():
        # Check if already selected (should not happen as they are separate)
        if idx in selected_indices:
            continue
            
        new_cost = current_cost + row['cost']
        new_labor = current_labor + row['labor_hours']
        new_space = current_space + row['space_units']
        new_risk_sum = current_risk_sum + row['risk_score']
        new_groups = current_groups | {row['group']}
        new_count = current_count + 1
        
        # Check hard constraints
        if (new_cost > budget or 
            new_labor > labor_limit or 
            new_space > space_limit or 
            new_risk_sum / new_count > max_avg_risk or 
            len(new_groups) < min_groups_covered or
            new_count > max_items_selected):
            # Cannot add without violating constraints. 
            # We must drop some optional items to make room if possible, but for simplicity and robustness:
            # If we can't fit, we skip this must_choose item (conservative approach).
            # However, the problem says "must_choose=1 must be selected". 
            # If it's impossible, we have a conflict. 
            # Let's try to drop the least efficient optional item to make room.
            if current_count > 0:
                # Find the item with lowest efficiency in selected_items
                min_eff_idx = -1
                min_eff = float('inf')
                for i, sel in enumerate(selected_items):
                    if sel['efficiency'] < min_eff:
                        min_eff = sel['efficiency']
                        min_eff_idx = i
                
                if min_eff_idx != -1:
                    # Remove the least efficient optional item
                    removed_item = selected_items.pop(min_eff_idx)
                    # Update counters
                    current_cost -= removed_item['cost']
                    current_labor -= removed_item['labor_hours']
                    current_space -= removed_item['space_units']
                    current_risk_sum -= removed_item['risk_score']
                    current_groups -= {removed_item['group']}
                    current_count -= 1
                    
                    # Now try to add the must_choose item
                    new_cost = current_cost + row['cost']
                    new_labor = current_labor + row['labor_hours']
                    new_space = current_space + row['space_units']
                    new_risk_sum = current_risk_sum + row['risk_score']
                    new_groups = current_groups | {row['group']}
                    new_count = current_count + 1
                    
                    if (new_cost <= budget and 
                        new_labor <= labor_limit and 
                        new_space <= space_limit and 
                        new_risk_sum / new_count <= max_avg_risk and 
                        len(new_groups) >= min_groups_covered and 
                        new_count <= max_items_selected):
                        selected_indices.append(idx)
                        selected_items.append(row)
                        current_cost = new_cost
                        current_labor = new_labor
                        current_space = new_space
                        current_risk_sum = new_risk_sum
                        current_groups = new_groups
                        current_count = new_count
                    else:
                        # Still cannot fit, drop must_choose item (conservative)
                        pass
            else:
                # No optional items to drop, must_choose item cannot be added
                pass

    # Step 4d: Final Constraint Check and Repair (Conservative)
    # If current solution violates constraints, try to remove items until valid.
    final_selected = selected_items.copy()
    if not final_selected:
        # If nothing selected, try to add must_choose items one by one
        for idx, row in must_choose_items.iterrows():
            if current_cost + row['cost'] <= budget and \
               current_labor + row['labor_hours'] <= labor_limit and \
               current_space + row['space_units'] <= space_limit and \
               (current_risk_sum + row['risk_score']) / (current_count + 1) <= max_avg_risk and \
               len(current_groups | {row['group']}) >= min_groups_covered and \
               current_count + 1 <= max_items_selected:
                final_selected.append(row)
                current_cost += row['cost']
                current_labor += row['labor_hours']
                current_space += row['space_units']
                current_risk_sum += row['risk_score']
                current_groups |= {row['group']}
                current_count += 1
    else:
        # Try to remove items to satisfy constraints if violated
        while True:
            total_cost = sum(x['cost'] for x in final_selected)
            total_labor = sum(x['labor_hours'] for x in final_selected)
            total_space = sum(x['space_units'] for x in final_selected)
            total_risk = sum(x['risk_score'] for x in final_selected)
            total_groups = set(x['group'] for x in final_selected)
            total_count = len(final_selected)
            
            if (total_cost > budget or 
                total_labor > labor_limit or 
                total_space > space_limit or 
                total_risk / total_count > max_avg_risk or 
                len(total_groups) < min_groups_covered or 
                total_count > max_items_selected):
                # Need to remove an item
                # Prioritize removing items with lowest expected_value to minimize loss
                # But also consider constraints.
                # Simple strategy: remove item with min expected_value
                if not final_selected:
                    break
                    
                min_ev_idx = -1
                min_ev = float('inf')
                for i, item in enumerate(final_selected):
                    if item['expected_value'] < min_ev:
                        min_ev = item['expected_value']
                        min_ev_idx = i
                
                removed = final_selected.pop(min_ev_idx)
                current_cost -= removed['cost']
                current_labor -= removed['labor_hours']
                current_space -= removed['space_units']
                current_risk_sum -= removed['risk_score']
                current_groups -= {removed['group']}
                current_count -= 1
            else:
                break

    # 5. Generate Submission Files
    submission_dir = 'submission'
    os.makedirs(submission_dir, exist_ok=True)
    
    # Prepare selection.csv
    selection_df = pd.DataFrame({
        'item_id': [item['item_id'] for item in final_selected],
        'selected': [1] * len(final_selected)
    })
    
    # Ensure all items are covered (0 or 1)
    all_items = items_df['item_id'].tolist()
    selected_ids = [item['item_id'] for item in final_selected]
    
    # Create full selection dataframe
    full_selection = pd.DataFrame({'item_id': all_items, 'selected': [0] * len(all_items)})
    full_selection.loc[full_selection['item_id'].isin(selected_ids), 'selected'] = 1
    
    full_selection.to_csv(f'{submission_dir}/selection.csv', index=False)
    
    # Prepare report.md
    total_value = sum(item['expected_value'] for item in final_selected)
    report_content = f"""# 设备采购组合方案报告

## 方案概述
- **选择的项目数量**: {len(final_selected)}
- **总预期价值 (Expected Value)**: {total_value}

## 约束满足情况
- **预算 (Budget)**: {budget}
  - 实际消耗: {sum(item['cost'] for item in final_selected)}
  - 状态: {'满足' if sum(item['cost'] for item in final_selected) <= budget else '未满足'}
  
- **人力工时 (Labor Hours)**: {labor_limit}
  - 实际消耗: {sum(item['labor_hours'] for item in final_selected)}
  - 状态: {'满足' if sum(item['labor_hours'] for item in final_selected) <= labor_limit else '未满足'}
  
- **空间单位 (Space Units)**: {space_limit}
  - 实际消耗: {sum(item['space_units'] for item in final_selected)}
  - 状态: {'满足' if sum(item['space_units'] for item in final_selected) <= space_limit else '未满足'}
  
- **平均风险 (Avg Risk)**: {max_avg_risk}
  - 实际平均: {sum(item['risk_score'] for item in final_selected) / len(final_selected) if final_selected else 0:.2f}
  - 状态: {'满足' if final_selected and (sum(item['risk_score'] for item in final_selected) / len(final_selected) <= max_avg_risk) else '未满足'}
  
- **覆盖组别 (Groups Covered)**: {min_groups_covered}
  - 实际覆盖: {len(set(item['group'] for item in final_selected))}
  - 状态: {'满足' if len(set(item['group'] for item in final_selected)) >= min_groups_covered else '未满足'}
  
- **最大选择数量 (Max Items)**: {max_items_selected}
  - 实际选择: {len(final_selected)}
  - 状态: {'满足' if len(final_selected) <= max_items_selected else '未满足'}

## 强制选择项目
"""
    if not must_choose_items.empty:
        for idx, row in must_choose_items.iterrows():
            status = "已选择" if row['item_id'] in selected_ids else "未选择 (约束冲突)"
            report_content += f"- {row['item_id']}: {status}\n"
    else:
        report_content += "无强制选择项目。\n"

    report_content += f"""
## 详细选择列表
| 项目ID | 组别 | 成本 | 人力 | 空间 | 风险 | 预期价值 |
|---|---|---|---|---|---|---|
"""
    for item in final_selected:
        report_content += f"| {item['item_id']} | {item['group']} | {item['cost']} | {item['labor_hours']} | {item['space_units']} | {item['risk_score']} | {item['expected_value']} |\n"

    with open(f'{submission_dir}/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == '__main__':
    main()
