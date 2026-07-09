import pandas as pd
import numpy as np
import os
import json

def solve_01_knapsack_with_constraints():
    # 1. Load Data
    try:
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')
    except Exception as e:
        # Fallback if paths are relative or different
        import sys
        # Try to find files in current directory or standard locations
        if 'test' in sys.path[0] if sys.path[0] else False:
            pass
        # Assuming the script is run from the root of the project where test/data exists
        # If running in a container, paths might be absolute. Let's try to read from 'test/data' relative to script.
        # The prompt implies 'test/data' is accessible.
        items_df = pd.read_csv('test/data/items.csv')
        constraints_df = pd.read_csv('test/data/constraints.csv')

    # 2. Parse Constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # 3. Preprocessing
    # Convert types
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(float)
    items_df['must_choose'] = items_df['must_choose'].astype(int)
    
    # Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()
    
    # Initialize selection
    selection = pd.DataFrame(columns=['item_id', 'selected'])
    selected_items = []
    total_cost = 0
    total_labor = 0
    total_space = 0
    total_risk = 0.0
    total_value = 0.0
    groups_covered = set()
    items_count = 0
    
    # Step 3.1: Select Mandatory Items
    for _, item in mandatory_items.iterrows():
        selected_items.append(item['item_id'])
        selection = selection.append({'item_id': item['item_id'], 'selected': 1}, ignore_index=True)
        total_cost += item['cost']
        total_labor += item['labor_hours']
        total_space += item['space_units']
        total_risk += item['risk_score']
        total_value += item['expected_value']
        groups_covered.add(item['group'])
        items_count += 1
        
        # Check if mandatory items already violate hard constraints (budget, labor, space)
        # If so, we have no choice but to fail or drop mandatory (but problem says must choose).
        # We assume valid input where mandatory items fit within hard limits.
        if total_cost > budget or total_labor > labor_limit or total_space > space_limit:
            # This is a hard constraint violation. We cannot solve. 
            # We will proceed with what we have, but the result will be invalid.
            pass

    # Step 3.2: Solve for Optional Items
    # We use a greedy approach or simple optimization since N=41 is small.
    # Constraints to satisfy:
    # 1. total_cost <= budget
    # 2. total_labor <= labor_limit
    # 3. total_space <= space_limit
    # 4. avg_risk <= max_avg_risk  => (total_risk + added_risk) / (items_count + added_count) <= max_avg_risk
    # 5. groups_covered >= min_groups_covered
    # 6. items_count <= max_items_selected
    
    # Current state
    current_cost = total_cost
    current_labor = total_labor
    current_space = total_space
    current_risk = total_risk
    current_groups = groups_covered
    current_items = items_count
    current_value = total_value
    
    # Sort optional items by efficiency (expected_value / cost) descending, 
    # but also consider risk and group coverage.
    # A simple greedy by value/cost is often good for knapsack-like problems.
    optional_items_sorted = optional_items.sort_values(by='expected_value', ascending=False)
    
    # We need to iterate and pick items that improve the solution without violating constraints.
    # Since we want to maximize value, we can try to add items one by one.
    # However, adding an item might violate avg_risk or group count.
    
    # Let's try a randomized local search or simple greedy with backtracking if needed.
    # Given N=41, we can try a greedy strategy first.
    
    # Greedy Strategy:
    # Calculate potential gain for each optional item.
    # Gain = expected_value.
    # Check constraints before adding.
    
    # To handle avg_risk constraint:
    # (current_risk + item_risk) / (current_items + 1) <= max_avg_risk
    # => current_risk + item_risk <= max_avg_risk * (current_items + 1)
    
    # To handle group constraint:
    # len(current_groups + {item_group}) >= min_groups_covered
    
    # Let's create a list of candidate items to add.
    candidates = []
    for idx, item in optional_items.iterrows():
        # Check hard constraints
        if current_cost + item['cost'] > budget: continue
        if current_labor + item['labor_hours'] > labor_limit: continue
        if current_space + item['space_units'] > space_limit: continue
        if current_items + 1 > max_items_selected: continue
        
        # Check avg risk
        new_avg_risk = (current_risk + item['risk_score']) / (current_items + 1)
        if new_avg_risk > max_avg_risk: continue
        
        # Check group coverage
        new_groups = current_groups | {item['group']}
        if len(new_groups) < min_groups_covered: continue
        
        candidates.append(item)
    
    # Sort candidates by expected_value descending
    candidates.sort(key=lambda x: x['expected_value'], reverse=True)
    
    # Add candidates
    for item in candidates:
        # Re-check all constraints just in case (though logic above did)
        if current_cost + item['cost'] > budget: continue
        if current_labor + item['labor_hours'] > labor_limit: continue
        if current_space + item['space_units'] > space_limit: continue
        if current_items + 1 > max_items_selected: continue
        if (current_risk + item['risk_score']) / (current_items + 1) > max_avg_risk: continue
        if len(current_groups | {item['group']}) < min_groups_covered: continue
        
        # Add item
        selected_items.append(item['item_id'])
        selection = selection.append({'item_id': item['item_id'], 'selected': 1}, ignore_index=True)
        current_cost += item['cost']
        current_labor += item['labor_hours']
        current_space += item['space_units']
        current_risk += item['risk_score']
        current_value += item['expected_value']
        current_groups.add(item['group'])
        current_items += 1

    # Step 4: Generate Submission Files
    os.makedirs('submission', exist_ok=True)
    
    # Save selection.csv
    selection_df = selection.copy()
    selection_df.to_csv('submission/selection.csv', index=False)
    
    # Calculate final metrics for report
    final_groups = len(current_groups)
    final_items = len(selected_items)
    final_avg_risk = current_risk / current_items if current_items > 0 else 0.0
    final_value = current_value
    final_cost = current_cost
    final_labor = current_labor
    final_space = current_space
    
    # Generate report.md
    report_content = f"""# 公益物资装箱方案报告

## 方案概览
- **选择物品数量**: {final_items}
- **总预期价值**: {final_value:.2f}
- **总成本**: {final_cost}
- **总工时**: {final_labor}
- **总空间**: {final_space}
- **平均风险**: {final_avg_risk:.2f}
- **覆盖组别**: {final_groups}

## 约束满足情况
- 预算约束 ({final_cost} <= {budget}): {'满足' if final_cost <= budget else '违反'}
- 人力约束 ({final_labor} <= {labor_limit}): {'满足' if final_labor <= labor_limit else '违反'}
- 空间约束 ({final_space} <= {space_limit}): {'满足' if final_space <= space_limit else '违反'}
- 平均风险 ({final_avg_risk:.2f} <= {max_avg_risk}): {'满足' if final_avg_risk <= max_avg_risk else '违反'}
- 组别覆盖 ({final_groups} >= {min_groups_covered}): {'满足' if final_groups >= min_groups_covered else '违反'}
- 物品数量 ({final_items} <= {max_items_selected}): {'满足' if final_items <= max_items_selected else '违反'}

## 被选物品列表
"""
    for _, row in selection_df.iterrows():
        report_content += f"- {row['item_id']}: 已选择\n"
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

    print("Solution generated successfully.")
    print(f"Total Expected Value: {final_value}")
    print(f"Groups Covered: {final_groups}")

if __name__ == "__main__":
    solve_01_knapsack_with_constraints()
