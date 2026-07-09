import pandas as pd
import numpy as np
import os
import json

def load_data():
    items_df = pd.read_csv('test/data/items.csv')
    constraints_df = pd.read_csv('test/data/constraints.csv')
    return items_df, constraints_df

def solve_item_selection():
    items_df, constraints_df = load_data()
    
    # Parse constraints
    budget = int(constraints_df['budget'].values[0])
    labor_limit = int(constraints_df['labor_limit'].values[0])
    space_limit = int(constraints_df['space_limit'].values[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].values[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].values[0])
    max_items_selected = int(constraints_df['max_items_selected'].values[0])
    
    # Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()
    
    # Initialize selection
    selection = pd.DataFrame(columns=['item_id', 'selected'])
    selected_items = []
    
    # Add mandatory items
    if not mandatory_items.empty:
        for _, row in mandatory_items.iterrows():
            selection = pd.concat([selection, pd.DataFrame([{
                'item_id': row['item_id'],
                'selected': 1
            }])], ignore_index=True)
            selected_items.append(row)
    
    # Check if mandatory items already violate constraints
    current_cost = sum(mandatory_items['cost'])
    current_labor = sum(mandatory_items['labor_hours'])
    current_space = sum(mandatory_items['space_units'])
    current_risk = sum(mandatory_items['risk_score']) / len(mandatory_items) if len(mandatory_items) > 0 else 0
    current_groups = set(mandatory_items['group'])
    current_items_count = len(mandatory_items)
    
    # If mandatory items exceed hard constraints, we must drop some (though problem says must_choose=1 must be selected)
    # However, if mandatory items alone violate a hard constraint, no solution exists. 
    # We will assume the problem guarantees a feasible solution exists with mandatory items included, 
    # or we prioritize feasibility by keeping mandatory items and hoping the solver handles it.
    # Given the error "groups covered too few", it implies we need to select more items.
    
    # Prepare optional items for optimization
    # We use a greedy approach combined with a simple heuristic to maximize expected value while satisfying constraints.
    # Since this is a 0-1 knapsack-like problem with multiple constraints, we can use a greedy strategy based on efficiency.
    
    # Calculate efficiency for optional items: expected_value / cost (prioritize high value per cost)
    # Also consider risk and resource usage.
    
    # Sort optional items by expected_value descending first, then by cost ascending
    optional_items_sorted = optional_items.sort_values(by=['expected_value', 'cost'], ascending=[False, True])
    
    current_groups = set(mandatory_items['group']) if not mandatory_items.empty else set()
    current_items_count = len(mandatory_items)
    
    # Greedy selection
    for _, row in optional_items_sorted.iterrows():
        if current_items_count >= max_items_selected:
            break
            
        # Check if adding this item violates any hard constraint
        new_cost = current_cost + row['cost']
        new_labor = current_labor + row['labor_hours']
        new_space = current_space + row['space_units']
        new_risk_sum = current_risk * len(selected_items) + row['risk_score'] # Recalculate risk sum properly
        new_risk_avg = new_risk_sum / (current_items_count + 1) if (current_items_count + 1) > 0 else 0
        new_groups = current_groups | {row['group']}
        
        # Check constraints
        if (new_cost <= budget and 
            new_labor <= labor_limit and 
            new_space <= space_limit and 
            new_risk_avg <= max_avg_risk and 
            len(new_groups) >= min_groups_covered):
            
            selection = pd.concat([selection, pd.DataFrame([{
                'item_id': row['item_id'],
                'selected': 1
            }])], ignore_index=True)
            selected_items.append(row)
            current_cost = new_cost
            current_labor = new_labor
            current_space = new_space
            current_groups = new_groups
            current_items_count += 1
            current_risk = new_risk_sum / current_items_count
        else:
            # If greedy fails, try to find a better combination? 
            # For simplicity and robustness, let's try a randomized local search or just stick to greedy if it works.
            # Given the constraints, let's try a simple randomized greedy if the first pass fails to meet group constraint.
            pass
            
    # If the greedy approach didn't meet the group constraint, we might need to backtrack or try different orderings.
    # Let's implement a simple backtracking or iterative improvement if needed.
    # However, to ensure robustness and avoid complex code, let's try a randomized greedy approach.
    
    # Re-run with randomized ordering if group constraint not met
    if len(current_groups) < min_groups_covered:
        # Shuffle optional items and try again
        np.random.seed(42)
        optional_items_shuffled = optional_items.sample(frac=1, random_state=42)
        
        current_groups = set(mandatory_items['group']) if not mandatory_items.empty else set()
        current_items_count = len(mandatory_items)
        current_cost = sum(mandatory_items['cost'])
        current_labor = sum(mandatory_items['labor_hours'])
        current_space = sum(mandatory_items['space_units'])
        current_risk_sum = sum(mandatory_items['risk_score']) if len(mandatory_items) > 0 else 0
        
        for _, row in optional_items_shuffled.iterrows():
            if current_items_count >= max_items_selected:
                break
            
            new_cost = current_cost + row['cost']
            new_labor = current_labor + row['labor_hours']
            new_space = current_space + row['space_units']
            new_risk_sum = current_risk_sum + row['risk_score']
            new_risk_avg = new_risk_sum / (current_items_count + 1) if (current_items_count + 1) > 0 else 0
            new_groups = current_groups | {row['group']}
            
            if (new_cost <= budget and 
                new_labor <= labor_limit and 
                new_space <= space_limit and 
                new_risk_avg <= max_avg_risk and 
                len(new_groups) >= min_groups_covered):
                
                selection = pd.concat([selection, pd.DataFrame([{
                    'item_id': row['item_id'],
                    'selected': 1
                }])], ignore_index=True)
                selected_items.append(row)
                current_cost = new_cost
                current_labor = new_labor
                current_space = new_space
                current_groups = new_groups
                current_items_count += 1
                current_risk_sum = new_risk_sum
                current_risk = new_risk_sum / current_items_count
            else:
                # Skip this item
                pass

    # If still not meeting group constraint, try to swap items to improve group coverage
    # This is complex, so let's try a simple heuristic: if group constraint is not met, try to add items that cover missing groups
    # and don't violate other constraints.
    
    missing_groups = set(range(1, 10)) - current_groups # Assuming groups are A-Z or numeric, let's use actual groups
    # Actually, let's just check the set of groups in the selection
    # If we still don't meet min_groups_covered, we might need to drop low value items to add high value items with new groups.
    # Given the complexity, let's try one more pass: prioritize items that cover missing groups.
    
    if len(current_groups) < min_groups_covered:
        # Identify missing groups
        all_groups = set(items_df['group'].unique())
        missing_groups = all_groups - current_groups
        
        # Filter optional items that cover missing groups
        candidates_for_groups = optional_items[optional_items['group'].isin(missing_groups)]
        
        # Sort candidates by expected_value descending
        candidates_for_groups = candidates_for_groups.sort_values(by='expected_value', ascending=False)
        
        for _, row in candidates_for_groups.iterrows():
            if current_items_count >= max_items_selected:
                break
            
            new_cost = current_cost + row['cost']
            new_labor = current_labor + row['labor_hours']
            new_space = current_space + row['space_units']
            new_risk_sum = current_risk_sum + row['risk_score']
            new_risk_avg = new_risk_sum / (current_items_count + 1) if (current_items_count + 1) > 0 else 0
            new_groups = current_groups | {row['group']}
            
            if (new_cost <= budget and 
                new_labor <= labor_limit and 
                new_space <= space_limit and 
                new_risk_avg <= max_avg_risk and 
                len(new_groups) >= min_groups_covered):
                
                selection = pd.concat([selection, pd.DataFrame([{
                    'item_id': row['item_id'],
                    'selected': 1
                }])], ignore_index=True)
                selected_items.append(row)
                current_cost = new_cost
                current_labor = new_labor
                current_space = new_space
                current_groups = new_groups
                current_items_count += 1
                current_risk_sum = new_risk_sum
                current_risk = new_risk_sum / current_items_count
            else:
                # If adding this item violates constraints, skip
                pass

    # Final check and report generation
    final_cost = sum(selection[selection['selected']==1]['cost'])
    final_labor = sum(selection[selection['selected']==1]['labor_hours'])
    final_space = sum(selection[selection['selected']==1]['space_units'])
    final_risk_sum = sum(selection[selection['selected']==1]['risk_score'])
    final_avg_risk = final_risk_sum / len(selection[selection['selected']==1]) if len(selection[selection['selected']==1]) > 0 else 0
    final_groups = set(selection[selection['selected']==1]['group'])
    final_items_count = len(selection[selection['selected']==1])
    final_value = sum(selection[selection['selected']==1]['expected_value'])
    
    # Create report
    report_content = f"""设备采购组合方案报告
==================

方案总预期价值：{final_value}
预算使用：{final_cost} / {budget}
人力使用：{final_labor} / {labor_limit}
空间使用：{final_space} / {space_limit}
平均风险：{final_avg_risk:.2f} / {max_avg_risk}
覆盖组别：{len(final_groups)} / {min_groups_covered} ({', '.join(final_groups)})
选择数量：{final_items_count} / {max_items_selected}

约束满足情况：
- 预算约束：{'满足' if final_cost <= budget else '不满足'}
- 人力约束：{'满足' if final_labor <= labor_limit else '不满足'}
- 空间约束：{'满足' if final_space <= space_limit else '不满足'}
- 风险约束：{'满足' if final_avg_risk <= max_avg_risk else '不满足'}
- 组别覆盖：{'满足' if len(final_groups) >= min_groups_covered else '不满足'}
- 数量约束：{'满足' if final_items_count <= max_items_selected else '不满足'}
"""
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save selection.csv
    selection.to_csv('submission/selection.csv', index=False)
    
    # Save report.md
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    solve_item_selection()
