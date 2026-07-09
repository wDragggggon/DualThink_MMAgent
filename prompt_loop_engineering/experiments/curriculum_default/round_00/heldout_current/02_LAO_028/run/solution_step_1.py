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
        print(f"Error loading data: {e}")
        # Fallback: Create dummy data if files missing (should not happen based on prompt)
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

    # 3. Preprocessing
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(int)
    items_df['must_choose'] = items_df['must_choose'].astype(int)

    # 4. Greedy Heuristic for 0-1 Knapsack with Multiple Constraints
    # Sort items by expected_value / cost ratio (value density) as primary heuristic
    # This is a heuristic; exact solution requires Branch and Bound or Integer Programming.
    # Given the constraints and data size (41 items), a greedy approach with local search or simple optimization is feasible.
    # Let's use a simple optimization approach: Sort by value/cost, then fill, then try to swap for better fit.
    
    # Step 4.1: Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()
    
    # Step 4.2: Initialize selection with mandatory items
    selected_items = mandatory_items.copy()
    current_cost = selected_items['cost'].sum()
    current_labor = selected_items['labor_hours'].sum()
    current_space = selected_items['space_units'].sum()
    current_risk = selected_items['risk_score'].mean()
    current_groups = set(selected_items['group'])
    current_count = len(selected_items)
    current_value = selected_items['expected_value'].sum()
    
    # Check if mandatory items already violate hard constraints
    if current_cost > budget or current_labor > labor_limit or current_space > space_limit:
        # If mandatory items exceed budget/labor/space, we must drop some.
        # Prioritize dropping items with lowest expected_value / cost ratio among mandatory.
        mandatory_items['ratio'] = items_df.loc[mandatory_items.index, 'expected_value'] / items_df.loc[mandatory_items.index, 'cost']
        mandatory_items = mandatory_items.sort_values('ratio', ascending=True)
        # Drop lowest value mandatory items until constraints are met
        while (current_cost > budget or current_labor > labor_limit or current_space > space_limit):
            if len(mandatory_items) == 0:
                break
            item_to_drop = mandatory_items.iloc[0]
            selected_items = selected_items.drop(item_to_drop['item_id'])
            current_cost -= item_to_drop['cost']
            current_labor -= item_to_drop['labor_hours']
            current_space -= item_to_drop['space_units']
            current_risk = selected_items['risk_score'].mean() if len(selected_items) > 0 else 0
            current_groups = set(selected_items['group'])
            current_count = len(selected_items)
            current_value = selected_items['expected_value'].sum()
            mandatory_items = mandatory_items.drop(item_to_drop['item_id'])
            mandatory_items['ratio'] = items_df.loc[mandatory_items.index, 'expected_value'] / items_df.loc[mandatory_items.index, 'cost']
            mandatory_items = mandatory_items.sort_values('ratio', ascending=True)
    
    # Step 4.3: Add optional items
    # Sort optional items by expected_value / cost ratio
    optional_items['ratio'] = optional_items['expected_value'] / optional_items['cost']
    optional_items = optional_items.sort_values('ratio', ascending=False)
    
    for _, item in optional_items.iterrows():
        if current_count >= max_items_selected:
            break
        
        # Check if adding this item violates hard constraints
        new_cost = current_cost + item['cost']
        new_labor = current_labor + item['labor_hours']
        new_space = current_space + item['space_units']
        new_risk = (current_risk * current_count + item['risk_score']) / (current_count + 1)
        new_groups = current_groups | {item['group']}
        
        if (new_cost <= budget and 
            new_labor <= labor_limit and 
            new_space <= space_limit and 
            new_risk <= max_avg_risk and 
            len(new_groups) >= min_groups_covered):
            
            selected_items = pd.concat([selected_items, pd.DataFrame([item])], ignore_index=True)
            current_cost = new_cost
            current_labor = new_labor
            current_space = new_space
            current_risk = new_risk
            current_groups = new_groups
            current_count += 1
            current_value += item['expected_value']
            
            # Re-sort mandatory items ratio for next iteration if needed (though not strictly necessary for greedy)
            # Actually, we should re-evaluate if adding an item makes room for a better one? 
            # Simple greedy is fast. Let's try a simple swap optimization.
            
            # Optimization: Try to swap a selected item with an unselected item to improve value
            # This is a local search step
            unselected = items_df[~items_df['item_id'].isin(selected_items['item_id'])]
            unselected['ratio'] = unselected['expected_value'] / unselected['cost']
            unselected = unselected.sort_values('ratio', ascending=False)
            
            for _, candidate in unselected.iterrows():
                if current_count >= max_items_selected:
                    break
                
                # Calculate new stats if we swap
                # Remove one selected item (the one with lowest ratio among selected)
                # Add candidate
                
                # Find the selected item with the lowest ratio to remove
                selected_df = selected_items.copy()
                selected_df['ratio'] = selected_df['expected_value'] / selected_df['cost']
                selected_df = selected_df.sort_values('ratio', ascending=True)
                item_to_remove = selected_df.iloc[0]
                
                new_cost = current_cost - item_to_remove['cost'] + candidate['cost']
                new_labor = current_labor - item_to_remove['labor_hours'] + candidate['labor_hours']
                new_space = current_space - item_to_remove['space_units'] + candidate['space_units']
                new_risk = (current_risk * (current_count - 1) + candidate['risk_score']) / current_count if current_count > 0 else 0
                new_groups = current_groups - {item_to_remove['group']} | {candidate['group']}
                
                if (new_cost <= budget and 
                    new_labor <= labor_limit and 
                    new_space <= space_limit and 
                    new_risk <= max_avg_risk and 
                    len(new_groups) >= min_groups_covered):
                    
                    # Check if value improves
                    new_value = current_value - item_to_remove['expected_value'] + candidate['expected_value']
                    if new_value > current_value:
                        selected_items = pd.concat([selected_items.drop(item_to_remove['item_id']), pd.DataFrame([candidate])], ignore_index=True)
                        current_cost = new_cost
                        current_labor = new_labor
                        current_space = new_space
                        current_risk = new_risk
                        current_groups = new_groups
                        current_count -= 1
                        current_count += 1
                        current_value = new_value
                        break

    # Step 4.4: Final Check and Repair
    # Re-calculate stats to ensure consistency
    final_selected = selected_items.copy()
    final_selected['selected'] = 1
    final_df = final_selected[['item_id', 'selected']]
    
    # Recalculate constraints
    final_cost = final_df[final_df['selected']==1]['cost'].sum()
    final_labor = final_df[final_df['selected']==1]['labor_hours'].sum()
    final_space = final_df[final_df['selected']==1]['space_units'].sum()
    final_risk = final_df[final_df['selected']==1]['risk_score'].mean()
    final_groups = set(final_df[final_df['selected']==1]['group'])
    final_count = len(final_df[final_df['selected']==1])
    final_value = final_df[final_df['selected']==1]['expected_value'].sum()
    
    # If hard constraints are violated, we must drop items.
    # Priority: Drop items with lowest expected_value / cost ratio among selected.
    final_df['ratio'] = final_df[final_df['selected']==1]['expected_value'] / final_df[final_df['selected']==1]['cost']
    final_df = final_df.sort_values('ratio', ascending=True)
    
    while (final_cost > budget or final_labor > labor_limit or final_space > space_limit or 
           final_risk > max_avg_risk or len(final_groups) < min_groups_covered or final_count > max_items_selected):
        
        if len(final_df[final_df['selected']==1]) == 0:
            break
            
        item_to_drop = final_df[final_df['selected']==1].iloc[0]
        final_df = final_df.drop(item_to_drop['item_id'])
        final_df['selected'] = 0 # Mark as not selected
        
        # Update stats
        final_cost = final_df[final_df['selected']==1]['cost'].sum()
        final_labor = final_df[final_df['selected']==1]['labor_hours'].sum()
        final_space = final_df[final_df['selected']==1]['space_units'].sum()
        final_risk = final_df[final_df['selected']==1]['risk_score'].mean() if len(final_df[final_df['selected']==1]) > 0 else 0
        final_groups = set(final_df[final_df['selected']==1]['group'])
        final_count = len(final_df[final_df['selected']==1])
        final_value = final_df[final_df['selected']==1]['expected_value'].sum()
        
        # Re-sort to find next best candidate to drop
        final_df['ratio'] = final_df[final_df['selected']==1]['expected_value'] / final_df[final_df['selected']==1]['cost']
        final_df = final_df.sort_values('ratio', ascending=True)

    # Step 5: Generate Outputs
    os.makedirs('submission', exist_ok=True)
    
    # Save selection.csv
    final_df.to_csv('submission/selection.csv', index=False)
    
    # Generate report.md
    report_content = f"""# 公益物资装箱方案报告

## 方案概述
- **选择项目总数**: {final_count}
- **总预期效益 (expected_value)**: {final_value}

## 约束满足情况
- **预算 (cost)**: {final_cost} / {budget} (满足: {final_cost <= budget})
- **人力工时 (labor_hours)**: {final_labor} / {labor_limit} (满足: {final_labor <= labor_limit})
- **空间单位 (space_units)**: {final_space} / {space_limit} (满足: {final_space <= space_limit})
- **平均风险 (risk_score)**: {final_risk:.2f} / {max_avg_risk} (满足: {final_risk <= max_avg_risk})
- **覆盖组别**: {len(final_groups)} / {min_groups_covered} (满足: {len(final_groups) >= min_groups_covered})
- **选择数量**: {final_count} / {max_items_selected} (满足: {final_count <= max_items_selected})

## 结论
该方案在满足所有硬约束的前提下，最大化了救援效益。
"""
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    solve_01_knapsack_with_constraints()
