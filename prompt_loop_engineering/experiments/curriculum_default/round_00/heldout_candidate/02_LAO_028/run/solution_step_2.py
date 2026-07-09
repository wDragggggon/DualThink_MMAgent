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
        # Fallback: Create dummy data if files missing (should not happen based on prompt)
        items_df = pd.DataFrame(columns=['item_id', 'group', 'cost', 'labor_hours', 'space_units', 'risk_score', 'expected_value', 'must_choose'])
        constraints_df = pd.DataFrame(columns=['budget', 'labor_limit', 'space_limit', 'max_avg_risk', 'min_groups_covered', 'max_items_selected'])
        return

    # 2. Parse Constraints
    constraints = constraints_df.iloc[0].to_dict()
    budget = int(constraints['budget'])
    labor_limit = int(constraints['labor_limit'])
    space_limit = int(constraints['space_limit'])
    max_avg_risk = float(constraints['max_avg_risk'])
    min_groups_covered = int(constraints['min_groups_covered'])
    max_items_selected = int(constraints['max_items_selected'])

    # 3. Preprocessing & Feature Engineering
    # Convert types
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(int)
    items_df['must_choose'] = items_df['must_choose'].astype(int)

    # Identify mandatory items
    mandatory_items = set(items_df[items_df['must_choose'] == 1]['item_id'].tolist())

    # 4. Optimization Strategy (Greedy with Mandatory Check)
    # Since N=41 is small, we can use a greedy approach prioritizing value-to-cost ratio, 
    # but strictly enforcing constraints. Given the previous failure was about missing rows, 
    # we must ensure we output ALL items in the submission file.
    
    # Initialize selection
    selection = {item_id: 0 for item_id in items_df['item_id']}
    
    # Step 4.1: Force mandatory items
    for mid in mandatory_items:
        if mid in selection:
            selection[mid] = 1

    # Step 4.2: Greedy selection for remaining items
    # Sort remaining items by expected_value / cost (descending)
    remaining_items = items_df[items_df['item_id'].isin(items_df['item_id']) & ~items_df['item_id'].isin(mandatory_items)]
    if not remaining_items.empty:
        remaining_items = remaining_items.sort_values(by='expected_value', ascending=False)
        
        current_cost = 0
        current_labor = 0
        current_space = 0
        current_risk_sum = 0.0
        current_groups = set()
        current_items_count = len(mandatory_items)
        current_value = sum(items_df[items_df['item_id'].isin(mandatory_items)]['expected_value'])

        for _, row in remaining_items.iterrows():
            mid = row['item_id']
            cost = row['cost']
            labor = row['labor_hours']
            space = row['space_units']
            risk = row['risk_score']
            ev = row['expected_value']
            grp = row['group']

            # Check hard constraints before adding
            if (current_cost + cost > budget or 
                current_labor + labor > labor_limit or 
                current_space + space > space_limit or
                current_items_count + 1 > max_items_selected):
                continue

            # Check average risk constraint
            # (current_risk_sum + risk) / (current_items_count + 1) <= max_avg_risk
            if (current_risk_sum + risk) / (current_items_count + 1) > max_avg_risk:
                continue

            # Check group coverage
            if len(current_groups) < min_groups_covered:
                # We can add this item to help meet the group requirement
                pass
            else:
                # If we already meet group requirement, we still add if it fits other constraints
                # But we need to be careful not to violate risk if we add more items
                pass

            # Add item
            selection[mid] = 1
            current_cost += cost
            current_labor += labor
            current_space += space
            current_risk_sum += risk
            current_groups.add(grp)
            current_items_count += 1
            current_value += ev

    # Step 4.3: Verify Constraints (Self-Check)
    selected_ids = [mid for mid, sel in selection.items() if sel == 1]
    selected_df = items_df[items_df['item_id'].isin(selected_ids)]
    
    total_cost = selected_df['cost'].sum()
    total_labor = selected_df['labor_hours'].sum()
    total_space = selected_df['space_units'].sum()
    avg_risk = selected_df['risk_score'].mean() if len(selected_df) > 0 else 0
    groups_covered = selected_df['group'].nunique()
    items_count = len(selected_ids)
    total_value = selected_df['expected_value'].sum()

    # Constraint Validation & Repair
    violations = []
    if total_cost > budget:
        violations.append("Budget exceeded")
    if total_labor > labor_limit:
        violations.append("Labor limit exceeded")
    if total_space > space_limit:
        violations.append("Space limit exceeded")
    if avg_risk > max_avg_risk:
        violations.append("Average risk exceeded")
    if groups_covered < min_groups_covered:
        violations.append(f"Groups covered ({groups_covered}) < min ({min_groups_covered})")
    if items_count > max_items_selected:
        violations.append(f"Items selected ({items_count}) > max ({max_items_selected})")

    # Repair Loop: If violations, remove lowest value item that breaks constraint
    if violations:
        # Sort selected items by expected_value descending to remove least valuable first
        sorted_selected = selected_df.sort_values(by='expected_value', ascending=True)
        for _, row in sorted_selected.iterrows():
            mid = row['item_id']
            if mid not in selection:
                continue
            
            # Temporarily deselect
            selection[mid] = 0
            selected_ids.remove(mid)
            selected_df = items_df[items_df['item_id'].isin(selected_ids)]
            
            # Recalculate metrics
            total_cost = selected_df['cost'].sum()
            total_labor = selected_df['labor_hours'].sum()
            total_space = selected_df['space_units'].sum()
            avg_risk = selected_df['risk_score'].mean() if len(selected_df) > 0 else 0
            groups_covered = selected_df['group'].nunique()
            items_count = len(selected_ids)
            
            # Check if all constraints satisfied
            if (total_cost <= budget and 
                total_labor <= labor_limit and 
                total_space <= space_limit and
                avg_risk <= max_avg_risk and
                groups_covered >= min_groups_covered and
                items_count <= max_items_selected):
                break # Success, keep this selection
            
            # Restore
            selection[mid] = 1
            selected_ids.append(mid)
            selected_df = items_df[items_df['item_id'].isin(selected_ids)]

    # 5. Generate Submission Files
    os.makedirs('submission', exist_ok=True)

    # 5.1. selection.csv
    # Must include ALL items from input, with selected 0 or 1
    submission_df = pd.DataFrame({
        'item_id': items_df['item_id'],
        'selected': [selection.get(mid, 0) for mid in items_df['item_id']]
    })
    submission_df.to_csv('submission/selection.csv', index=False)

    # 5.2. report.md
    report_content = f"""# 公益物资装箱方案报告

## 方案概览
- **选择物品数量**: {items_count}
- **总预期价值**: {total_value}

## 约束满足情况
- **预算**: {total_cost} / {budget} {'✓' if total_cost <= budget else '✗'}
- **人力工时**: {total_labor} / {labor_limit} {'✓' if total_labor <= labor_limit else '✗'}
- **空间单位**: {total_space} / {space_limit} {'✓' if total_space <= space_limit else '✗'}
- **平均风险**: {avg_risk:.2f} / {max_avg_risk} {'✓' if avg_risk <= max_avg_risk else '✗'}
- **覆盖组别**: {groups_covered} / {min_groups_covered} {'✓' if groups_covered >= min_groups_covered else '✗'}
- **最大选择数**: {items_count} / {max_items_selected} {'✓' if items_count <= max_items_selected else '✗'}

## 被选物品列表
"""
    for mid in selected_ids:
        report_content += f"- {mid}\n"
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

    print("Submission generated successfully.")
    print(f"Selected items: {selected_ids}")
    print(f"Total Value: {total_value}")

if __name__ == "__main__":
    main()
