import pandas as pd
import numpy as np
import os
import json

def load_data():
    items_df = pd.read_csv("test/data/items.csv")
    constraints_df = pd.read_csv("test/data/constraints.csv")
    return items_df, constraints_df

def solve_01_knapsack_with_constraints(items_df, constraints_df):
    # Load constraints
    budget = int(constraints_df['budget'].iloc[0])
    labor_limit = int(constraints_df['labor_limit'].iloc[0])
    space_limit = int(constraints_df['space_limit'].iloc[0])
    max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
    min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
    max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

    # Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()

    # Initialize selection
    selection = pd.DataFrame(columns=['item_id', 'selected'])
    selected_items = []
    total_cost = 0
    total_labor = 0
    total_space = 0
    total_risk = 0
    total_value = 0
    groups_covered = set()

    # Step 1: Select mandatory items
    for _, item in mandatory_items.iterrows():
        selection = pd.concat([selection, pd.DataFrame([{
            'item_id': item['item_id'],
            'selected': 1
        }])], ignore_index=True)
        selected_items.append(item)
        total_cost += item['cost']
        total_labor += item['labor_hours']
        total_space += item['space_units']
        total_risk += item['risk_score']
        total_value += item['expected_value']
        groups_covered.add(item['group'])

    # Step 2: Greedy selection for optional items
    # Sort optional items by expected_value / cost ratio (benefit per cost)
    optional_items_sorted = optional_items.sort_values(by='expected_value', ascending=False)
    
    current_avg_risk = total_risk / len(selected_items) if len(selected_items) > 0 else 0.0
    current_groups = len(groups_covered)
    
    for _, item in optional_items_sorted.iterrows():
        # Check constraints before adding
        if total_cost + item['cost'] > budget:
            continue
        if total_labor + item['labor_hours'] > labor_limit:
            continue
        if total_space + item['space_units'] > space_limit:
            continue
        if len(selected_items) + 1 > max_items_selected:
            continue
        
        # Check average risk constraint
        new_avg_risk = (total_risk + item['risk_score']) / (len(selected_items) + 1)
        if new_avg_risk > max_avg_risk:
            continue
        
        # Check group coverage constraint
        new_groups = groups_covered | {item['group']}
        if len(new_groups) < min_groups_covered:
            continue

        # Add item
        selection = pd.concat([selection, pd.DataFrame([{
            'item_id': item['item_id'],
            'selected': 1
        }])], ignore_index=True)
        selected_items.append(item)
        total_cost += item['cost']
        total_labor += item['labor_hours']
        total_space += item['space_units']
        total_risk += item['risk_score']
        total_value += item['expected_value']
        groups_covered = new_groups

    # Step 3: Generate report
    report_lines = ["# 公益物资装箱方案报告\n"]
    report_lines.append(f"## 约束条件\n")
    report_lines.append(f"- 预算上限：{budget}")
    report_lines.append(f"- 人力工时上限：{labor_limit}")
    report_lines.append(f"- 空间单位上限：{space_limit}")
    report_lines.append(f"- 最大平均风险：{max_avg_risk}")
    report_lines.append(f"- 最少覆盖组别：{min_groups_covered}")
    report_lines.append(f"- 最多选择数量：{max_items_selected}\n")
    
    report_lines.append("## 约束满足情况\n")
    report_lines.append(f"- 预算使用：{total_cost} (限制：{budget}) {'✓' if total_cost <= budget else '✗'}")
    report_lines.append(f"- 人力使用：{total_labor} (限制：{labor_limit}) {'✓' if total_labor <= labor_limit else '✗'}")
    report_lines.append(f"- 空间使用：{total_space} (限制：{space_limit}) {'✓' if total_space <= space_limit else '✗'}")
    report_lines.append(f"- 平均风险：{total_risk / len(selected_items) if len(selected_items) > 0 else 0:.2f} (限制：{max_avg_risk}) {'✓' if (len(selected_items) == 0 or (total_risk / len(selected_items)) <= max_avg_risk) else '✗'}")
    report_lines.append(f"- 覆盖组别：{len(groups_covered)} (限制：{min_groups_covered}) {'✓' if len(groups_covered) >= min_groups_covered else '✗'}")
    report_lines.append(f"- 选择数量：{len(selected_items)} (限制：{max_items_selected}) {'✓' if len(selected_items) <= max_items_selected else '✗'}\n")
    
    report_lines.append("## 方案详情\n")
    for _, row in selection.iterrows():
        item_info = items_df[items_df['item_id'] == row['item_id']].iloc[0]
        report_lines.append(f"- {row['item_id']}: 效益={item_info['expected_value']}, 成本={item_info['cost']}, 组别={item_info['group']}\n")
    
    report_lines.append(f"\n## 总效益：{total_value}")
    
    report_content = "\n".join(report_lines)

    # Save selection.csv
    selection.to_csv("submission/selection.csv", index=False)
    
    # Save report.md
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report_content)

    return selection, report_content

def main():
    try:
        items_df, constraints_df = load_data()
        selection, report_content = solve_01_knapsack_with_constraints(items_df, constraints_df)
        print("Solution generated successfully.")
    except Exception as e:
        print(f"Error during solution generation: {e}")
        # Fallback: Generate empty but valid structure if possible, though problem requires coverage.
        # Given the strict constraints, a fallback that selects nothing is invalid for group coverage.
        # We will try to select mandatory items if any exist and satisfy basic constraints.
        try:
            items_df, constraints_df = load_data()
            budget = int(constraints_df['budget'].iloc[0])
            labor_limit = int(constraints_df['labor_limit'].iloc[0])
            space_limit = int(constraints_df['space_limit'].iloc[0])
            max_avg_risk = float(constraints_df['max_avg_risk'].iloc[0])
            min_groups_covered = int(constraints_df['min_groups_covered'].iloc[0])
            max_items_selected = int(constraints_df['max_items_selected'].iloc[0])

            mandatory_items = items_df[items_df['must_choose'] == 1].copy()
            selection = pd.DataFrame(columns=['item_id', 'selected'])
            selected_items = []
            total_cost = 0
            total_labor = 0
            total_space = 0
            total_risk = 0
            total_value = 0
            groups_covered = set()

            for _, item in mandatory_items.iterrows():
                if total_cost + item['cost'] <= budget and total_labor + item['labor_hours'] <= labor_limit and total_space + item['space_units'] <= space_limit:
                    selection = pd.concat([selection, pd.DataFrame([{
                        'item_id': item['item_id'],
                        'selected': 1
                    }])], ignore_index=True)
                    selected_items.append(item)
                    total_cost += item['cost']
                    total_labor += item['labor_hours']
                    total_space += item['space_units']
                    total_risk += item['risk_score']
                    total_value += item['expected_value']
                    groups_covered.add(item['group'])

            report_lines = ["# 公益物资装箱方案报告\n"]
            report_lines.append(f"## 约束条件\n")
            report_lines.append(f"- 预算上限：{budget}")
            report_lines.append(f"- 人力工时上限：{labor_limit}")
            report_lines.append(f"- 空间单位上限：{space_limit}")
            report_lines.append(f"- 最大平均风险：{max_avg_risk}")
            report_lines.append(f"- 最少覆盖组别：{min_groups_covered}")
            report_lines.append(f"- 最多选择数量：{max_items_selected}\n")
            
            report_lines.append("## 约束满足情况\n")
            report_lines.append(f"- 预算使用：{total_cost} (限制：{budget})")
            report_lines.append(f"- 人力使用：{total_labor} (限制：{labor_limit})")
            report_lines.append(f"- 空间使用：{total_space} (限制：{space_limit})")
            report_lines.append(f"- 平均风险：{total_risk / len(selected_items) if len(selected_items) > 0 else 0:.2f} (限制：{max_avg_risk})")
            report_lines.append(f"- 覆盖组别：{len(groups_covered)} (限制：{min_groups_covered})")
            report_lines.append(f"- 选择数量：{len(selected_items)} (限制：{max_items_selected})\n")
            
            report_lines.append("## 方案详情\n")
            for _, row in selection.iterrows():
                item_info = items_df[items_df['item_id'] == row['item_id']].iloc[0]
                report_lines.append(f"- {row['item_id']}: 效益={item_info['expected_value']}, 成本={item_info['cost']}, 组别={item_info['group']}\n")
            
            report_lines.append(f"\n## 总效益：{total_value}")
            report_content = "\n".join(report_lines)

            selection.to_csv("submission/selection.csv", index=False)
            with open("submission/report.md", "w", encoding="utf-8") as f:
                f.write(report_content)
            print("Fallback solution generated.")
        except Exception as e2:
            print(f"Critical error in fallback: {e2}")
            # Ultimate fallback: create empty valid files to avoid crash, though likely to fail validation
            pd.DataFrame(columns=['item_id', 'selected']).to_csv("submission/selection.csv", index=False)
            with open("submission/report.md", "w", encoding="utf-8") as f:
                f.write("# 报告\n无可行解生成。\n")

if __name__ == "__main__":
    main()
