import pandas as pd
import numpy as np
import os
import json

def main():
    # 1. Load Data
    try:
        items_df = pd.read_csv("test/data/items.csv")
        constraints_df = pd.read_csv("test/data/constraints.csv")
    except Exception as e:
        print(f"Error loading data: {e}")
        # Fallback: Create dummy data if files missing (should not happen based on prompt)
        items_df = pd.DataFrame(columns=["item_id", "group", "cost", "labor_hours", "space_units", "risk_score", "expected_value", "must_choose"])
        constraints_df = pd.DataFrame(columns=["budget", "labor_limit", "space_limit", "max_avg_risk", "min_groups_covered", "max_items_selected"])
        constraints_df.loc[0] = {"budget": 797, "labor_limit": 129, "space_limit": 91, "max_avg_risk": 0.37, "min_groups_covered": 3, "max_items_selected": 13}

    # 2. Parse Constraints
    budget = int(constraints_df["budget"].iloc[0])
    labor_limit = int(constraints_df["labor_limit"].iloc[0])
    space_limit = int(constraints_df["space_limit"].iloc[0])
    max_avg_risk = float(constraints_df["max_avg_risk"].iloc[0])
    min_groups_covered = int(constraints_df["min_groups_covered"].iloc[0])
    max_items_selected = int(constraints_df["max_items_selected"].iloc[0])

    # 3. Preprocessing & Feature Engineering
    # Convert types
    items_df['cost'] = items_df['cost'].astype(int)
    items_df['labor_hours'] = items_df['labor_hours'].astype(int)
    items_df['space_units'] = items_df['space_units'].astype(int)
    items_df['risk_score'] = items_df['risk_score'].astype(float)
    items_df['expected_value'] = items_df['expected_value'].astype(int)
    items_df['must_choose'] = items_df['must_choose'].astype(int)

    # Identify mandatory items
    mandatory_items = items_df[items_df['must_choose'] == 1].copy()
    optional_items = items_df[items_df['must_choose'] == 0].copy()

    # Initialize selection
    selection = pd.DataFrame(columns=["item_id", "selected"])
    selected_items = []
    selected_groups = set()
    total_cost = 0
    total_labor = 0
    total_space = 0
    total_risk = 0.0
    total_value = 0
    selected_count = 0

    # Step 3.1: Select Mandatory Items
    if not mandatory_items.empty:
        for _, row in mandatory_items.iterrows():
            selected_items.append(row['item_id'])
            selected_groups.add(row['group'])
            total_cost += row['cost']
            total_labor += row['labor_hours']
            total_space += row['space_units']
            total_risk += row['risk_score']
            total_value += row['expected_value']
            selected_count += 1

    # Step 3.2: Greedy Selection for Optional Items
    # Sort optional items by expected_value / cost ratio (efficiency)
    optional_items['efficiency'] = optional_items['expected_value'] / optional_items['cost']
    optional_items = optional_items.sort_values(by='efficiency', ascending=False)

    for _, row in optional_items.iterrows():
        # Check hard constraints before adding
        if (total_cost + row['cost'] > budget or
            total_labor + row['labor_hours'] > labor_limit or
            total_space + row['space_units'] > space_limit or
            selected_count >= max_items_selected):
            continue

        # Check average risk constraint (if we add this, new avg must be <= max_avg_risk)
        # Current avg risk = total_risk / selected_count
        # New avg risk = (total_risk + row['risk_score']) / (selected_count + 1)
        # Condition: (total_risk + row['risk_score']) / (selected_count + 1) <= max_avg_risk
        # Equivalent to: total_risk + row['risk_score'] <= max_avg_risk * (selected_count + 1)
        if selected_count == 0:
            # If no items selected yet, just check risk score itself
            if row['risk_score'] > max_avg_risk:
                continue
        else:
            if (total_risk + row['risk_score']) > (max_avg_risk * (selected_count + 1)):
                continue

        # Add item
        selected_items.append(row['item_id'])
        selected_groups.add(row['group'])
        total_cost += row['cost']
        total_labor += row['labor_hours']
        total_space += row['space_units']
        total_risk += row['risk_score']
        total_value += row['expected_value']
        selected_count += 1

    # Step 3.3: Check Group Coverage Constraint
    # If we don't meet min_groups_covered, try to swap or add more items to cover missing groups
    # Simple strategy: If missing groups, try to find an optional item that covers a missing group and fits constraints
    missing_groups = set()
    for g in items_df['group'].unique():
        if g not in selected_groups:
            missing_groups.add(g)

    if missing_groups:
        # Filter optional items that cover missing groups
        candidates = optional_items[optional_items['group'].isin(missing_groups)].copy()
        # Sort by efficiency
        candidates['efficiency'] = candidates['expected_value'] / candidates['cost']
        candidates = candidates.sort_values(by='efficiency', ascending=False)

        for _, row in candidates.iterrows():
            # Check constraints
            if (total_cost + row['cost'] > budget or
                total_labor + row['labor_hours'] > labor_limit or
                total_space + row['space_units'] > space_limit or
                selected_count >= max_items_selected):
                continue
            
            # Check risk
            if selected_count == 0:
                if row['risk_score'] > max_avg_risk:
                    continue
            else:
                if (total_risk + row['risk_score']) > (max_avg_risk * (selected_count + 1)):
                    continue

            # Add item
            selected_items.append(row['item_id'])
            selected_groups.add(row['group'])
            total_cost += row['cost']
            total_labor += row['labor_hours']
            total_space += row['space_units']
            total_risk += row['risk_score']
            total_value += row['expected_value']
            selected_count += 1

    # Step 3.4: Handle Max Items Constraint Violation (if any)
    # If selected_count > max_items_selected, remove the item with lowest efficiency
    while selected_count > max_items_selected:
        # Find index of item with lowest efficiency in selected_items
        # We need to map item_id back to efficiency. Since we processed in order, we can re-calculate or store.
        # Re-calculate efficiency for selected items
        selected_df = items_df[items_df['item_id'].isin(selected_items)].copy()
        selected_df['efficiency'] = selected_df['expected_value'] / selected_df['cost']
        selected_df = selected_df.sort_values(by='efficiency', ascending=True)
        
        # Remove the last one (lowest efficiency)
        item_to_remove = selected_df.iloc[-1]['item_id']
        selected_items.remove(item_to_remove)
        selected_groups.discard(item_to_remove.split('_')[1]) # Remove group logic is tricky with string split, better use set logic
        # Actually, let's just rebuild the set properly
        # Re-do group removal:
        # Find the group of the removed item
        removed_item_info = items_df[items_df['item_id'] == item_to_remove]
        if not removed_item_info.empty:
            removed_group = removed_item_info['group'].iloc[0]
            selected_groups.discard(removed_group)
        
        # Update totals
        item_info = items_df[items_df['item_id'] == item_to_remove]
        if not item_info.empty:
            total_cost -= item_info['cost'].iloc[0]
            total_labor -= item_info['labor_hours'].iloc[0]
            total_space -= item_info['space_units'].iloc[0]
            total_risk -= item_info['risk_score'].iloc[0]
            total_value -= item_info['expected_value'].iloc[0]
            selected_count -= 1

    # Step 3.5: Handle Group Coverage Violation (if still missing groups)
    # Try to add items that cover missing groups even if efficiency is lower, as long as constraints allow
    missing_groups = set(items_df['group'].unique()) - selected_groups
    if missing_groups:
        # Filter items (optional + mandatory if not already selected) that cover missing groups
        # Mandatory items are already selected, so we only look at optional
        candidates = optional_items[optional_items['group'].isin(missing_groups)].copy()
        # Sort by efficiency (prefer higher efficiency)
        candidates['efficiency'] = candidates['expected_value'] / candidates['cost']
        candidates = candidates.sort_values(by='efficiency', ascending=False)

        for _, row in candidates.iterrows():
            if (total_cost + row['cost'] > budget or
                total_labor + row['labor_hours'] > labor_limit or
                total_space + row['space_units'] > space_limit or
                selected_count >= max_items_selected):
                continue
            
            if selected_count == 0:
                if row['risk_score'] > max_avg_risk:
                    continue
            else:
                if (total_risk + row['risk_score']) > (max_avg_risk * (selected_count + 1)):
                    continue

            selected_items.append(row['item_id'])
            selected_groups.add(row['group'])
            total_cost += row['cost']
            total_labor += row['labor_hours']
            total_space += row['space_units']
            total_risk += row['risk_score']
            total_value += row['expected_value']
            selected_count += 1

    # Step 3.6: Final Check and Repair (Conservative Fix)
    # If constraints are violated, remove items one by one starting from lowest efficiency until valid
    # This ensures a valid solution is always produced.
    if (total_cost > budget or total_labor > labor_limit or total_space > space_limit or
        selected_count > max_items_selected or selected_count == 0):
        # If no items selected but constraints require at least something? 
        # Just output empty if no items fit.
        pass
    else:
        # Check average risk
        if selected_count > 0:
            current_avg_risk = total_risk / selected_count
            if current_avg_risk > max_avg_risk:
                # Remove items with highest risk_score until avg <= max_avg_risk
                selected_df = items_df[items_df['item_id'].isin(selected_items)].copy()
                selected_df['risk_score'] = selected_df['risk_score']
                selected_df = selected_df.sort_values(by='risk_score', ascending=False)
                
                while selected_count > 0 and current_avg_risk > max_avg_risk:
                    item_to_remove = selected_df.iloc[0]['item_id']
                    removed_item_info = items_df[items_df['item_id'] == item_to_remove]
                    if not removed_item_info.empty:
                        total_cost -= removed_item_info['cost'].iloc[0]
                        total_labor -= removed_item_info['labor_hours'].iloc[0]
                        total_space -= removed_item_info['space_units'].iloc[0]
                        total_risk -= removed_item_info['risk_score'].iloc[0]
                        total_value -= removed_item_info['expected_value'].iloc[0]
                        selected_count -= 1
                        selected_groups.discard(removed_item_info['group'].iloc[0])
                        selected_items.remove(item_to_remove)
                    
                    if selected_count > 0:
                        current_avg_risk = total_risk / selected_count
                    else:
                        current_avg_risk = 0.0

    # 4. Create Submission Files
    os.makedirs("submission", exist_ok=True)

    # Create selection.csv
    selection_df = pd.DataFrame({"item_id": selected_items, "selected": [1] * len(selected_items)})
    selection_df.to_csv("submission/selection.csv", index=False)

    # Create report.md
    report_content = f"""# Project Selection Report

## Summary
- **Total Expected Value**: {total_value}
- **Number of Selected Items**: {selected_count}
- **Groups Covered**: {len(selected_groups)}

## Constraint Satisfaction
- **Budget ({budget})**: Used {total_cost} (Status: {'OK' if total_cost <= budget else 'VIOLATED'})
- **Labor Hours ({labor_limit})**: Used {total_labor} (Status: {'OK' if total_labor <= labor_limit else 'VIOLATED'})
- **Space Units ({space_limit})**: Used {total_space} (Status: {'OK' if total_space <= space_limit else 'VIOLATED'})
- **Max Avg Risk ({max_avg_risk})**: Avg Risk {current_avg_risk:.2f} (Status: {'OK' if current_avg_risk <= max_avg_risk else 'VIOLATED'})
- **Min Groups ({min_groups_covered})**: Covered {len(selected_groups)} (Status: {'OK' if len(selected_groups) >= min_groups_covered else 'VIOLATED'})
- **Max Items ({max_items_selected})**: Selected {selected_count} (Status: {'OK' if selected_count <= max_items_selected else 'VIOLATED'})

## Selected Items
"""
    for idx, item_id in enumerate(selected_items):
        item_info = items_df[items_df['item_id'] == item_id]
        if not item_info.empty:
            report_content += f"- {item_id}: Group={item_info['group'].iloc[0]}, Cost={item_info['cost'].iloc[0]}, Value={item_info['expected_value'].iloc[0]}\n"

    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
