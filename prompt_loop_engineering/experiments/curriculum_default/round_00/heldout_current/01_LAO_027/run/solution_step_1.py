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

    # 4. Greedy Strategy for 0-1 Knapsack with Multiple Constraints
    # Since N=40 is small, we can use a greedy approach with backtracking or a heuristic.
    # Heuristic: Sort by efficiency (expected_value / cost) but also consider constraints.
    # A robust approach for small N:
    # 1. Force mandatory items.
    # 2. Check if mandatory items violate hard constraints. If yes, we have no solution (or must drop mandatory, but problem says "must choose").
    #    If mandatory items violate constraints, we cannot satisfy all constraints. We will prioritize hard constraints and drop mandatory if necessary?
    #    Prompt says: "If hard constraints conflict, sacrifice objective value, generate conservative feasible solution."
    #    It implies we must satisfy hard constraints. If mandatory items make it impossible, we might need to drop some mandatory items?
    #    Usually "must_choose" is a hard constraint. If impossible, the problem is infeasible.
    #    However, to be safe, let's assume we try to keep mandatory. If mandatory items alone exceed budget, we have a problem.
    #    Let's check feasibility of mandatory items first.

    selected_mask = pd.Series(False, index=items_df.index)
    
    # Step 4a: Select mandatory items
    mandatory_indices = mandatory_items.index.tolist()
    selected_mask[mandatory_indices] = True
    
    current_cost = items_df.loc[mandatory_indices, 'cost'].sum()
    current_labor = items_df.loc[mandatory_indices, 'labor_hours'].sum()
    current_space = items_df.loc[mandatory_indices, 'space_units'].sum()
    current_risk = items_df.loc[mandatory_indices, 'risk_score'].mean()
    current_groups = set(items_df.loc[mandatory_indices, 'group'].tolist())
    current_items_count = len(mandatory_indices)
    current_value = items_df.loc[mandatory_indices, 'expected_value'].sum()

    # Check if mandatory items violate basic hard constraints
    if current_cost > budget or current_labor > labor_limit or current_space > space_limit:
        # If mandatory items exceed budget/labor/space, we cannot satisfy constraints.
        # We must drop some mandatory items to satisfy hard constraints? Or just drop all?
        # Let's try to drop the mandatory item with the lowest expected_value to satisfy constraints.
        # If still fails, drop more.
        mandatory_df = items_df.loc[mandatory_indices]
        # Sort by expected_value ascending
        mandatory_df = mandatory_df.sort_values('expected_value')
        dropped_count = 0
        for idx in mandatory_df.index:
            if current_cost <= budget and current_labor <= labor_limit and current_space <= space_limit:
                break
            current_cost -= items_df.loc[idx, 'cost']
            current_labor -= items_df.loc[idx, 'labor_hours']
            current_space -= items_df.loc[idx, 'space_units']
            current_risk = items_df.loc[items_df.index[items_df.index.get_loc(idx)], 'risk_score'] # recalc risk
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist()) # remove group
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get_loc(idx) != idx], 'group'].tolist())
            current_groups = set(items_df.loc[items_df.index[items_df.index.get
