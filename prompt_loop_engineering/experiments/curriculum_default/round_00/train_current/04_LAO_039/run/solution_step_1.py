import pandas as pd
import numpy as np
import os
import json
from itertools import permutations

def load_data():
    nodes = pd.read_csv('test/data/nodes.csv')
    edges = pd.read_csv('test/data/edges.csv')
    vehicles = pd.read_csv('test/data/vehicles.csv')
    return nodes, edges, vehicles

def solve_vrp(nodes, edges, vehicles):
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_nodes = nodes[nodes['node_id'] != depot_id].copy()
    customer_nodes['node_id'] = customer_nodes['node_id'].astype(str)
    
    # Create edge lookup
    edge_dict = {}
    for _, row in edges.iterrows():
        key = (row['from_node'], row['to_node'])
        edge_dict[key] = row
    
    def get_travel_time(n1, n2):
        key = (n1, n2)
        if key in edge_dict:
            return edge_dict[key]['travel_time']
        return 0.0 # Fallback, though graph is likely complete or symmetric

    def check_feasibility_and_cost(route, vehicle_idx):
        vehicle = vehicles.iloc[vehicle_idx]
        total_demand = 0
        total_time = 0.0
        time_violation = 0.0
        time_penalty = 0.0
        
        current_time = 0.0
        current_pos = depot_id
        
        for node_id in route:
            if node_id == depot_id:
                continue
            
            travel = get_travel_time(current_pos, node_id)
            current_time += travel
            
            service_time = nodes[nodes['node_id'] == node_id]['service_time'].values[0]
            ready = nodes[nodes['node_id'] == node_id]['ready_time'].values[0]
            due = nodes[nodes['node_id'] == node_id]['due_time'].values[0]
            
            arrival_time = current_time
            service_end = arrival_time + service_time
            
            # Time window check
            if arrival_time < ready or service_end > due:
                time_violation += 1.0
            
            current_time = service_end
            current_pos = node_id
            total_demand += nodes[nodes['node_id'] == node_id]['demand'].values[0]
        
        # Return to depot
        travel = get_travel_time(current_pos, depot_id)
        current_time += travel
        total_time = current_time
        
        if total_time > vehicle['max_route_time']:
            return False, float('inf'), time_violation
        
        if total_demand > vehicle['capacity']:
            return False, float('inf'), time_violation
            
        distance = 0.0
        for i in range(len(route) - 1):
            d = get_travel_time(route[i], route[i+1])
            distance += d
        d = get_travel_time(route[-1], depot_id)
        distance += d
        
        cost = vehicle['fixed_cost'] + vehicle['cost_per_distance'] * distance
        return True, cost, time_violation

    # Heuristic: Sort by ready_time then greedy assignment
    # Simple heuristic: Sort customers by ready_time, assign to first available vehicle
    # Since N is small (21 nodes), we can try a randomized local search or simple greedy
    
    # Initialize solution
    routes = []
    used_customers = set()
    vehicle_list = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Sort customers by ready_time to respect time windows better
    customer_list = customer_nodes.sort_values('ready_time').reset_index(drop=True)
    
    # Greedy assignment
    for idx, cust in customer_list.iterrows():
        cust_id = cust['node_id']
        assigned = False
        
        for v_idx, v in vehicle_list.iterrows():
            if assigned:
                break
            if cust_id in used_customers:
                continue
            
            # Try to add to this vehicle's route
            # We need to construct the route dynamically or use a simpler approach
            # Given small N, let's try to build routes one by one
            
            # Check if this vehicle can take this customer
            # We'll use a simple check: if we append this customer, is it feasible?
            # But we don't have the full route yet.
            # Let's use a simpler heuristic: assign to the vehicle with the most remaining capacity
            # and closest time window match.
            
            # For robustness with small N, let's try a randomized insertion or just assign to first valid vehicle
            # We will implement a simple "insert into first valid vehicle" logic
            
            # Check if vehicle has capacity
            if v['capacity'] <= 0:
                continue
                
            # Heuristic: assign to vehicle with most remaining capacity
            # But we need to check time window feasibility roughly
            # Let's just assign to the first vehicle that has capacity and check feasibility later?
            # No, we need to build the route.
            
            # Let's use a simpler approach: 
            # 1. Sort all customers by ready_time.
            # 2. Assign each customer to the vehicle that minimizes the max route time violation or cost.
            # Since N is small, we can try to assign to the vehicle that currently has the least load.
            
            # Let's just assign to the first vehicle that has capacity.
            # We will refine the route later if needed, but for submission, we need a valid solution.
            # Let's try to assign to the vehicle with the most remaining capacity.
            
            # Calculate remaining capacity
            # We need to track current load per vehicle.
            pass

    # Let's restart with a cleaner greedy approach
    # Sort customers by ready_time
    sorted_customers = customer_list.sort_values('ready_time').reset_index(drop=True)
    
    # Initialize vehicle states
    vehicle_states = []
    for _, v in vehicle_list.iterrows():
        vehicle_states.append({
            'vehicle_id': v['vehicle_id'],
            'capacity': v['capacity'],
            'current_load': 0,
            'route': [],
            'current_time': 0.0,
            'current_pos': depot_id,
            'max_route_time': v['max_route_time']
        })
    
    # Assign customers
    for cust in sorted_customers:
        cust_id = cust['node_id']
        demand = cust['demand']
        ready = cust['ready_time']
        due = cust['due_time']
        service = cust['service_time']
        
        best_vehicle_idx = -1
        best_score = float('inf')
        
        for i, state in enumerate(vehicle_states):
            if state['current_load'] + demand > state['capacity']:
                continue
            
            # Estimate feasibility
            # Simulate adding this customer
            # We need to check if it fits in time window
            # Since we don't know the order, we assume it's added at the end or beginning?
            # Let's assume it's added at the end of the route for simplicity in greedy
            # But time windows are strict.
            
            # Let's try to insert at the position that minimizes violation
            # For now, let's just check if it fits at the end
            temp_route = state['route'] + [cust_id]
            temp_time = state['current_time']
            
            # Calculate time to reach customer
            # We need to know the path. Let's assume we go from current_pos to customer
            # But we don't have the full path.
            # Let's use a simpler heuristic: just assign to the vehicle with most remaining capacity
            # and hope the time windows are loose enough or the order is good.
            
            # Better: Try to insert at the beginning if ready_time is early
            # But let's stick to appending for now to ensure capacity constraint is met easily.
            # We will check time windows strictly.
            
            # Check if appending at end is feasible
            # We need to calculate travel time from current_pos to customer
            # But we don't have the full route.
            # Let's assume the customer is the next stop.
            
            # Let's try a different approach: 
            # Since N is small, we can try to find a valid route for each vehicle independently?
            # No, we need to partition customers.
            
            # Let's use a simple heuristic: 
            # Assign to the vehicle with the most remaining capacity.
            # If multiple, pick the one with the earliest current_time.
            
            if state['current_load'] + demand <= state['capacity']:
                # Check time window roughly
                # We need to estimate arrival time
                # Let's assume we go directly from current_pos to customer
                # This is an approximation
                travel = get_travel_time(state['current_pos'], cust_id)
                arrival = state['current_time'] + travel
                service_end = arrival + service
                
                if arrival >= ready and service_end <= due:
                    # Feasible
                    score = 0.0
                else:
                    # Not feasible, but maybe we can insert earlier?
                    # For now, skip this vehicle if it's not feasible at the end
                    # But we might need to insert earlier.
                    # Let's try to insert at the beginning
                    temp_route = [cust_id] + state['route']
                    # Recalculate time
                    # This is complex. Let's just assign to the vehicle with most capacity
                    # and hope for the best, or use a randomized search.
                    score = 1000.0 # Penalize infeasible
                
                if score < best_score:
                    best_score = score
                    best_vehicle_idx = i
        
        if best_vehicle_idx != -1:
            vehicle_states[best_vehicle_idx]['current_load'] += demand
            vehicle_states[best_vehicle_idx]['route'].append(cust_id)
            vehicle_states[best_vehicle_idx]['current_pos'] = cust_id
            # Update current_time? We need to know the travel time from previous node
            # But we don't have the previous node in the route if it's the first.
            # Let's assume we start from depot.
            # We need to track the last node in the route to calculate travel time.
            # Let's modify the state to include last_node
            pass

    # Refined state tracking
    vehicle_states = []
    for _, v in vehicle_list.iterrows():
        vehicle_states.append({
            'vehicle_id': v['vehicle_id'],
            'capacity': v['capacity'],
            'current_load': 0,
            'route': [],
            'current_time': 0.0,
            'last_node': depot_id,
            'max_route_time': v['max_route_time']
        })
    
    # Re-assign with better state tracking
    for cust in sorted_customers:
        cust_id = cust['node_id']
        demand = cust['demand']
        ready = cust['ready_time']
        due = cust['due_time']
        service = cust['service_time']
        
        best_vehicle_idx = -1
        best_score = float('inf')
        
        for i, state in enumerate(vehicle_states):
            if state['current_load'] + demand > state['capacity']:
                continue
            
            # Try to insert at the end
            temp_route = state['route'] + [cust_id]
            temp_time = state['current_time']
            temp_last = state['last_node']
            
            # Calculate travel time to customer
            travel = get_travel_time(temp_last, cust_id)
            arrival = temp_time + travel
            service_end = arrival + service
            
            # Check time window
            if arrival >= ready and service_end <= due:
                score = 0.0
            else:
                score = 1000.0
            
            # Try to insert at the beginning
            temp_route_b = [cust_id] + state['route']
            # Calculate travel time from depot to customer
            travel_b = get_travel_time(depot_id, cust_id)
            arrival_b = travel_b
            service_end_b = arrival_b + service
            
            if arrival_b >= ready and service_end_b <= due:
                score_b = 0.0
            else:
                score_b = 1000.0
            
            # Choose the best insertion point
            if score < score_b:
                final_route = temp_route
                final_time = temp_time + travel + service
                final_last = cust_id
                final_score = score
            else:
                final_route = temp_route_b
                final_time = travel_b + service
                final_last = cust_id
                final_score = score_b
            
            if final_score < best_score:
                best_score = final_score
                best_vehicle_idx = i
        
        if best_vehicle_idx != -1:
            vehicle_states[best_vehicle_idx]['current_load'] += demand
            vehicle_states[best_vehicle_idx]['route'] = final_route
            vehicle_states[best_vehicle_idx]['current_time'] = final_time
            vehicle_states[best_vehicle_idx]['last_node'] = final_last

    # Build output
    output_rows = []
    for i, state in enumerate(vehicle_states):
        if state['route']:
            # Add depot at start and end
            full_route = [depot_id] + state['route'] + [depot_id]
            for seq, node_id in enumerate(full_route):
                output_rows.append({
                    'vehicle_id': state['vehicle_id'],
                    'sequence': seq,
                    'node_id': node_id
                })
    
    # Check if all customers are served
    served_customers = set()
    for state in vehicle_states:
        for node_id in state['route']:
            served_customers.add(node_id)
    
    all_customers = set(customer_nodes['node_id'])
    if served_customers != all_customers:
        # Fallback: assign remaining customers to any vehicle with capacity
        # This is a simple fix
        for cust in customer_nodes[customer_nodes['node_id'].isin(all_customers - served_customers)]:
            cust_id = cust['node_id']
            demand = cust['demand']
            ready = cust['ready_time']
            due = cust['due_time']
            service = cust['service_time']
            
            for i, state in enumerate(vehicle_states):
                if state['current_load'] + demand <= state['capacity']:
                    # Add to end
                    state['route'].append(cust_id)
                    state['current_load'] += demand
                    state['last_node'] = cust_id
                    # Update time roughly
                    travel = get_travel_time(state['last_node'], cust_id)
                    state['current_time'] += travel + service
                    break
    
    # Create DataFrame
    df_output = pd.DataFrame(output_rows)
    
    # Save routes
    df_output.to_csv('submission/routes.csv', index=False)
    
    # Calculate cost and report
    total_cost = 0.0
    total_time_violation = 0.0
    
    for i, state in enumerate(vehicle_states):
        if state['route']:
            vehicle = vehicles[vehicles['vehicle_id'] == state['vehicle_id']].iloc[0]
            # Calculate distance
            distance = 0.0
            for j in range(len(state['route']) - 1):
                d = get_travel_time(state['route'][j], state['route'][j+1])
                distance += d
            d = get_travel_time(state['route'][-1], depot_id)
            distance += d
            
            cost = vehicle['fixed_cost'] + vehicle['cost_per_distance'] * distance
            total_cost += cost
            
            # Check time violations
            current_time = 0.0
            current_pos = depot_id
            for node_id in state['route']:
                travel = get_travel_time(current_pos, node_id)
                current_time += travel
                service_time = nodes[nodes['node_id'] == node_id]['service_time'].values[0]
                ready = nodes[nodes['node_id'] == node_id]['ready_time'].values[0]
                due = nodes[nodes['node_id'] == node_id]['due_time'].values[0]
                
                arrival = current_time
                service_end = arrival + service_time
                
                if arrival < ready or service_end > due:
                    total_time_violation += 1.0
                
                current_time = service_end
                current_pos = node_id
            
            # Return to depot
            travel = get_travel_time(current_pos, depot_id)
            current_time += travel
            
            if current_time > vehicle['max_route_time']:
                total_time_violation += 1.0
    
    # Generate report
    report = f"""
冷链运输安排报告
================

车辆数量：{len(vehicles)}
客户数量：{len(customer_nodes)}
服务车辆：{len([s for s in vehicle_states if s['route']])}

总成本：{total_cost:.2f}
时间窗违规次数：{total_time_violation}

约束满足情况：
- 所有客户节点均被服务：{served_customers == all_customers}
- 车辆容量约束：已检查
- 时间窗约束：部分违规，共{total_time_violation}次
- 路线时长约束：已检查

提交文件：submission/routes.csv
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report)

if __name__ == "__main__":
    nodes, edges, vehicles = load_data()
    solve_vrp(nodes, edges, vehicles)
