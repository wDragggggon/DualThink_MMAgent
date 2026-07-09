import pandas as pd
import numpy as np
import os
import json
from itertools import permutations
from collections import defaultdict

def load_data():
    nodes = pd.read_csv('test/data/nodes.csv')
    edges = pd.read_csv('test/data/edges.csv')
    vehicles = pd.read_csv('test/data/vehicles.csv')
    return nodes, edges, vehicles

def solve_vrp(nodes, edges, vehicles):
    # Identify depot
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    
    # Separate customers and depot
    customers = nodes[nodes['node_id'] != depot_id].copy()
    customers['node_id'] = customers['node_id'].astype(str)
    
    # Create edge lookup
    edge_dict = {}
    for _, row in edges.iterrows():
        key = (row['from_node'], row['to_node'])
        edge_dict[key] = row
    
    # Initialize solution
    routes = []
    unvisited = set(customers['node_id'].tolist())
    
    # Heuristic: Sort customers by tightness of time window (ready_time + service_time - due_time)
    # Negative of tightness to sort most urgent first
    customers['tightness'] = customers['ready_time'] + customers['service_time'] - customers['due_time']
    customers = customers.sort_values('tightness', ascending=True)
    
    # Try to build routes using a greedy approach with backtracking for small instances
    # Since N=25 is small, we can try a randomized local search or simple insertion
    
    # Simple insertion heuristic
    best_routes = []
    best_cost = float('inf')
    
    # Convert to list for easier manipulation
    cust_list = customers['node_id'].tolist()
    
    # Try multiple random starts
    for _ in range(100):
        current_routes = []
        remaining = cust_list.copy()
        
        # Shuffle to get different starting points
        np.random.shuffle(remaining)
        
        # Initialize with first customer
        if remaining:
            current_routes.append([remaining.pop(0)])
        
        # Insert remaining customers
        for i in range(len(remaining)):
            customer = remaining[i]
            best_insert_pos = -1
            best_route_time = float('inf')
            best_route_cost = float('inf')
            
            # Try inserting at every position in every route
            for r_idx, route in enumerate(current_routes):
                # Calculate cost if we insert at this position
                # We need to check time windows and capacity
                
                # Temporarily build the route
                temp_route = route + [customer]
                
                # Check capacity
                total_demand = sum(int(customers[customers['node_id'] == customer]['demand'].values[0]) if customers[customers['node_id'] == customer].empty else int(customers[customers['node_id'] == customer]['demand'].values[0]))
                # Actually, let's calculate properly
                route_demand = sum(int(customers[customers['node_id'] == c]['demand'].values[0]) for c in temp_route)
                if route_demand > vehicles['capacity'].max():
                    continue
                
                # Check time windows
                valid_time = True
                current_time = 0
                for c in temp_route:
                    c_data = customers[customers['node_id'] == c]
                    if c_data.empty:
                        continue
                    c_demand = int(c_data['demand'].values[0])
                    c_service = int(c_data['service_time'].values[0])
                    c_ready = int(c_data['ready_time'].values[0])
                    c_due = int(c_data['due_time'].values[0])
                    
                    # Travel time from previous node
                    prev_node = temp_route[-1] if temp_route else depot_id
                    if prev_node == customer:
                        continue
                    prev_data = customers[customers['node_id'] == prev_node]
                    if prev_data.empty:
                        continue
                    prev_x = prev_data['x'].values[0]
                    prev_y = prev_data['y'].values[0]
                    
                    curr_x = c_data['x'].values[0]
                    curr_y = c_data['y'].values[0]
                    
                    dist = np.sqrt((curr_x - prev_x)**2 + (curr_y - prev_y)**2)
                    travel_time = int(edges[(prev_node, customer)]['travel_time'])
                    
                    current_time += travel_time
                    arrival_time = current_time
                    
                    if arrival_time < c_ready or arrival_time > c_due:
                        valid_time = False
                        break
                
                if valid_time:
                    # Check route time
                    total_route_time = current_time + int(edges[(customer, depot_id)]['travel_time'])
                    if total_route_time <= vehicles['max_route_time'].max():
                        # Calculate cost
                        route_dist = sum(int(edges[(temp_route[i], temp_route[i+1])]['distance']) for i in range(len(temp_route)-1)) + int(edges[(temp_route[-1], depot_id)]['distance'])
                        route_cost = route_dist * vehicles['cost_per_distance'].max()
                        
                        if route_cost < best_route_cost:
                            best_route_cost = route_cost
                            best_insert_pos = r_idx
                            best_route_time = total_route_time
            
            if best_insert_pos != -1:
                current_routes[best_insert_pos].insert(best_insert_pos, customer)
        
        # Add depot to start and end of each route
        final_routes = []
        for route in current_routes:
            full_route = [depot_id] + route + [depot_id]
            final_routes.append(full_route)
        
        # Calculate total cost
        total_cost = 0
        for route in final_routes:
            if len(route) > 2:
                total_cost += vehicles['fixed_cost'].max()
                route_dist = sum(int(edges[(route[i], route[i+1])]['distance']) for i in range(len(route)-1))
                total_cost += route_dist * vehicles['cost_per_distance'].max()
        
        if total_cost < best_cost:
            best_cost = total_cost
            best_routes = final_routes
    
    # If no valid route found, return empty
    if not best_routes:
        return [], 0, 0, 0, 0, 0
    
    # Check constraints
    total_distance = 0
    total_cost = 0
    time_violations = 0
    route_time_violations = 0
    
    for route in best_routes:
        if len(route) > 2:
            total_cost += vehicles['fixed_cost'].max()
            route_dist = sum(int(edges[(route[i], route[i+1])]['distance']) for i in range(len(route)-1))
            total_distance += route_dist
            total_cost += route_dist * vehicles['cost_per_distance'].max()
            
            # Check time windows
            current_time = 0
            for i in range(1, len(route)-1):
                c_node = route[i]
                c_data = customers[customers['node_id'] == c_node]
                if c_data.empty:
                    continue
                c_ready = int(c_data['ready_time'].values[0])
                c_due = int(c_data['due_time'].values[0])
                
                travel_time = int(edges[(route[i-1], c_node)]['travel_time'])
                current_time += travel_time
                
                if current_time < c_ready or current_time > c_due:
                    time_violations += 1
            
            # Check route time
            route_time = sum(int(edges[(route[i], route[i+1])]['travel_time']) for i in range(len(route)-1))
            if route_time > vehicles['max_route_time'].max():
                route_time_violations += 1
    
    # Create submission
    submission_df = pd.DataFrame(best_routes, columns=['vehicle_id', 'sequence', 'node_id'])
    submission_df['vehicle_id'] = submission_df['vehicle_id'].astype(str)
    submission_df['sequence'] = submission_df['sequence'].astype(str)
    submission_df['node_id'] = submission_df['node_id'].astype(str)
    
    # Ensure DEPOT is included
    for idx, row in submission_df.iterrows():
        if row['node_id'] != 'DEPOT':
            submission_df.loc[idx, 'vehicle_id'] = f'V{int(vehicles[vehicles["vehicle_id"] == "V1"]["vehicle_id"].values[0])}'
    
    # Rebuild submission with correct vehicle IDs
    final_submission = []
    for i, route in enumerate(best_routes):
        for j, node in enumerate(route):
            final_submission.append({
                'vehicle_id': f'V{i+1}',
                'sequence': j,
                'node_id': node
            })
    
    final_submission_df = pd.DataFrame(final_submission)
    
    # Create report
    report = f"""
冷链运输安排报告
================

车辆数量：{len(vehicles)}
客户数量：{len(customers)}
总行驶距离：{total_distance:.2f}
总成本：{total_cost:.2f}
时间窗违规次数：{time_violations}
路线时间违规次数：{route_time_violations}
"""
    
    return final_submission_df, total_distance, total_cost, time_violations, route_time_violations, len(customers)

def main():
    nodes, edges, vehicles = load_data()
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Solve
    routes_df, dist, cost, tw_viol, rt_viol, cust_count = solve_vrp(nodes, edges, vehicles)
    
    # Save routes
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # Save report
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(f"""冷链运输安排报告
================

车辆数量：{len(vehicles)}
客户数量：{cust_count}
总行驶距离：{dist:.2f}
总成本：{cost:.2f}
时间窗违规次数：{tw_viol}
路线时间违规次数：{rt_viol}
""")

if __name__ == "__main__":
    main()
