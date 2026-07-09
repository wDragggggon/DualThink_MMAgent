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
    customer_ids = nodes[nodes['node_id'] != 'DEPOT']['node_id'].values
    n_customers = len(customer_ids)
    
    # Create distance and time matrices
    dist_matrix = np.zeros((len(nodes), len(nodes)))
    time_matrix = np.zeros((len(nodes), len(nodes)))
    
    for _, row in edges.iterrows():
        u, v = int(row['from_node']), int(row['to_node'])
        dist_matrix[u, v] = row['distance']
        time_matrix[u, v] = row['travel_time']
    
    # Heuristic: Nearest Neighbor with Time Window Check
    routes = []
    unvisited = set(customer_ids)
    
    # Sort vehicles by capacity descending to use larger vehicles first for heavy loads
    vehicles_sorted = vehicles.sort_values('capacity', ascending=False)
    
    for idx, vehicle in vehicles_sorted.iterrows():
        vid = vehicle['vehicle_id']
        capacity = int(vehicle['capacity'])
        fixed_cost = int(vehicle['fixed_cost'])
        cost_per_dist = float(vehicle['cost_per_distance'])
        max_time = int(vehicle['max_route_time'])
        
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_route_time = 0
        
        # Greedy selection
        while unvisited:
            best_node = None
            best_score = -1
            best_time = float('inf')
            
            for cid in unvisited:
                # Check capacity
                if current_load + int(nodes[nodes['node_id'] == cid]['demand'].values[0]) > capacity:
                    continue
                
                # Check time window
                node_idx = int(cid)
                ready = int(nodes[nodes['node_id'] == cid]['ready_time'].values[0])
                due = int(nodes[nodes['node_id'] == cid]['due_time'].values[0])
                
                # Calculate arrival time
                arrival_time = current_time + time_matrix[current_route[-1], node_idx]
                
                if arrival_time < ready or arrival_time > due:
                    continue
                
                # Score based on time slack (prefer earlier arrival if feasible)
                slack = due - arrival_time
                if slack > best_score:
                    best_score = slack
                    best_node = cid
                    best_time = arrival_time
            
            if best_node is None:
                break
                
            current_route.append(best_node)
            current_load += int(nodes[nodes['node_id'] == best_node]['demand'].values[0])
            current_time += time_matrix[current_route[-2], best_node]
            current_route_time += time_matrix[current_route[-2], best_node]
            
            # Check route time constraint
            if current_route_time > max_time:
                # Remove last added node to satisfy constraint
                current_route.pop()
                current_load -= int(nodes[nodes['node_id'] == best_node]['demand'].values[0])
                current_time -= time_matrix[current_route[-1], best_node]
                break
            
            unvisited.remove(best_node)
        
        if len(current_route) > 1:
            routes.append(current_route)
    
    # Fallback: If not all customers visited, try to fill remaining with any vehicle
    remaining = set(customer_ids) - set(current_route for r in routes for cr in r)
    if remaining:
        # Simple fallback: assign remaining to first available vehicle slot
        # This is a simplified heuristic for the fallback case
        for cid in remaining:
            # Find a route that can accept this node
            for r_idx, route in enumerate(routes):
                if len(route) < 20: # Limit route length
                    # Check capacity and time
                    node_idx = int(cid)
                    demand = int(nodes[nodes['node_id'] == cid]['demand'].values[0])
                    ready = int(nodes[nodes['node_id'] == cid]['ready_time'].values[0])
                    due = int(nodes[nodes['node_id'] == cid]['due_time'].values[0])
                    
                    current_load = sum(int(nodes[nodes['node_id'] == n]['demand'].values[0]) for n in route)
                    current_time = sum(time_matrix[i, j] for i, j in zip(route[:-1], route[1:]))
                    
                    if current_load + demand <= int(vehicles.iloc[r_idx]['capacity']):
                        arrival = current_time + time_matrix[route[-1], node_idx]
                        if arrival >= ready and arrival <= due:
                            route.append(cid)
                            remaining.remove(cid)
                            break
    
    # Build output dataframe
    output_rows = []
    for r_idx, route in enumerate(routes):
        vid = vehicles.iloc[r_idx]['vehicle_id']
        for seq, node in enumerate(route):
            output_rows.append({
                'vehicle_id': vid,
                'sequence': seq,
                'node_id': node
            })
    
    routes_df = pd.DataFrame(output_rows)
    return routes_df

def generate_fallback_routes(nodes, edges, vehicles):
    # Create a simple fallback: assign each customer to the first vehicle that fits capacity
    # and respects time windows as much as possible.
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_ids = nodes[nodes['node_id'] != 'DEPOT']['node_id'].values
    n_customers = len(customer_ids)
    
    dist_matrix = np.zeros((len(nodes), len(nodes)))
    time_matrix = np.zeros((len(nodes), len(nodes)))
    
    for _, row in edges.iterrows():
        u, v = int(row['from_node']), int(row['to_node'])
        dist_matrix[u, v] = row['distance']
        time_matrix[u, v] = row['travel_time']
    
    routes = []
    unvisited = set(customer_ids)
    
    # Sort vehicles by capacity descending
    vehicles_sorted = vehicles.sort_values('capacity', ascending=False)
    
    for idx, vehicle in vehicles_sorted.iterrows():
        vid = vehicle['vehicle_id']
        capacity = int(vehicle['capacity'])
        fixed_cost = int(vehicle['fixed_cost'])
        cost_per_dist = float(vehicle['cost_per_distance'])
        max_time = int(vehicle['max_route_time'])
        
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_route_time = 0
        
        while unvisited:
            best_node = None
            best_score = -1
            
            for cid in unvisited:
                node_idx = int(cid)
                demand = int(nodes[nodes['node_id'] == cid]['demand'].values[0])
                ready = int(nodes[nodes['node_id'] == cid]['ready_time'].values[0])
                due = int(nodes[nodes['node_id'] == cid]['due_time'].values[0])
                
                if current_load + demand > capacity:
                    continue
                
                arrival_time = current_time + time_matrix[current_route[-1], node_idx]
                
                if arrival_time < ready or arrival_time > due:
                    continue
                
                slack = due - arrival_time
                if slack > best_score:
                    best_score = slack
                    best_node = cid
            
            if best_node is None:
                break
                
            current_route.append(best_node)
            current_load += int(nodes[nodes['node_id'] == best_node]['demand'].values[0])
            current_time += time_matrix[current_route[-2], best_node]
            current_route_time += time_matrix[current_route[-2], best_node]
            
            if current_route_time > max_time:
                current_route.pop()
                current_load -= int(nodes[nodes['node_id'] == best_node]['demand'].values[0])
                current_time -= time_matrix[current_route[-1], best_node]
                break
            
            unvisited.remove(best_node)
        
        if len(current_route) > 1:
            routes.append(current_route)
    
    # Fallback for remaining customers: assign to first vehicle with space
    remaining = set(customer_ids) - set(current_route for r in routes for cr in r)
    if remaining:
        for cid in remaining:
            node_idx = int(cid)
            demand = int(nodes[nodes['node_id'] == cid]['demand'].values[0])
            ready = int(nodes[nodes['node_id'] == cid]['ready_time'].values[0])
            due = int(nodes[nodes['node_id'] == cid]['due_time'].values[0])
            
            for r_idx, route in enumerate(routes):
                current_load = sum(int(nodes[nodes['node_id'] == n]['demand'].values[0]) for n in route)
                current_time = sum(time_matrix[i, j] for i, j in zip(route[:-1], route[1:]))
                
                if current_load + demand <= int(vehicles.iloc[r_idx]['capacity']):
                    arrival = current_time + time_matrix[route[-1], node_idx]
                    if arrival >= ready and arrival <= due:
                        route.append(cid)
                        remaining.remove(cid)
                        break
    
    output_rows = []
    for r_idx, route in enumerate(routes):
        vid = vehicles.iloc[r_idx]['vehicle_id']
        for seq, node in enumerate(route):
            output_rows.append({
                'vehicle_id': vid,
                'sequence': seq,
                'node_id': node
            })
    
    routes_df = pd.DataFrame(output_rows)
    return routes_df

def main():
    try:
        nodes, edges, vehicles = load_data()
        routes_df = solve_vrp(nodes, edges, vehicles)
    except Exception as e:
        print(f"Error in solving: {e}")
        nodes, edges, vehicles = load_data()
        routes_df = generate_fallback_routes(nodes, edges, vehicles)
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save routes
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # Generate report
    total_distance = 0.0
    total_cost = 0.0
    coverage_rate = 0.0
    capacity_violation_count = 0
    time_window_violation_count = 0
    route_time_violation_count = 0
    
    customer_ids = nodes[nodes['node_id'] != 'DEPOT']['node_id'].values
    visited_customers = set()
    
    for _, row in routes_df.iterrows():
        vid = row['vehicle_id']
        vehicle = vehicles[vehicles['vehicle_id'] == vid]
        if vehicle.empty:
            continue
            
        cap = int(vehicle['capacity'].values[0])
        fixed = int(vehicle['fixed_cost'].values[0])
        cost_dist = float(vehicle['cost_per_distance'].values[0])
        max_time = int(vehicle['max_route_time'].values[0])
        
        route = routes_df[routes_df['vehicle_id'] == vid].sort_values('sequence')['node_id'].tolist()
        
        current_load = 0
        current_time = 0
        route_time = 0
        
        for node in route:
            if node == 'DEPOT':
                continue
            
            demand = int(nodes[nodes['node_id'] == node]['demand'].values[0])
            ready = int(nodes[nodes['node_id'] == node]['ready_time'].values[0])
            due = int(nodes[nodes['node_id'] == node]['due_time'].values[0])
            
            current_load += demand
            prev_node = route[route.index(node) - 1] if route.index(node) > 0 else 'DEPOT'
            travel_time = time_matrix[int(prev_node), int(node)]
            
            current_time += travel_time
            route_time += travel_time
            
            if current_time < ready or current_time > due:
                time_window_violation_count += 1
            
            if current_load > cap:
                capacity_violation_count += 1
            
            if route_time > max_time:
                route_time_violation_count += 1
            
            visited_customers.add(node)
        
        total_distance += sum(time_matrix[i, j] for i, j in zip(route[:-1], route[1:]))
        total_cost += fixed + cost_dist * total_distance
    
    coverage_rate = len(visited_customers) / len(customer_ids)
    
    report = f"""# VRP Solution Report

## Overview
- Total Customers: {len(customer_ids)}
- Visited Customers: {len(visited_customers)}
- Coverage Rate: {coverage_rate:.2%}

## Constraints Violations
- Time Window Violations: {time_window_violation_count}
- Capacity Violations: {capacity_violation_count}
- Route Time Violations: {route_time_violation_count}

## Costs
- Total Distance: {total_distance:.2f}
- Total Cost: {total_cost:.2f}
"""
    
    with open('submission/report.md', 'w') as f:
        f.write(report)

if __name__ == '__main__':
    main()
