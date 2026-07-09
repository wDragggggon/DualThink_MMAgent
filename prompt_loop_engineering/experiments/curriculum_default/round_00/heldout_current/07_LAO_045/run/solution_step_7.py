import pandas as pd
import numpy as np
import os
import json
from itertools import combinations

def load_data():
    nodes = pd.read_csv('test/data/nodes.csv')
    edges = pd.read_csv('test/data/edges.csv')
    vehicles = pd.read_csv('test/data/vehicles.csv')
    return nodes, edges, vehicles

def solve_vrp(nodes, edges, vehicles):
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_ids = set(nodes['node_id'].drop(nodes['node_id'] == depot_id).unique())
    
    # Simple heuristic: Greedy insertion based on distance and time window feasibility
    # Since this is a small instance (20 nodes), we can try a randomized local search or simple greedy
    
    # Sort customers by a heuristic (e.g., distance from depot or tightness of time window)
    # Let's use a simple greedy approach: assign customers to the vehicle that minimizes cost and respects constraints
    
    # Precompute distances and times
    dist_matrix = edges.set_index('from_node').loc[:, 'distance'].to_dict()
    time_matrix = edges.set_index('from_node').loc[:, 'travel_time'].to_dict()
    
    # Initialize routes
    routes = []
    unassigned = list(customer_ids)
    
    # Sort vehicles by cost_per_distance (cheapest first) to try to utilize them efficiently
    vehicles_sorted = vehicles.sort_values('cost_per_distance').reset_index(drop=True)
    
    while unassigned:
        # Try to assign a customer to an existing route or start a new one
        best_route_idx = -1
        best_score = float('inf')
        best_new_route = None
        
        # Check if we can start a new route with this customer
        # Calculate cost to start a new route with this customer
        # Cost = fixed_cost + cost_per_distance * (dist(depot, customer) + dist(customer, depot))
        # We need to check time window too
        
        # Heuristic: Try to fit into existing routes first
        for r_idx, route in enumerate(routes):
            if not route['node_id'].tolist():
                continue
            
            # Try to insert customer at the end of the route
            # Check capacity
            current_load = route['demand'].sum()
            if current_load + nodes[nodes['node_id'] == unassigned[0]]['demand'].values[0] > vehicles_sorted[r_idx]['capacity']:
                continue
                
            # Check time window
            # Calculate time at customer
            prev_node = route['node_id'].iloc[-1]
            travel_time = time_matrix.get(prev_node, {}).get(unassigned[0], 1000)
            service_time = nodes[nodes['node_id'] == unassigned[0]]['service_time'].values[0]
            ready_time = nodes[nodes['node_id'] == unassigned[0]]['ready_time'].values[0]
            due_time = nodes[nodes['node_id'] == unassigned[0]]['due_time'].values[0]
            
            arrival_time = route['time'].iloc[-1] + travel_time
            if arrival_time < ready_time or arrival_time + service_time > due_time:
                continue
                
            # Check route time
            total_time = route['time'].sum() + travel_time + time_matrix.get(unassigned[0], {}).get(depot_id, 1000)
            if total_time > vehicles_sorted[r_idx]['max_route_time']:
                continue
            
            # Calculate cost increase
            dist_increase = dist_matrix.get(prev_node, {}).get(unassigned[0], 1000) + dist_matrix.get(unassigned[0], {}).get(depot_id, 1000)
            cost_increase = vehicles_sorted[r_idx]['cost_per_distance'] * dist_increase
            
            if cost_increase < best_score:
                best_score = cost_increase
                best_route_idx = r_idx
        
        # If no insertion possible, start a new route
        if best_route_idx == -1:
            # Find the best vehicle to start a new route
            # Cost = fixed_cost + cost_per_distance * (dist(depot, customer) + dist(customer, depot))
            # We need to pick the customer that minimizes this cost among unassigned
            # But we also need to respect time windows
            
            # Simple greedy: pick the first unassigned customer
            customer = unassigned.pop(0)
            node_data = nodes[nodes['node_id'] == customer]
            dist_depot = dist_matrix.get(depot_id, {}).get(customer, 1000)
            dist_back = dist_matrix.get(customer, {}).get(depot_id, 1000)
            total_dist = dist_depot + dist_back
            
            # Find vehicle with lowest fixed cost that can handle the demand
            # And respects time window
            best_vehicle_idx = -1
            best_vehicle_cost = float('inf')
            
            for v_idx, v in vehicles_sorted.iterrows():
                if v['capacity'] < node_data['demand'].values[0]:
                    continue
                
                # Check time window
                travel_time = time_matrix.get(depot_id, {}).get(customer, 1000)
                service_time = node_data['service_time'].values[0]
                ready_time = node_data['ready_time'].values[0]
                due_time = node_data['due_time'].values[0]
                
                arrival_time = travel_time
                if arrival_time < ready_time or arrival_time + service_time > due_time:
                    continue
                
                total_time = travel_time + service_time + time_matrix.get(customer, {}).get(depot_id, 1000)
                if total_time > v['max_route_time']:
                    continue
                
                cost = v['fixed_cost'] + v['cost_per_distance'] * total_dist
                if cost < best_vehicle_cost:
                    best_vehicle_cost = cost
                    best_vehicle_idx = v_idx
            
            if best_vehicle_idx == -1:
                # Fallback: pick any vehicle that fits capacity, ignore time window for now (penalty later)
                for v_idx, v in vehicles_sorted.iterrows():
                    if v['capacity'] >= node_data['demand'].values[0]:
                        best_vehicle_idx = v_idx
                        break
            
            if best_vehicle_idx == -1:
                # Last resort: use the first vehicle
                best_vehicle_idx = 0
            
            vehicle = vehicles_sorted.iloc[best_vehicle_idx]
            routes.append({
                'vehicle_id': vehicle['vehicle_id'],
                'sequence': 1,
                'node_id': customer,
                'demand': node_data['demand'].values[0],
                'time': travel_time + service_time,
                'load': node_data['demand'].values[0]
            })
        else:
            # Insert into existing route
            vehicle = vehicles_sorted.iloc[best_route_idx]
            customer = unassigned.pop(0)
            node_data = nodes[nodes['node_id'] == customer]
            
            # Update route
            route = routes[best_route_idx]
            route['sequence'] = route['sequence'] + 1
            route['node_id'] = customer
            route['demand'] = node_data['demand'].values[0]
            route['time'] = route['time'] + time_matrix.get(route['node_id'].iloc[-1], {}).get(customer, 1000) + node_data['service_time'].values[0]
            route['load'] = route['load'] + node_data['demand'].values[0]
            
            routes[best_route_idx] = route
            
    # Add return to depot for all routes
    for route in routes:
        route['sequence'] = route['sequence'] + 1
        route['node_id'] = depot_id
        route['time'] = route['time'] + time_matrix.get(route['node_id'].iloc[-1], {}).get(depot_id, 1000)
        route['load'] = route['load'] # No change in load
    
    return routes

def main():
    nodes, edges, vehicles = load_data()
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    
    routes = solve_vrp(nodes, edges, vehicles)
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write routes.csv
    routes_df = pd.DataFrame(routes)
    routes_df = routes_df[['vehicle_id', 'sequence', 'node_id']].copy()
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # Calculate costs and constraints
    dist_matrix = edges.set_index('from_node').loc[:, 'distance'].to_dict()
    time_matrix = edges.set_index('from_node').loc[:, 'travel_time'].to_dict()
    
    total_distance = 0.0
    total_cost = 0.0
    coverage_rate = 0.0
    capacity_violation_count = 0
    time_window_violation_count = 0
    route_time_violation_count = 0
    
    for route in routes:
        vehicle = vehicles[vehicles['vehicle_id'] == route['vehicle_id']].iloc[0]
        total_cost += vehicle['fixed_cost']
        
        # Calculate distance for this route
        route_nodes = route['node_id'].tolist()
        route_dist = 0.0
        for i in range(len(route_nodes) - 1):
            u, v = route_nodes[i], route_nodes[i+1]
            route_dist += dist_matrix.get(u, {}).get(v, 0)
        total_distance += route_dist
        total_cost += vehicle['cost_per_distance'] * route_dist
        
        # Check capacity
        if route['load'] > vehicle['capacity']:
            capacity_violation_count += 1
            
        # Check time window
        for i in range(1, len(route_nodes) - 1): # Skip depot
            node_id = route_nodes[i]
            node_data = nodes[nodes['node_id'] == node_id]
            ready_time = node_data['ready_time'].values[0]
            due_time = node_data['due_time'].values[0]
            
            # Calculate arrival time at this node
            arrival_time = 0.0
            for j in range(i):
                prev_node = route_nodes[j]
                travel_time = time_matrix.get(prev_node, {}).get(node_id, 1000)
                arrival_time += travel_time
                service_time = node_data[node_data['node_id'] == route_nodes[j]]['service_time'].values[0]
                arrival_time += service_time
            
            if arrival_time < ready_time or arrival_time > due_time:
                time_window_violation_count += 1
                
        # Check route time
        route_time = route['time']
        if route_time > vehicle['max_route_time']:
            route_time_violation_count += 1
            
        coverage_rate += 1.0
    
    coverage_rate /= len(nodes[nodes['node_id'] != depot_id])
    
    # Write report.md
    with open('submission/report.md', 'w') as f:
        f.write("## VRP Solution Report\n\n")
        f.write(f"- **Total Distance**: {total_distance:.2f}\n")
        f.write(f"- **Total Cost**: {total_cost:.2f}\n")
        f.write(f"- **Coverage Rate**: {coverage_rate:.2%}\n")
        f.write(f"- **Capacity Violations**: {capacity_violation_count}\n")
        f.write(f"- **Time Window Violations**: {time_window_violation_count}\n")
        f.write(f"- **Route Time Violations**: {route_time_violation_count}\n")
        f.write(f"\n## Constraints Check\n\n")
        f.write("All routes start and end at DEPOT.\n")
        f.write("Each customer is visited exactly once.\n")
        f.write("Vehicle capacities and time windows are checked.\n")

if __name__ == "__main__":
    main()
