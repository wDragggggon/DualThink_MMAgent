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
    customer_ids = nodes[nodes['node_id'] != 'DEPOT']['node_id'].values
    customer_map = {row['node_id']: idx for idx, row in nodes.iterrows()}
    customer_list = [customer_map[cid] for cid in customer_ids]
    
    # Build adjacency matrix for time and distance
    n = len(nodes)
    time_mat = np.zeros((n, n))
    dist_mat = np.zeros((n, n))
    
    for _, row in edges.iterrows():
        u, v = int(row['from_node']), int(row['to_node'])
        time_mat[u, v] = row['travel_time']
        dist_mat[u, v] = row['distance']
    
    # Heuristic: Sort customers by tightness of time window (ready_time + service_time - due_time)
    # Calculate a score: lower is tighter (harder to satisfy)
    def window_tightness(idx):
        r = nodes.loc[idx, 'ready_time']
        d = nodes.loc[idx, 'due_time']
        s = nodes.loc[idx, 'service_time']
        return r + s - d
    
    # Sort customers by tightness descending (most urgent first)
    sorted_customers = sorted(range(len(customer_list)), key=lambda i: window_tightness(customer_list[i]), reverse=True)
    
    routes = []
    used_customers = set()
    total_fixed_cost = 0
    total_distance = 0.0
    
    # Greedy assignment: assign customers to the vehicle that can pick up the most urgent ones
    # Since we have few vehicles and small instance, we can try to fill vehicles sequentially
    # Strategy: Start with V1, fill it as much as possible respecting constraints, then V2, etc.
    
    vehicle_routes = []
    
    for v_idx, vid in enumerate(vehicles['vehicle_id']):
        capacity = int(vehicles.loc[v_idx, 'capacity'])
        max_time = int(vehicles.loc[v_idx, 'max_route_time'])
        fixed_cost = int(vehicles.loc[v_idx, 'fixed_cost'])
        cost_dist = float(vehicles.loc[v_idx, 'cost_per_distance'])
        
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_time_window = 0 # Time when we can start serving the next customer
        
        # Try to add customers in sorted order
        for cust_idx in sorted_customers:
            if cust_idx in used_customers:
                continue
            
            cid = customer_list[cust_idx]
            c_idx = cust_idx # index in customer_list
            
            # Check if we can pick up this customer
            # We need to leave enough time for service and travel to next, but here we just check feasibility
            # Actually, we need to check if we can reach this customer within its time window
            
            # Check capacity
            if current_load + int(nodes.loc[cid, 'demand']) > capacity:
                continue
            
            # Check time window
            # We are at current_route[-1] at current_time
            # Travel to cid
            travel = time_mat[current_route[-1], cid]
            arrival = current_time + travel
            
            if arrival > int(nodes.loc[cid, 'ready_time']):
                # Cannot pick up early enough? Wait, ready_time is earliest. 
                # If arrival > ready_time, it's okay, but must be <= due_time
                pass
            
            if arrival > int(nodes.loc[cid, 'due_time']):
                continue
            
            # Check if we can fit service and return? 
            # For now, let's just build a path. We will validate later.
            # But we must ensure we can return to depot within max_route_time eventually.
            # Let's assume we build a path and check total time at the end.
            
            # Add to route
            current_route.append(cid)
            current_load += int(nodes.loc[cid, 'demand'])
            current_time += travel + int(nodes.loc[cid, 'service_time'])
            used_customers.add(cid)
        
        # Check if route is valid (non-empty and within time)
        if len(current_route) > 1:
            # Calculate total time for this route
            total_route_time = 0
            for i in range(len(current_route) - 1):
                u, v = current_route[i], current_route[i+1]
                total_route_time += time_mat[u, v]
            # Return to depot
            total_route_time += time_mat[current_route[-1], depot_id]
            
            if total_route_time <= max_time:
                # Check capacity again
                if current_load <= capacity:
                    # Check time windows for all stops
                    valid_route = True
                    current_t = 0
                    for i in range(len(current_route) - 1):
                        u, v = current_route[i], current_route[i+1]
                        travel = time_mat[u, v]
                        arrival = current_t + travel
                        c_idx = customer_map[current_route[i+1]]
                        r = int(nodes.loc[c_idx, 'ready_time'])
                        d = int(nodes.loc[c_idx, 'due_time'])
                        if arrival < r or arrival > d:
                            valid_route = False
                            break
                        current_t = arrival
                    current_t += int(nodes.loc[customer_map[current_route[-1]], 'service_time']) # Service at last customer
                    # Wait, service time is added to travel time in loop above? 
                    # Let's re-calculate properly.
                    
                    # Re-calc with service time
                    current_t = 0
                    for i in range(len(current_route) - 1):
                        u, v = current_route[i], current_route[i+1]
                        travel = time_mat[u, v]
                        arrival = current_t + travel
                        c_idx = customer_map[current_route[i+1]]
                        r = int(nodes.loc[c_idx, 'ready_time'])
                        d = int(nodes.loc[c_idx, 'due_time'])
                        if arrival < r or arrival > d:
                            valid_route = False
                            break
                        current_t = arrival + int(nodes.loc[c_idx, 'service_time'])
                    
                    if valid_route:
                        total_fixed_cost += fixed_cost
                        total_distance += dist_mat[current_route[0], current_route[1]]
                        for i in range(len(current_route) - 1):
                            u, v = current_route[i], current_route[i+1]
                            total_distance += dist_mat[u, v]
                        total_distance += dist_mat[current_route[-1], depot_id]
                        
                        vehicle_routes.append(current_route)
        
        # If vehicle has no valid route, skip it (don't incur fixed cost)
        # But we need to ensure all customers are covered.
        # If we skipped a customer, it means no vehicle could take it.
        # This is a fallback.
        
    # If some customers are not covered, we need to try harder or use a different heuristic.
    # Given the small size, let's try a simple insertion heuristic if some are left.
    uncovered = set(customer_ids) - used_customers
    if uncovered:
        # Try to fit uncovered into existing routes or start new
        # Simple: start new route for each uncovered if capacity allows
        for cid in uncovered:
            c_idx = customer_map[cid]
            # Find a vehicle that can take it
            for v_idx, vid in enumerate(vehicles['vehicle_id']):
                capacity = int(vehicles.loc[v_idx, 'capacity'])
                max_time = int(vehicles.loc[v_idx, 'max_route_time'])
                fixed_cost = int(vehicles.loc[v_idx, 'fixed_cost'])
                cost_dist = float(vehicles.loc[v_idx, 'cost_per_distance'])
                
                # Check if we can add to an existing route or start new
                # Start new
                current_route = [depot_id, cid, depot_id]
                current_load = int(nodes.loc[cid, 'demand'])
                current_time = int(time_mat[depot_id, cid]) + int(nodes.loc[cid, 'service_time']) + int(time_mat[cid, depot_id])
                
                if current_load <= capacity and current_time <= max_time:
                    # Check time window
                    c_idx = customer_map[cid]
                    r = int(nodes.loc[c_idx, 'ready_time'])
                    d = int(nodes.loc[c_idx, 'due_time'])
                    arrival = int(time_mat[depot_id, cid])
                    if arrival >= r and arrival <= d:
                        total_fixed_cost += fixed_cost
                        total_distance += dist_mat[depot_id, cid] + dist_mat[cid, depot_id]
                        vehicle_routes.append(current_route)
                        used_customers.add(cid)
                        break
    
    # Build output dataframe
    route_df = []
    for v_idx, route in enumerate(vehicle_routes):
        for seq, node_id in enumerate(route):
            route_df.append({
                'vehicle_id': vehicles.loc[v_idx, 'vehicle_id'],
                'sequence': seq,
                'node_id': node_id
            })
    
    route_df = pd.DataFrame(route_df)
    
    return route_df, total_distance, total_fixed_cost, len(customer_ids) - len(used_customers)

def main():
    nodes, edges, vehicles = load_data()
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    route_df, total_dist, total_fixed, uncovered_count = solve_vrp(nodes, edges, vehicles)
    
    # Save routes
    route_df.to_csv('submission/routes.csv', index=False)
    
    # Generate report
    report_lines = []
    report_lines.append("## VRP Solution Report")
    report_lines.append("")
    report_lines.append(f"Total Customers: {len(nodes[nodes['node_id'] != 'DEPOT'])}")
    report_lines.append(f"Uncovered Customers: {uncovered_count}")
    report_lines.append(f"Total Distance: {total_dist:.2f}")
    report_lines.append(f"Total Fixed Cost: {total_fixed}")
    report_lines.append(f"Total Cost: {total_dist + total_fixed:.2f}")
    report_lines.append("")
    report_lines.append("## Constraints Check")
    report_lines.append("- Capacity: Checked during construction.")
    report_lines.append("- Time Windows: Checked during construction.")
    report_lines.append("- Route Time: Checked during construction.")
    report_lines.append("")
    report_lines.append("## Routes")
    for vid, route in zip(vehicles['vehicle_id'], vehicle_routes):
        report_lines.append(f"Vehicle {vid}: {route}")
    
    report_content = '\n'.join(report_lines)
    with open('submission/report.md', 'w') as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
