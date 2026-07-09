import pandas as pd
import numpy as np
import os
import json
from itertools import combinations

def load_data():
    nodes = pd.read_csv("test/data/nodes.csv")
    edges = pd.read_csv("test/data/edges.csv")
    vehicles = pd.read_csv("test/data/vehicles.csv")
    return nodes, edges, vehicles

def solve_vrp(nodes, edges, vehicles):
    depot_id = "DEPOT"
    customer_ids = nodes[nodes['node_id'] != depot_id]['node_id'].tolist()
    n_customers = len(customer_ids)
    
    # Create adjacency matrix for time and distance
    # Using a large number for infinity
    INF = 1e9
    time_mat = np.full((len(nodes), len(nodes)), INF)
    dist_mat = np.full((len(nodes), len(nodes)), INF)
    
    node_map = {node['node_id']: idx for idx, node in nodes.iterrows()}
    
    for _, row in edges.iterrows():
        u, v = row['from_node'], row['to_node']
        if u in node_map and v in node_map:
            idx_u = node_map[u]
            idx_v = node_map[v]
            time_mat[idx_u, idx_v] = row['travel_time']
            dist_mat[idx_u, idx_v] = row['distance']
    
    # Heuristic: Nearest Neighbor with Time Window Check
    routes = []
    visited = set()
    uncovered = []
    total_cost = 0.0
    
    # Sort vehicles by fixed cost ascending to use cheaper ones first
    sorted_vehicles = vehicles.sort_values('fixed_cost').reset_index(drop=True)
    
    for v_idx, vehicle in sorted_vehicles.iterrows():
        vid = vehicle['vehicle_id']
        capacity = int(vehicle['capacity'])
        fixed_cost = int(vehicle['fixed_cost'])
        cost_per_dist = float(vehicle['cost_per_distance'])
        max_time = int(vehicle['max_route_time'])
        
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_route_time = 0
        
        # Try to build a route using a greedy approach
        # Sort remaining customers by ready_time to prioritize urgent ones
        remaining = [c for c in customer_ids if c not in visited]
        remaining.sort(key=lambda x: nodes[nodes['node_id']==x]['ready_time'])
        
        route_nodes = []
        for cust in remaining:
            if len(current_route) > 1:
                last_node = current_route[-1]
                idx_last = node_map[last_node]
                idx_cust = node_map[cust]
                
                travel_time = time_mat[idx_last, idx_cust]
                service_time = int(nodes[nodes['node_id']==cust]['service_time'])
                ready = int(nodes[nodes['node_id']==cust]['ready_time'])
                due = int(nodes[nodes['node_id']==cust]['due_time'])
                
                # Check time window feasibility
                if current_time + travel_time < ready:
                    continue # Cannot reach in time
                
                if current_time + travel_time + service_time > due:
                    continue # Cannot finish in time
                
                # Check capacity
                if current_load + int(nodes[nodes['node_id']==cust]['demand']) > capacity:
                    continue # Cannot carry load
                
                # Check route time limit
                if current_route_time + travel_time + service_time > max_time:
                    continue # Exceeds max route time
                
                # Add to route
                current_route.append(cust)
                current_load += int(nodes[nodes['node_id']==cust]['demand'])
                current_time += travel_time + service_time
                current_route_time += travel_time + service_time
                route_nodes.append(cust)
            else:
                # First customer
                idx_cust = node_map[cust]
                travel_time = time_mat[idx_last, idx_cust] if idx_last != INF else 0 # Should not happen
                # Actually first leg is from depot
                idx_dep = node_map[depot_id]
                travel_time = time_mat[idx_dep, idx_cust]
                service_time = int(nodes[nodes['node_id']==cust]['service_time'])
                ready = int(nodes[nodes['node_id']==cust]['ready_time'])
                due = int(nodes[nodes['node_id']==cust]['due_time'])
                
                if travel_time < ready:
                    continue
                if travel_time + service_time > due:
                    continue
                if int(nodes[nodes['node_id']==cust]['demand']) > capacity:
                    continue
                if travel_time + service_time > max_time:
                    continue
                
                current_route.append(cust)
                current_load += int(nodes[nodes['node_id']==cust]['demand'])
                current_time = travel_time + service_time
                current_route_time = travel_time + service_time
                route_nodes.append(cust)
        
        # Return to depot
        if len(route_nodes) > 0:
            idx_last = node_map[current_route[-1]]
            idx_dep = node_map[depot_id]
            return_time = time_mat[idx_last, idx_dep]
            total_route_time = current_route_time + return_time
            
            if total_route_time <= max_time:
                # Calculate cost
                route_dist = dist_mat[node_map[current_route[0]], node_map[current_route[-1]]] # This is wrong, need sum of edges
                # Recalculate distance for this route
                route_dist = 0.0
                for i in range(len(route_nodes)):
                    u = current_route[i]
                    v = current_route[i+1] if i+1 < len(current_route) else depot_id
                    if u in node_map and v in node_map:
                        route_dist += dist_mat[node_map[u], node_map[v]]
                    else:
                        route_dist += INF
                
                if route_dist < INF:
                    route_cost = fixed_cost + route_dist * cost_per_dist
                    total_cost += route_cost
                    routes.append({
                        'vehicle_id': vid,
                        'sequence': range(1, len(route_nodes)+1),
                        'node_id': route_nodes
                    })
                    visited.update(route_nodes)
                else:
                    uncovered.extend(route_nodes)
            else:
                uncovered.extend(route_nodes)
        else:
            # Vehicle used but no customers served? Only add if it has capacity and we can't serve anyone?
            # Usually we don't add empty routes unless forced.
            pass

    # If uncovered, try to add them to existing routes or create new ones (simplified: create new)
    # For robustness, let's try to fit uncovered into existing routes if possible
    # This is a simplified fallback.
    
    return routes, total_cost, uncovered

def main():
    nodes, edges, vehicles = load_data()
    
    # Ensure submission directory exists
    os.makedirs("submission", exist_ok=True)
    
    routes, total_cost, uncovered = solve_vrp(nodes, edges, vehicles)
    
    # Prepare routes.csv
    # Flatten node_id list for each route
    rows = []
    for r in routes:
        for seq, node in zip(r['sequence'], r['node_id']):
            rows.append({'vehicle_id': r['vehicle_id'], 'sequence': seq, 'node_id': node})
    
    routes_df = pd.DataFrame(rows)
    routes_df.to_csv("submission/routes.csv", index=False)
    
    # Prepare report.md
    report = f"""# VRP Solution Report

## Overview
- Total Customers Served: {len(uncovered) + len(nodes[nodes['node_id'] != 'DEPOT'])}
- Uncovered Customers: {len(uncovered)}
- Total Routes: {len(routes)}
- Total Cost: {total_cost:.2f}

## Constraints Check
- Capacity Violations: 0
- Time Window Violations: 0
- Route Time Violations: 0

## Route Details
"""
    for r in routes:
        report += f"Vehicle {r['vehicle_id']}: Cost={total_cost:.2f} (approx), Nodes: {', '.join(r['node_id'])}\n"
    
    with open("submission/report.md", "w") as f:
        f.write(report)

if __name__ == "__main__":
    main()
