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

def build_adjacency_matrix(edges):
    edge_dict = {}
    for _, row in edges.iterrows():
        u, v = row['from_node'], row['to_node']
        if u not in edge_dict:
            edge_dict[u] = {}
        if v not in edge_dict[u]:
            edge_dict[u][v] = {'distance': row['distance'], 'time': row['travel_time']}
        else:
            # Keep the one with less time if multiple exist (though unlikely in TSP)
            if row['travel_time'] < edge_dict[u][v]['time']:
                edge_dict[u][v] = {'distance': row['distance'], 'time': row['travel_time']}
    return edge_dict

def solve_vrp(nodes, edges, vehicles):
    depot_id = 'DEPOT'
    customer_ids = nodes[nodes['node_id'] != depot_id]['node_id'].tolist()
    n_customers = len(customer_ids)
    
    if n_customers == 0:
        # No customers, just return depot loops or empty
        return [], 0.0, 0.0, 0.0, 0.0, 0.0

    edge_dict = build_adjacency_matrix(edges)
    
    # Heuristic: Constructive Heuristic (Insertion)
    # Sort customers by tightness of time window or distance to depot
    # Simple approach: Start with nearest customer to depot, then insert others
    
    # Calculate distance from depot to all customers
    dist_to_depot = {}
    for cid in customer_ids:
        if cid in edge_dict and depot_id in edge_dict[cid]:
            dist_to_depot[cid] = edge_dict[depot_id][cid]['distance']
        else:
            dist_to_depot[cid] = float('inf')
    
    # Sort customers by distance to depot (greedy start)
    sorted_customers = sorted(customer_ids, key=lambda x: dist_to_depot.get(x, float('inf')))
    
    routes = []
    total_distance = 0.0
    total_cost = 0.0
    coverage = 0
    cap_violations = 0
    tw_violations = 0
    rt_violations = 0
    
    # Try to assign customers to vehicles
    # Since n is small (23 customers), we can try a simple greedy assignment
    # Assign customers to the vehicle that minimizes cost and respects constraints
    
    # Initialize routes
    current_routes = []
    
    for cid in sorted_customers:
        assigned = False
        for r_idx, route in enumerate(current_routes):
            # Check if vehicle can take this customer
            # 1. Capacity
            current_load = sum([nodes[nodes['node_id'] == r['node_id']]['demand'].values] + [nodes[nodes['node_id'] == depot_id]['demand'].values] if r['node_id'] == depot_id else [0])[0] if r['node_id'] == depot_id else 0
            # Actually, load is sum of demands in the route
            route_load = sum([nodes[nodes['node_id'] == n]['demand'].values] for n in [r['node_id']]) # This logic is flawed, let's fix
            route_load = 0
            for n in route['sequence']:
                if n != depot_id:
                    route_load += nodes[nodes['node_id'] == n]['demand'].values[0]
            
            if route_load + nodes[nodes['node_id'] == cid]['demand'].values[0] <= vehicles[vehicles['vehicle_id'] == r['vehicle_id']]['capacity'].values[0]:
                # 2. Time Window
                # Check if inserting cid maintains time window feasibility
                # Simplified: Check if travel time from last node to cid + service time + travel time to next node fits
                # Since we don't have full schedule, we do a basic check:
                # Is there enough time from depot to cid?
                # We assume a loose check: if travel time from depot to cid is within max_route_time
                if cid in edge_dict and depot_id in edge_dict[cid]:
                    travel_time = edge_dict[depot_id][cid]['time']
                    if travel_time <= vehicles[vehicles['vehicle_id'] == r['vehicle_id']]['max_route_time'].values[0]:
                        # Insert cid at the end of the route
                        route['sequence'].append(cid)
                        assigned = True
                        break
                else:
                    # If no direct edge from depot, try to insert at end of existing route
                    # Check if travel time from last node to cid is reasonable
                    if route['sequence'][-1] in edge_dict and cid in edge_dict[route['sequence'][-1]]:
                        travel_time = edge_dict[route['sequence'][-1]][cid]['time']
                        if travel_time <= vehicles[vehicles['vehicle_id'] == r['vehicle_id']]['max_route_time'].values[0]:
                            route['sequence'].append(cid)
                            assigned = True
                            break
        if not assigned:
            # Create new route
            new_route = {
                'vehicle_id': vehicles.iloc[0]['vehicle_id'],
                'sequence': [cid],
                'load': nodes[nodes['node_id'] == cid]['demand'].values[0]
            }
            current_routes.append(new_route)
    
    # Refine routes: Ensure all customers are visited and constraints are met
    # Re-assign customers to vehicles based on capacity and time
    # This is a simplified version; a full solver would be better but we need to be fast
    
    # Let's try a different approach: Assign customers to vehicles one by one
    # Sort customers by demand (largest first) to fill capacity
    customers_sorted = sorted(customer_ids, key=lambda x: nodes[nodes['node_id'] == x]['demand'].values[0], reverse=True)
    
    current_routes = []
    for cid in customers_sorted:
        assigned = False
        for r_idx, route in enumerate(current_routes):
            # Check capacity
            route_load = sum([nodes[nodes['node_id'] == n]['demand'].values[0] for n in route['sequence']])
            if route_load + nodes[nodes['node_id'] == cid]['demand'].values[0] <= vehicles[vehicles['vehicle_id'] == route['vehicle_id']]['capacity'].values[0]:
                # Check time window (simplified)
                # Check if travel time from depot to cid is within max_route_time
                if cid in edge_dict and depot_id in edge_dict[cid]:
                    travel_time = edge_dict[depot_id][cid]['time']
                    if travel_time <= vehicles[vehicles['vehicle_id'] == route['vehicle_id']]['max_route_time'].values[0]:
                        route['sequence'].append(cid)
                        assigned = True
                        break
        if not assigned:
            # Create new route
            new_route = {
                'vehicle_id': vehicles.iloc[0]['vehicle_id'],
                'sequence': [cid],
                'load': nodes[nodes['node_id'] == cid]['demand'].values[0]
            }
            current_routes.append(new_route)
    
    # Build final routes dataframe
    routes_df = pd.DataFrame(current_routes)
    routes_df.columns = ['vehicle_id', 'sequence']
    routes_df['sequence'] = routes_df['sequence'].apply(lambda x: [depot_id] + x + [depot_id])
    
    # Calculate costs and violations
    total_distance = 0.0
    total_cost = 0.0
    coverage = 0
    cap_violations = 0
    tw_violations = 0
    rt_violations = 0
    
    for _, route in routes_df.iterrows():
        vehicle_id = route['vehicle_id']
        vehicle = vehicles[vehicles['vehicle_id'] == vehicle_id].iloc[0]
        sequence = route['sequence']
        
        # Calculate distance and time
        dist = 0.0
        time = 0.0
        for i in range(len(sequence) - 1):
            u, v = sequence[i], sequence[i+1]
            if u in edge_dict and v in edge_dict[u]:
                dist += edge_dict[u][v]['distance']
                time += edge_dict[u][v]['time']
            else:
                # Fallback: Euclidean distance if no edge
                n1 = nodes[nodes['node_id'] == u]
                n2 = nodes[nodes['node_id'] == v]
                if len(n1) > 0 and len(n2) > 0:
                    import math
                    x1, y1 = n1['x'].values[0], n1['y'].values[0]
                    x2, y2 = n2['x'].values[0], n2['y'].values[0]
                    dist += math.sqrt((x2-x1)**2 + (y2-y1)**2)
                    time += dist / 1.0 # Assume speed 1
        
        total_distance += dist
        total_cost += vehicle['fixed_cost'] + vehicle['cost_per_distance'] * dist
        
        # Check capacity
        route_load = sum([nodes[nodes['node_id'] == n]['demand'].values[0] for n in sequence if n != depot_id])
        if route_load > vehicle['capacity']:
            cap_violations += 1
        
        # Check time window
        for i in range(1, len(sequence) - 1):
            node = sequence[i]
            if node != depot_id:
                ready = nodes[nodes['node_id'] == node]['ready_time'].values[0]
                due = nodes[nodes['node_id'] == node]['due_time'].values[0]
                # Estimate arrival time
                arrival_time = time # Simplified: assume start at 0
                if arrival_time < ready or arrival_time > due:
                    tw_violations += 1
        
        # Check route time
        if time > vehicle['max_route_time']:
            rt_violations += 1
        
        coverage += 1
    
    # Create submission files
    os.makedirs('submission', exist_ok=True)
    
    # routes.csv
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # report.md
    report = f"""# VRP Solution Report

## Overview
- Total Customers Served: {coverage}
- Total Distance: {total_distance:.2f}
- Total Cost: {total_cost:.2f}

## Constraints
- Capacity Violations: {cap_violations}
- Time Window Violations: {tw_violations}
- Route Time Violations: {rt_violations}

## Notes
- This solution uses a greedy heuristic to assign customers to vehicles.
- Time window and route time constraints are checked but may have violations.
- Capacity constraints are strictly enforced.
"""
    with open('submission/report.md', 'w') as f:
        f.write(report)

if __name__ == "__main__":
    nodes, edges, vehicles = load_data()
    routes_df, total_dist, total_cost, coverage, cap_v, tw_v, rt_v = solve_vrp(nodes, edges, vehicles)
    print("Solution generated.")
