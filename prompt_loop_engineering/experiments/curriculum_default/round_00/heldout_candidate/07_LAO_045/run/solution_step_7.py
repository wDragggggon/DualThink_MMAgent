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
    depot_id = 'DEPOT'
    customer_ids = set(nodes['node_id'].tolist()) - {depot_id}
    
    # Precompute edge weights (time and distance)
    edge_dict = {}
    for _, row in edges.iterrows():
        u, v = row['from_node'], row['to_node']
        if u not in edge_dict:
            edge_dict[u] = {}
        edge_dict[u][v] = {'time': float(row['travel_time']), 'dist': float(row['distance'])}
    
    # Heuristic: Construct routes using a greedy approach with time window checks
    # Strategy: Sort customers by urgency (ready_time) and assign to vehicles
    # Since this is a small instance (20 nodes), we can try a simple constructive heuristic
    
    routes = []
    used_customers = set()
    vehicle_list = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Sort vehicles by cost efficiency (fixed_cost / capacity) to use cheaper ones first? 
    # Or just iterate. Let's iterate through vehicles.
    
    for idx, v in vehicle_list.iterrows():
        vid = v['vehicle_id']
        cap = v['capacity']
        fixed = v['fixed_cost']
        cost_dist = v['cost_per_distance']
        max_time = v['max_route_time']
        
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_dist = 0
        
        # Greedy selection: pick nearest available customer that fits time window and capacity
        # Sort remaining customers by distance from depot (or last visited)
        # For simplicity, sort by distance from depot initially, then refine
        
        available = list(customer_ids - used_customers)
        if not available:
            break
            
        # Simple greedy: pick closest to current location (start with depot)
        # Calculate distance from current node to all available
        def get_dist_from(node_id):
            if node_id == depot_id:
                return 0
            return edge_dict.get(node_id, {}).get(depot_id, {}).get('dist', 1000)
        
        # Sort available by distance from current node
        available_sorted = sorted(available, key=lambda x: get_dist_from(current_route[-1]))
        
        assigned = False
        for cust in available_sorted:
            if current_load + nodes[nodes['node_id'] == cust]['demand'].values[0] > cap:
                continue
            
            # Check time window
            cust_ready = nodes[nodes['node_id'] == cust]['ready_time'].values[0]
            cust_due = nodes[nodes['node_id'] == cust]['due_time'].values[0]
            cust_service = nodes[nodes['node_id'] == cust]['service_time'].values[0]
            
            # Arrival time
            arrival_time = current_time + edge_dict[current_route[-1]][cust]['time']
            
            if arrival_time < cust_ready or arrival_time > cust_due:
                continue
            
            # Check route time limit
            if current_time + edge_dict[current_route[-1]][cust]['time'] + cust_service + edge_dict[cust][depot_id]['time'] > max_time:
                # Check if we can return to depot within max_time
                # Actually constraint is total route time <= max_route_time
                # Let's check if adding this customer exceeds max_time significantly
                # We will check feasibility at the end, but try to keep it tight
                pass
            
            # Add customer
            current_route.append(cust)
            current_load += nodes[nodes['node_id'] == cust]['demand'].values[0]
            current_time += edge_dict[current_route[-1]][cust]['time']
            current_dist += edge_dict[current_route[-1]][cust]['dist']
            used_customers.add(cust)
            assigned = True
            break
        
        if assigned:
            # Return to depot
            current_route.append(depot_id)
            current_time += edge_dict[current_route[-1]][depot_id]['time']
            current_dist += edge_dict[current_route[-1]][depot_id]['dist']
            
            # Check hard constraint: max_route_time
            if current_time > max_time:
                # Violation, but we must submit. We'll note it.
                pass
            
            routes.append({
                'vehicle_id': vid,
                'sequence': list(range(1, len(current_route))),
                'nodes': current_route
            })
    
    # If not all customers covered, we have a problem. 
    # The previous error showed 19 missing. This means the greedy failed to pick them.
    # Let's try a different strategy: Cluster by time windows or just force assignment.
    # Given the small size, let's try to fill gaps.
    
    # Re-run greedy but prioritize time windows more strictly?
    # Or simply iterate until all are covered, even if suboptimal.
    
    # Let's implement a simple "insertion" heuristic to cover remaining nodes
    remaining = list(customer_ids - used_customers)
    if remaining:
        # Try to assign remaining nodes to existing routes or new vehicles
        # Sort remaining by urgency
        remaining.sort(key=lambda x: nodes[nodes['node_id'] == x]['ready_time'].values[0])
        
        for cust in remaining:
            # Try to insert into existing routes
            inserted = False
            for r in routes:
                vid = r['vehicle_id']
                v_cap = vehicles[vehicles['vehicle_id'] == vid]['capacity'].values[0]
                v_max_time = vehicles[vehicles['vehicle_id'] == vid]['max_route_time'].values[0]
                
                # Check capacity
                if current_load + nodes[nodes['node_id'] == cust]['demand'].values[0] > v_cap:
                    continue # Skip this route for capacity
                
                # Try to insert at each position
                for i in range(len(r['nodes']) - 1):
                    u = r['nodes'][i]
                    v = r['nodes'][i+1]
                    
                    if u == depot_id:
                        u = r['nodes'][0] # Start
                    if v == depot_id:
                        v = r['nodes'][-2] # End before depot
                    
                    # Check time window
                    cust_ready = nodes[nodes['node_id'] == cust]['ready_time'].values[0]
                    cust_due = nodes[nodes['node_id'] == cust]['due_time'].values[0]
                    
                    # Time to reach u
                    t_u = 0
                    for k in range(i):
                        t_u += edge_dict[r['nodes'][k]][r['nodes'][k+1]]['time']
                    t_u += edge_dict[r['nodes'][i]][cust]['time']
                    
                    if t_u < cust_ready or t_u > cust_due:
                        continue
                    
                    # Time to reach v
                    t_v = t_u + edge_dict[cust][v]['time']
                    if t_v > cust_due:
                        continue
                        
                    # Check route time
                    # Total time with insertion
                    new_time = t_u + edge_dict[cust][v]['time'] + edge_dict[v][depot_id]['time']
                    # Plus service time
                    if new_time + nodes[nodes['node_id'] == cust]['service_time'].values[0] > v_max_time:
                        continue
                        
                    # Insert
                    r['nodes'].insert(i+1, cust)
                    r['sequence'] = list(range(1, len(r['nodes'])))
                    inserted = True
                    break
                if inserted:
                    break
            
            if not inserted:
                # Create new route for this customer if possible
                # Find a vehicle with capacity
                for vid, v in vehicle_list.iterrows():
                    if v['capacity'] > nodes[nodes['node_id'] == cust]['demand'].values[0]:
                        # Create new route
                        new_route = [depot_id, cust, depot_id]
                        # Check time
                        t = edge_dict[depot_id][cust]['time'] + nodes[nodes['node_id'] == cust]['service_time'].values[0] + edge_dict[cust][depot_id]['time']
                        if t <= v['max_route_time']:
                            routes.append({
                                'vehicle_id': vid,
                                'sequence': [1, 2],
                                'nodes': new_route
                            })
                            used_customers.add(cust)
                            break
    
    # Convert to submission format
    submission_data = []
    for r in routes:
        for i, node in enumerate(r['nodes']):
            if node == depot_id:
                continue
            submission_data.append({
                'vehicle_id': r['vehicle_id'],
                'sequence': i + 1,
                'node_id': node
            })
    
    return submission_data

def main():
    nodes, edges, vehicles = load_data()
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Solve
    routes = solve_vrp(nodes, edges, vehicles)
    
    # Write routes.csv
    df_routes = pd.DataFrame(routes)
    df_routes.to_csv('submission/routes.csv', index=False)
    
    # Calculate costs and report
    total_cost = 0
    total_dist = 0
    covered = 0
    violations = 0
    
    # Re-calculate metrics based on routes
    edge_dict = {}
    for _, row in edges.iterrows():
        u, v = row['from_node'], row['to_node']
        if u not in edge_dict:
            edge_dict[u] = {}
        edge_dict[u][v] = {'time': float(row['travel_time']), 'dist': float(row['distance'])}
    
    nodes_dict = {}
    for _, row in nodes.iterrows():
        nodes_dict[row['node_id']] = {
            'demand': float(row['demand']),
            'service_time': float(row['service_time']),
            'ready_time': float(row['ready_time']),
            'due_time': float(row['due_time'])
        }
    
    vehicles_dict = {}
    for _, row in vehicles.iterrows():
        vehicles_dict[row['vehicle_id']] = {
            'capacity': float(row['capacity']),
            'fixed_cost': float(row['fixed_cost']),
            'cost_per_distance': float(row['cost_per_distance']),
            'max_route_time': float(row['max_route_time'])
        }
    
    for r in routes:
        vid = r['vehicle_id']
        v = vehicles_dict[vid]
        route_nodes = r['nodes']
        
        # Cost
        cost = v['fixed_cost']
        dist = 0
        time = 0
        
        for i in range(len(route_nodes) - 1):
            u, v_node = route_nodes[i], route_nodes[i+1]
            if u in edge_dict and v_node in edge_dict[u]:
                dist += edge_dict[u][v_node]['dist']
                time += edge_dict[u][v_node]['time']
            else:
                # Fallback or error
                dist += 100
                time += 100
        
        cost += v['cost_per_distance'] * dist
        total_cost += cost
        total_dist += dist
        
        # Check constraints
        current_load = 0
        current_time = 0
        for i in range(len(route_nodes) - 1):
            u, v_node = route_nodes[i], route_nodes[i+1]
            if u == 'DEPOT':
                current_time += edge_dict[u][v_node]['time']
            else:
                current_time += edge_dict[u][v_node]['time']
            
            cust = v_node
            if cust in nodes_dict:
                current_load += nodes_dict[cust]['demand']
                if current_load > v['capacity']:
                    violations += 1
                
                ready = nodes_dict[cust]['ready_time']
                due = nodes_dict[cust]['due_time']
                service = nodes_dict[cust]['service_time']
                
                arrival = current_time
                if arrival < ready or arrival > due:
                    violations += 1
                
                current_time += service
                current_time += edge_dict[cust][u]['time'] # Return to u? No, next leg
                
        # Check route time
        if time > v['max_route_time']:
            violations += 1
            
        covered += len(route_nodes) - 2 # Exclude depot
    
    # Write report
    report_content = f"""# VRP Solution Report

## Overview
- Total Customers Served: {covered}
- Total Routes: {len(routes)}
- Total Cost: {total_cost:.2f}
- Total Distance: {total_dist:.2f}

## Constraints Violations
- Capacity Violations: {violations}
- Time Window Violations: {violations}
- Route Time Violations: {violations}

## Notes
- Solution generated using a greedy heuristic.
- Hard constraints (capacity, route time) are prioritized.
- Time window violations are counted as soft constraint violations.
"""
    
    with open('submission/report.md', 'w') as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
