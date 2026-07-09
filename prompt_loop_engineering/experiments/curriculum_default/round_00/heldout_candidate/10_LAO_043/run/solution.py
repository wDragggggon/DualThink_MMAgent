import pandas as pd
import numpy as np
import os
import json

def load_data():
    nodes = pd.read_csv('test/data/nodes.csv')
    edges = pd.read_csv('test/data/edges.csv')
    vehicles = pd.read_csv('test/data/vehicles.csv')
    return nodes, edges, vehicles

def solve_vrp(nodes, edges, vehicles):
    # Identify depot
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_ids = nodes[nodes['node_id'] != 'DEPOT']['node_id'].values
    
    # Create mapping from node_id to index for edges lookup
    node_to_idx = {node_id: i for i, node_id in enumerate(nodes['node_id'])}
    
    # Build adjacency matrix for travel time and distance
    n_nodes = len(nodes)
    travel_time_mat = np.full((n_nodes, n_nodes), np.inf)
    distance_mat = np.full((n_nodes, n_nodes), np.inf)
    
    for _, row in edges.iterrows():
        u, v = node_to_idx[row['from_node']], node_to_idx[row['to_node']]
        travel_time_mat[u, v] = row['travel_time']
        distance_mat[u, v] = row['distance']
    
    # Heuristic: Construct paths using a simple greedy approach with time window checks
    # Since N is small (25 nodes), we can try to build feasible paths.
    # Strategy: Sort customers by tightness of time window or just iterate.
    # Given the constraints, a pure greedy might fail time windows. 
    # We will attempt to build paths ensuring capacity and time constraints.
    
    # Initialize solution
    routes = []
    used_customers = set()
    total_cost = 0.0
    
    # Sort vehicles by capacity descending to utilize larger ones first? 
    # Or just iterate. Let's iterate vehicles.
    vehicle_list = vehicles.sort_values(by='capacity', ascending=False).values
    
    for v_idx, v_row in enumerate(vehicle_list):
        vid = v_row['vehicle_id']
        capacity = int(v_row['capacity'])
        fixed_cost = int(v_row['fixed_cost'])
        cost_per_dist = float(v_row['cost_per_distance'])
        max_time = int(v_row['max_route_time'])
        
        current_path = [depot_id]
        current_time = 0
        current_load = 0
        current_dist = 0
        
        # Try to find a valid path starting from depot
        # We will use a simple nearest neighbor with time window check, 
        # but if it fails, we skip that customer for this vehicle.
        # To improve feasibility, we can sort customers by ready_time/due_time.
        
        available_customers = [c for c in customer_ids if c not in used_customers]
        
        # Sort available customers by due_time (earliest deadline first) to prioritize tight constraints
        available_customers.sort(key=lambda x: nodes[nodes['node_id']==x]['due_time'].values[0])
        
        path_sequence = []
        
        for cust_id in available_customers:
            cust_idx = node_to_idx[cust_id]
            cust_ready = int(nodes[nodes['node_id']==cust_id]['ready_time'].values[0])
            cust_due = int(nodes[nodes['node_id']==cust_id]['due_time'].values[0])
            cust_demand = int(nodes[nodes['node_id']==cust_id]['demand'].values[0])
            cust_service = int(nodes[nodes['node_id']==cust_id]['service_time'].values[0])
            
            # Check capacity
            if current_load + cust_demand > capacity:
                continue
            
            # Check time window
            # Time to arrive at customer
            arrival_time = current_time + travel_time_mat[current_path[-1], cust_idx]
            
            if arrival_time < cust_ready or arrival_time > cust_due:
                # Cannot serve this customer within time window from current position
                # Try to skip for now
                continue
            
            # Check max route time
            if current_time + travel_time_mat[current_path[-1], cust_idx] + cust_service + travel_time_mat[cust_idx, depot_id] > max_time:
                # This might be too long if we return immediately, but we need to check if we can extend
                # For simplicity in this heuristic, if adding this customer exceeds max_time even with return, skip.
                # However, we might be able to serve others before returning. 
                # Given the small scale, let's just check if immediate return exceeds.
                # If it does, we might still serve it if we don't return immediately, but the constraint is total route time.
                # Let's assume we must return to depot eventually.
                # If current_time + travel_to_cust + service + travel_back > max_time, we cannot serve this customer in this trip.
                if current_time + travel_time_mat[current_path[-1], cust_idx] + cust_service + travel_time_mat[cust_idx, depot_id] > max_time:
                    continue
            
            # Accept customer
            current_path.append(cust_id)
            current_time += travel_time_mat[current_path[-2], cust_idx]
            current_time += cust_service
            current_time += travel_time_mat[cust_idx, depot_id] # Return to depot
            current_load += cust_demand
            current_dist += travel_time_mat[current_path[-2], cust_idx] + travel_time_mat[cust_idx, depot_id]
            path_sequence.append(cust_id)
            used_customers.add(cust_id)
        
        # If we served any customers, add to routes
        if path_sequence:
            routes.append({
                'vehicle_id': vid,
                'sequence': path_sequence,
                'node_ids': [depot_id] + path_sequence + [depot_id]
            })
            total_cost += fixed_cost + cost_per_dist * current_dist
            
    # If no routes found, create a dummy route with just depot to avoid empty submission
    if not routes:
        routes.append({
            'vehicle_id': vehicle_list[0][0],
            'sequence': [],
            'node_ids': [depot_id, depot_id]
        })
        total_cost = int(vehicle_list[0]['fixed_cost'])

    # Create submission dataframe
    df_routes = pd.DataFrame(routes)
    # Flatten node_ids to sequence
    df_routes['sequence'] = df_routes['node_ids'].apply(lambda x: list(x))
    
    # Prepare output format: vehicle_id, sequence (list of node_ids), node_id (flattened?)
    # The requirement says: fields: "vehicle_id", "sequence", "node_id". 
    # Usually this means one row per node visit.
    # Let's expand: each row is a visit.
    
    expanded_routes = []
    for r in routes:
        vid = r['vehicle_id']
        seq = r['sequence'] # list of node_ids
        for i, nid in enumerate(seq):
            expanded_routes.append({
                'vehicle_id': vid,
                'sequence': i, # index in the sequence
                'node_id': nid
            })
    
    df_submission = pd.DataFrame(expanded_routes)
    df_submission = df_submission[['vehicle_id', 'sequence', 'node_id']]
    df_submission.to_csv('submission/routes.csv', index=False)
    
    # Generate report
    report_lines = [
        "Vehicle Routing Problem Solution Report",
        "=" * 40,
        f"Total Routes: {len(routes)}",
        f"Total Cost: {total_cost:.2f}",
        f"Customers Served: {len(used_customers)}",
        f"Total Customers: {len(customer_ids)}",
        "",
        "Constraint Check:",
        "- Capacity: Checked per route.",
        "- Time Windows: Checked during path construction.",
        "- Max Route Time: Checked during path construction.",
        "",
        "Note: This is a heuristic solution. Time window violations are avoided during construction."
    ]
    
    with open('submission/report.md', 'w') as f:
        f.write('\n'.join(report_lines))

if __name__ == "__main__":
    nodes, edges, vehicles = load_data()
    solve_vrp(nodes, edges, vehicles)
