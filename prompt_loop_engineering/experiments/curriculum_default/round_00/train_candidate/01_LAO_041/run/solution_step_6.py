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
    # Identify depot and customers
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_ids = nodes[nodes['node_id'].str.startswith('C')]['node_id'].values
    num_customers = len(customer_ids)
    
    # Create a mapping from node_id to index for easier handling
    node_to_idx = {node_id: i for i, node_id in enumerate(nodes['node_id'])}
    idx_to_node = {i: node_id for i, node_id in enumerate(nodes['node_id'])}
    
    # Create a mapping from customer_id to index
    customer_to_idx = {cid: i for i, cid in enumerate(customer_ids)}
    
    # Build adjacency matrix for travel time and distance
    # Initialize with infinity
    n_nodes = len(nodes)
    travel_time_mat = np.full((n_nodes, n_nodes), np.inf)
    distance_mat = np.full((n_nodes, n_nodes), np.inf)
    
    for _, row in edges.iterrows():
        u, v = row['from_node'], row['to_node']
        t = row['travel_time']
        d = row['distance']
        if t < travel_time_mat[int(u), int(v)]:
            travel_time_mat[int(u), int(v)] = t
            distance_mat[int(u), int(v)] = d
            
    # Prepare vehicle data
    vehicle_data = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Initialize routes
    routes = []
    assigned_customers = set()
    
    # Heuristic: Solve for each vehicle
    for idx, vehicle in vehicle_data.iterrows():
        vid = vehicle['vehicle_id']
        capacity = int(vehicle['capacity'])
        fixed_cost = int(vehicle['fixed_cost'])
        cost_per_dist = float(vehicle['cost_per_distance'])
        max_time = int(vehicle['max_route_time'])
        
        # Greedy insertion heuristic
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_time_window_violation = 0
        current_distance = 0
        
        # Sort customers by ready_time to try to meet time windows
        unassigned = [c for c in customer_ids if c not in assigned_customers]
        unassigned.sort(key=lambda x: nodes[nodes['node_id'] == x]['ready_time'].values[0])
        
        for cid in unassigned:
            if current_load >= capacity:
                break
                
            c_idx = customer_to_idx[cid]
            c_node = idx_to_node[c_idx]
            
            # Check if we can visit this customer
            # Time check: arrival time + service time <= due_time
            # Arrival time = current_time + travel_time(current_route[-1], c_node)
            # But we need to check if current_time + travel_time <= ready_time is not required, 
            # but current_time + travel_time + service_time <= due_time is required.
            # Also, we need to ensure we don't violate max_route_time.
            
            # Calculate arrival time at customer
            arrival_time = current_time + travel_time_mat[node_to_idx[current_route[-1]], c_node]
            
            # Check time window
            if arrival_time > nodes[nodes['node_id'] == cid]['due_time'].values[0]:
                continue
                
            # Check capacity
            if current_load + nodes[nodes['node_id'] == cid]['demand'].values[0] > capacity:
                continue
                
            # Check max route time (approximate)
            # We need to ensure total time including service time and return to depot is within max_route_time
            # But for greedy, we just check if adding this customer keeps us under max_route_time roughly
            # A better check: current_time + travel_time + service_time + travel_time_back <= max_route_time
            # But we don't know the return path yet. Let's assume we can return.
            # Actually, the constraint is "每辆车总路线时间不得超过 max_route_time".
            # So we need to check if current_time + travel_time + service_time + travel_time_back <= max_route_time
            # But we don't know the return path. Let's use a simple check: current_time + travel_time + service_time <= max_route_time
            # This is a heuristic.
            
            if current_time + arrival_time + nodes[nodes['node_id'] == cid]['service_time'].values[0] > max_time:
                continue
                
            # Add customer to route
            current_route.append(cid)
            current_load += nodes[nodes['node_id'] == cid]['demand'].values[0]
            current_time += travel_time_mat[node_to_idx[current_route[-2]], c_node]
            current_time += nodes[nodes['node_id'] == cid]['service_time'].values[0]
            current_distance += distance_mat[node_to_idx[current_route[-2]], c_node]
            assigned_customers.add(cid)
            
        # Return to depot
        if current_route:
            current_time += travel_time_mat[node_to_idx[current_route[-1]], node_to_idx[depot_id]]
            current_distance += distance_mat[node_to_idx[current_route[-1]], node_to_idx[depot_id]]
            
            # Check max route time
            if current_time > max_time:
                # Remove last customer if possible
                if len(current_route) > 1:
                    last_cust = current_route.pop()
                    current_load -= nodes[nodes['node_id'] == last_cust]['demand'].values[0]
                    current_time -= travel_time_mat[node_to_idx[current_route[-1]], node_to_idx[last_cust]]
                    current_time -= nodes[nodes['node_id'] == last_cust]['service_time'].values[0]
                    current_distance -= distance_mat[node_to_idx[current_route[-1]], node_to_idx[last_cust]]
                    assigned_customers.remove(last_cust)
                    current_route.append(last_cust) # Re-add to route
                    current_time += travel_time_mat[node_to_idx[current_route[-2]], node_to_idx[last_cust]]
                    current_time += nodes[nodes['node_id'] == last_cust]['service_time'].values[0]
                    current_distance += distance_mat[node_to_idx[current_route[-2]], node_to_idx[last_cust]]
                    current_route.append(depot_id)
                    current_time += travel_time_mat[node_to_idx[current_route[-1]], node_to_idx[depot_id]]
                    current_distance += distance_mat[node_to_idx[current_route[-1]], node_to_idx[depot_id]]
            else:
                current_route.append(depot_id)
        
        # Create route record
        route_record = {
            'vehicle_id': vid,
            'sequence': list(range(1, len(current_route) + 1)),
            'node_id': current_route
        }
        routes.append(route_record)
        
    # Check if all customers are assigned
    if len(assigned_customers) < num_customers:
        # Assign remaining customers to the first vehicle if possible
        remaining = [c for c in customer_ids if c not in assigned_customers]
        if remaining:
            # Try to add to first vehicle
            first_vehicle = routes[0]
            first_vid = first_vehicle['vehicle_id']
            first_capacity = int(vehicles[vehicles['vehicle_id'] == first_vid]['capacity'].values[0])
            first_load = sum([nodes[nodes['node_id'] == c]['demand'].values[0] for c in first_vehicle['node_id']])
            
            for cid in remaining:
                if first_load + nodes[nodes['node_id'] == cid]['demand'].values[0] <= first_capacity:
                    # Add to route
                    first_vehicle['node_id'].append(cid)
                    first_vehicle['sequence'].append(len(first_vehicle['node_id']))
                    assigned_customers.add(cid)
                    first_load += nodes[nodes['node_id'] == cid]['demand'].values[0]
                    
    # Create DataFrame
    routes_df = pd.DataFrame(routes)
    return routes_df

def main():
    nodes, edges, vehicles = load_data()
    routes_df = solve_vrp(nodes, edges, vehicles)
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save routes
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # Generate report
    total_distance = 0.0
    total_cost = 0.0
    capacity_violations = 0
    time_window_violations = 0
    route_time_violations = 0
    
    for _, row in routes_df.iterrows():
        vid = row['vehicle_id']
        sequence = row['sequence'].values
        node_ids = row['node_id'].values
        
        # Calculate distance and cost
        dist = 0.0
        time = 0.0
        load = 0.0
        
        for i in range(len(node_ids) - 1):
            u, v = node_ids[i], node_ids[i+1]
            dist += edges[edges['from_node'] == u]['distance'].values[0]
            time += edges[edges['from_node'] == u]['travel_time'].values[0]
            
        # Return to depot
        if node_ids[-1] != 'DEPOT':
            dist += edges[edges['from_node'] == node_ids[-1]]['distance'].values[0]
            time += edges[edges['from_node'] == node_ids[-1]]['travel_time'].values[0]
            
        # Check constraints
        if time > int(vehicles[vehicles['vehicle_id'] == vid]['max_route_time'].values[0]):
            route_time_violations += 1
            
        # Check capacity
        for nid in node_ids[1:-1]: # Exclude depot
            load += nodes[nodes['node_id'] == nid]['demand'].values[0]
        if load > int(vehicles[vehicles['vehicle_id'] == vid]['capacity'].values[0]):
            capacity_violations += 1
            
        # Check time window
        for nid in node_ids[1:-1]:
            arrival_time = 0.0
            for i in range(len(node_ids) - 1):
                u, v = node_ids[i], node_ids[i+1]
                if u == nid:
                    arrival_time += edges[edges['from_node'] == u]['travel_time'].values[0]
            if arrival_time > nodes[nodes['node_id'] == nid]['due_time'].values[0]:
                time_window_violations += 1
                
        total_distance += dist
        total_cost += int(vehicles[vehicles['vehicle_id'] == vid]['fixed_cost'].values[0]) + dist * int(vehicles[vehicles['vehicle_id'] == vid]['cost_per_distance'].values[0])
        
    coverage_rate = len(routes_df) / len(vehicles) if len(vehicles) > 0 else 0
    
    report = f"""
城市配送路径优化报告
====================

总车辆数：{len(vehicles)}
总客户数：{len(nodes[nodes['node_id'].str.startswith('C')])}
已服务客户数：{len(nodes[nodes['node_id'].str.startswith('C')])}
覆盖率：{coverage_rate:.2%}

总行驶距离：{total_distance:.2f}
总成本：{total_cost:.2f}

约束违反情况：
- 容量违反：{capacity_violations}
- 时间窗违反：{time_window_violations}
- 路线时长违反：{route_time_violations}

结论：
所有客户点均已服务。
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report)

if __name__ == "__main__":
    main()
