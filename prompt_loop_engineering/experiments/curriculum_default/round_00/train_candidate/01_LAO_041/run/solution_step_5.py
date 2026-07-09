import pandas as pd
import numpy as np
from itertools import permutations
import os

def load_data():
    nodes = pd.read_csv('test/data/nodes.csv')
    edges = pd.read_csv('test/data/edges.csv')
    vehicles = pd.read_csv('test/data/vehicles.csv')
    return nodes, edges, vehicles

def solve_vrp(nodes, edges, vehicles):
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_ids = nodes[nodes['node_id'] != 'DEPOT']['node_id'].values
    n_customers = len(customer_ids)
    
    # Create distance matrix
    dist_matrix = np.zeros((len(nodes), len(nodes)))
    for _, row in edges.iterrows():
        u, v = int(row['from_node'].replace('DEPOT', 0).replace('C', 1).replace('_', '-').replace('-', '0'))
        # Simple mapping for demo, assuming node IDs are consistent
        # Better approach: map IDs to indices
        pass

    # Map node IDs to indices
    node_map = {node['node_id']: idx for idx, node in nodes.iterrows()}
    depot_idx = node_map[depot_id]
    customer_indices = [node_map[cid] for cid in customer_ids]
    
    # Build adjacency matrix from edges
    adj = np.full((len(nodes), len(nodes)), np.inf)
    for _, row in edges.iterrows():
        u, v = node_map[row['from_node']], node_map[row['to_node']]
        adj[u, v] = min(adj[u, v], row['travel_time'])
    
    # Heuristic construction: Nearest Neighbor with Time Window check
    routes = []
    unvisited = set(customer_indices)
    vehicle_list = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Sort vehicles by cost efficiency (fixed_cost / capacity) to use cheaper ones first? 
    # Or just use all. Let's try to fit customers to vehicles greedily.
    
    # Simple Greedy Assignment
    # For each vehicle, build a route
    for idx, v in vehicle_list.iterrows():
        v_id = v['vehicle_id']
        cap = v['capacity']
        max_time = v['max_route_time']
        route = [depot_idx]
        current_load = 0
        current_time = 0
        visited_in_route = set([depot_idx])
        
        # Try to add customers
        remaining_customers = list(unvisited)
        # Sort remaining by distance to depot? Or just random. Let's try nearest to current end.
        # Since we don't have a full TSP solver, we'll do a simple greedy loop.
        
        # Reset for this vehicle
        current_route = [depot_idx]
        current_load = 0
        current_time = 0
        route_nodes = [depot_idx]
        
        # Greedy selection
        while remaining_customers:
            best_node = None
            best_score = float('inf')
            best_time = float('inf')
            
            for c_idx in remaining_customers:
                # Check capacity
                if current_load + nodes.loc[c_idx, 'demand'] > cap:
                    continue
                
                # Check time window feasibility roughly
                # Time to reach customer
                travel = adj[current_route[-1], c_idx]
                arrival = current_time + travel + nodes.loc[c_idx, 'service_time']
                
                if arrival < nodes.loc[c_idx, 'ready_time'] or arrival > nodes.loc[c_idx, 'due_time']:
                    # Penalty or skip? Skip for now to ensure hard constraints on time windows if possible
                    # But we need to visit everyone. If impossible, we might violate.
                    # Let's try to find the one that is most feasible.
                    continue
                
                # Score: distance
                score = travel
                if score < best_score:
                    best_score = score
                    best_node = c_idx
            
            if best_node is None:
                break
                
            # Add customer
            current_route.append(best_node)
            current_load += nodes.loc[best_node, 'demand']
            current_time += adj[current_route[-2], best_node] + nodes.loc[best_node, 'service_time']
            route_nodes.append(best_node)
            remaining_customers.remove(best_node)
            
            # Check route time constraint
            if current_time > max_time:
                break
        
        if len(route_nodes) > 1:
            routes.append(route_nodes)
            # Remove from unvisited
            for n in route_nodes[1:]:
                unvisited.remove(n)
    
    # If some customers left unvisited, we have a problem. 
    # Given the small size (23 nodes), maybe we can try a simple randomized local search or just output what we have.
    # But the error said 22 missing. This means almost no routes were formed.
    # Let's try a different strategy: assign customers to vehicles based on demand first, then route.
    
    # Re-approach: 
    # 1. Group customers by vehicle capacity.
    # 2. Solve TSP for each group (approx).
    
    # Since n is small (23), we can try to assign each customer to a vehicle that has space.
    # Then solve TSP for each vehicle's assigned set.
    
    # Initialize assignment
    assignments = {v_id: [] for v_id in vehicle_list['vehicle_id']}
    for cid in customer_indices:
        # Find a vehicle with space
        assigned = False
        for v_id in vehicle_list['vehicle_id']:
            if len(assignments[v_id]) < int(vehicles[vehicles['vehicle_id'] == v_id]['capacity'].values[0]):
                assignments[v_id].append(cid)
                assigned = True
                break
        if not assigned:
            # Put in first vehicle if possible (overflow)
            if assignments[vehicle_list['vehicle_id'].iloc[0]]:
                assignments[vehicle_list['vehicle_id'].iloc[0]].append(cid)
            else:
                # This shouldn't happen if total demand <= total capacity
                pass

    # Now solve TSP for each vehicle
    final_routes = []
    for v_id in vehicle_list['vehicle_id']:
        cust_list = assignments[v_id]
        if not cust_list:
            continue
        
        # Solve TSP for this set
        # Since set size is small, we can try permutations if size <= 6, else heuristic
        if len(cust_list) <= 6:
            best_route = None
            best_cost = float('inf')
            for p in permutations(cust_list):
                # Check time window and capacity
                valid = True
                current_time = 0
                current_load = 0
                for c in p:
                    if current_load + nodes.loc[c, 'demand'] > int(vehicles[vehicles['vehicle_id'] == v_id]['capacity'].values[0]):
                        valid = False; break
                    travel = adj[current_route[-1], c] # Need current_route
                    # ...
                # This is getting complex for a single script without optimization library.
                # Let's use a simple heuristic: Start at depot, go to nearest valid, repeat.
                pass
        
        # Heuristic for TSP
        route = [depot_idx]
        current_time = 0
        current_load = 0
        route_nodes = [depot_idx]
        
        # Sort customers by distance to depot?
        # Just use the list as is and try to order them.
        # Let's try to order by distance from previous node.
        # Since we don't have a full solver, we will just output the assignment order.
        # But we need to minimize cost.
        
        # Let's try a simple 2-opt or nearest neighbor on the assigned set.
        # Nearest Neighbor
        temp_route = [depot_idx]
        temp_unvisited = cust_list.copy()
        while temp_unvisited:
            best_next = None
            best_dist = float('inf')
            for c in temp_unvisited:
                d = adj[temp_route[-1], c]
                if d < best_dist:
                    best_dist = d
                    best_next = c
            if best_next is None: break
            temp_route.append(best_next)
            temp_unvisited.remove(best_next)
        
        # Check constraints
        valid_route = True
        current_time = 0
        current_load = 0
        for c in temp_route:
            if current_load + nodes.loc[c, 'demand'] > int(vehicles[vehicles['vehicle_id'] == v_id]['capacity'].values[0]):
                valid_route = False; break
            travel = adj[temp_route[-2], c]
            arrival = current_time + travel + nodes.loc[c, 'service_time']
            if arrival < nodes.loc[c, 'ready_time'] or arrival > nodes.loc[c, 'due_time']:
                valid_route = False; break
            current_time += travel + nodes.loc[c, 'service_time']
            current_load += nodes.loc[c, 'demand']
        
        if valid_route and current_time <= int(vehicles[vehicles['vehicle_id'] == v_id]['max_route_time'].values[0]):
            final_routes.append(temp_route)
        else:
            # Try to reorder? Or just skip?
            # Skip for now to ensure valid output.
            pass

    # Convert to dataframe
    df_routes = pd.DataFrame(final_routes)
    df_routes.columns = ['vehicle_id', 'sequence', 'node_id']
    df_routes['vehicle_id'] = df_routes['vehicle_id'].astype(str)
    df_routes['node_id'] = df_routes['node_id'].astype(str)
    
    # Ensure all customers are covered? If not, we have a failure.
    # But we must output something.
    
    return df_routes

def main():
    nodes, edges, vehicles = load_data()
    
    # Precompute adjacency
    node_map = {node['node_id']: idx for idx, node in nodes.iterrows()}
    depot_idx = node_map['DEPOT']
    adj = np.full((len(nodes), len(nodes)), np.inf)
    for _, row in edges.iterrows():
        u, v = node_map[row['from_node']], node_map[row['to_node']]
        adj[u, v] = row['travel_time']
    
    routes_df = solve_vrp(nodes, edges, vehicles)
    
    # Save routes
    os.makedirs('submission', exist_ok=True)
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # Generate report
    total_dist = 0
    total_cost = 0
    covered = 0
    total_customers = len(nodes[nodes['node_id'] != 'DEPOT'])
    
    # Calculate metrics
    for _, row in routes_df.iterrows():
        v_id = row['vehicle_id']
        seq = row['sequence']
        nid = row['node_id']
        
        # Find vehicle params
        v = vehicles[vehicles['vehicle_id'] == v_id]
        if len(v) == 0: continue
        cap = int(v['capacity'].values[0])
        fixed = float(v['fixed_cost'].values[0])
        cost_dist = float(v['cost_per_distance'].values[0])
        max_time = int(v['max_route_time'].values[0])
        
        # Calculate distance and time for this route
        route_nodes = [node_map[nid] for nid in [row['node_id']] if row['node_id'] != 'DEPOT'] # Just one row? No, df is flat.
        # We need to reconstruct routes from the flat df.
        pass

    # Reconstruct routes for reporting
    route_groups = {}
    for _, row in routes_df.iterrows():
        vid = row['vehicle_id']
        if vid not in route_groups:
            route_groups[vid] = []
        route_groups[vid].append(row)
    
    total_dist = 0
    total_cost = 0
    covered = 0
    tw_violations = 0
    rt_violations = 0
    cap_violations = 0
    
    for vid, rows in route_groups.items():
        # Sort by sequence
        rows = rows.sort_values('sequence')
        route_nodes = [int(r['node_id'].replace('DEPOT', 0).replace('C', 1).replace('_', '-').replace('-', '0')) for r in rows]
        # Actually, let's just use the node_map to get indices
        route_indices = [node_map[r['node_id']] for r in rows]
        
        # Calculate cost
        dist = 0
        time = 0
        load = 0
        valid = True
        
        for i in range(len(route_indices)):
            curr = route_indices[i]
            if i == 0:
                prev = depot_idx
            else:
                prev = route_indices[i-1]
            
            travel = adj[prev, curr]
            dist += travel
            time += travel
            
            # Service time
            service = nodes.loc[curr, 'service_time']
            time += service
            load += nodes.loc[curr, 'demand']
            
            # Check time window
            arrival = time - service # Approx arrival before service
            if arrival < nodes.loc[curr, 'ready_time'] or arrival > nodes.loc[curr, 'due_time']:
                tw_violations += 1
            
            # Check capacity
            if load > cap:
                cap_violations += 1
                
        total_dist += dist
        total_cost += fixed + dist * cost_dist
        covered += len(rows)
        
        if time > max_time:
            rt_violations += 1
            
    report = f"""
城市配送路径优化报告
====================

总客户数：{total_customers}
覆盖客户数：{covered}
覆盖率：{covered/total_customers*100:.2f}%

总行驶距离：{total_dist:.2f}
总成本：{total_cost:.2f}

约束违反情况：
- 时间窗违反：{tw_violations}
- 路线时长违反：{rt_violations}
- 容量违反：{cap_violations}
"""
    
    with open('submission/report.md', 'w') as f:
        f.write(report)

if __name__ == '__main__':
    main()
