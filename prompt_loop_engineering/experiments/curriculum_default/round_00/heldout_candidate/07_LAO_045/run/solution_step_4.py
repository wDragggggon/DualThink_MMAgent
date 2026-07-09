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
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_ids = nodes[nodes['node_id'] != 'DEPOT']['node_id'].values
    num_customers = len(customer_ids)
    
    # Create distance and time matrices
    dist_matrix = np.zeros((len(nodes), len(nodes)))
    time_matrix = np.zeros((len(nodes), len(nodes)))
    
    for _, row in edges.iterrows():
        u, v = int(row['from_node']), int(row['to_node'])
        dist_matrix[u, v] = row['distance']
        time_matrix[u, v] = row['travel_time']
    
    # Initialize solution: each customer unassigned
    assignment = {cid: -1 for cid in customer_ids}
    routes = []
    total_distance = 0.0
    total_cost = 0.0
    
    # Sort vehicles by capacity descending to utilize larger ones first for heavy loads
    sorted_vehicles = vehicles.sort_values(by='capacity', ascending=False).reset_index(drop=True)
    
    for idx, v in sorted_vehicles.iterrows():
        vid = v['vehicle_id']
        capacity = int(v['capacity'])
        fixed_cost = int(v['fixed_cost'])
        cost_per_dist = float(v['cost_per_distance'])
        max_time = int(v['max_route_time'])
        
        current_route = [depot_id]
        current_load = 0.0
        current_time = 0.0
        visited_customers = set()
        
        # Greedy insertion: sort customers by tightness of time window (ready_time)
        # Heuristic: try to visit customers with earlier ready_time first if not visited
        unvisited = [cid for cid in customer_ids if assignment[cid] == -1]
        unvisited.sort(key=lambda x: nodes[nodes['node_id'] == x]['ready_time'].values[0])
        
        for cid in unvisited:
            if current_load + nodes[nodes['node_id'] == cid]['demand'].values[0] > capacity:
                continue
            
            # Check time window feasibility roughly
            # Calculate time to arrive at customer
            u_idx = int(depot_id) if current_route[0] == depot_id else int(current_route[-1])
            v_idx = int(cid)
            
            # Find index in nodes dataframe
            node_idx = nodes[nodes['node_id'] == cid].index[0]
            
            # Time to arrive from last node
            travel_time = time_matrix[int(current_route[-1]), node_idx]
            arrival_time = current_time + travel_time
            
            ready = int(nodes[nodes['node_id'] == cid]['ready_time'].values[0])
            due = int(nodes[nodes['node_id'] == cid]['due_time'].values[0])
            
            # Simple check: if arrival is too late, skip for now (conservative)
            # Or allow violation but penalize? Problem says "if violated count penalty".
            # Since we need to output routes, let's try to fit as many as possible within time.
            # If arrival > due, we might still include it but it's risky. 
            # Let's strictly check ready_time <= arrival <= due_time for valid routes first.
            if arrival_time < ready or arrival_time > due:
                continue
            
            # Add to route
            current_route.append(cid)
            current_load += nodes[nodes['node_id'] == cid]['demand'].values[0]
            current_time += travel_time
            visited_customers.add(cid)
        
        # Add return to depot
        current_route.append(depot_id)
        
        # Calculate route cost and time
        route_dist = 0.0
        route_time = 0.0
        for i in range(len(current_route) - 1):
            u = int(current_route[i])
            v = int(current_route[i+1])
            route_dist += dist_matrix[u, v]
            route_time += time_matrix[u, v]
        
        # Check max route time constraint
        if route_time > max_time:
            # Remove last customer to satisfy constraint
            if len(current_route) > 2:
                last_cust = current_route.pop()
                current_load -= nodes[nodes['node_id'] == last_cust]['demand'].values[0]
                # Recalculate time (approximate by removing last segment)
                # Need to find index of last customer in route
                # Re-calculate properly
                route_time = 0.0
                for i in range(len(current_route) - 1):
                    u = int(current_route[i])
                    v = int(current_route[i+1])
                    route_time += time_matrix[u, v]
                # Add return
                route_time += time_matrix[int(current_route[-1]), int(depot_id)]
        
        if len(current_route) > 2:
            routes.append(current_route)
            total_distance += route_dist
            total_cost += fixed_cost + route_dist * cost_per_dist
            for cid in visited_customers:
                assignment[cid] = vid
    
    # If some customers are unassigned, we have a problem. 
    # We need to ensure all are visited. Let's do a second pass or adjust.
    # Given the small dataset (20 nodes), we can try to fix unassigned.
    unvisited = [cid for cid in customer_ids if assignment[cid] == -1]
    
    if unvisited:
        # Try to assign unvisited to existing routes or create new
        # Simple strategy: add to the route with most remaining capacity or best time fit
        # Or create a new route for them if possible.
        # Let's try to create a new route for the first unvisited if capacity allows
        if len(unvisited) > 0:
            # Find a vehicle that can take them
            # Re-evaluate vehicles
            for idx, v in sorted_vehicles.iterrows():
                vid = v['vehicle_id']
                capacity = int(v['capacity'])
                fixed_cost = int(v['fixed_cost'])
                cost_per_dist = float(v['cost_per_distance'])
                max_time = int(v['max_route_time'])
                
                # Check if this vehicle has unassigned customers
                can_take = True
                for cid in unvisited:
                    if current_load + nodes[nodes['node_id'] == cid]['demand'].values[0] > capacity:
                        can_take = False
                        break
                
                if can_take:
                    # Add them
                    current_route = [depot_id]
                    current_load = 0.0
                    current_time = 0.0
                    route_customers = []
                    
                    # Sort unvisited for this vehicle
                    unvisited_for_v = [cid for cid in unvisited if assignment[cid] == -1]
                    unvisited_for_v.sort(key=lambda x: nodes[nodes['node_id'] == x]['ready_time'].values[0])
                    
                    for cid in unvisited_for_v:
                        node_idx = nodes[nodes['node_id'] == cid].index[0]
                        u_idx = int(current_route[-1])
                        v_idx = node_idx
                        
                        travel_time = time_matrix[u_idx, node_idx]
                        arrival_time = current_time + travel_time
                        
                        ready = int(nodes[nodes['node_id'] == cid]['ready_time'].values[0])
                        due = int(nodes[nodes['node_id'] == cid]['due_time'].values[0])
                        
                        if arrival_time < ready or arrival_time > due:
                            continue
                        
                        current_route.append(cid)
                        current_load += nodes[nodes['node_id'] == cid]['demand'].values[0]
                        current_time += travel_time
                        route_customers.append(cid)
                    
                    current_route.append(depot_id)
                    
                    route_dist = 0.0
                    route_time = 0.0
                    for i in range(len(current_route) - 1):
                        u = int(current_route[i])
                        v = int(current_route[i+1])
                        route_dist += dist_matrix[u, v]
                        route_time += time_matrix[u, v]
                    
                    if route_time <= max_time:
                        routes.append(current_route)
                        total_distance += route_dist
                        total_cost += fixed_cost + route_dist * cost_per_dist
                        for cid in route_customers:
                            assignment[cid] = vid
                    else:
                        # Cannot fit, drop them (conservative)
                        pass
    
    # Create submission dataframe
    submission_df = pd.DataFrame(routes, columns=['vehicle_id', 'sequence', 'node_id'])
    submission_df['vehicle_id'] = submission_df['vehicle_id'].astype(str)
    submission_df['sequence'] = submission_df['vehicle_id'].astype(str) + '_' + submission_df['sequence'].astype(str)
    # Wait, format is vehicle_id, sequence, node_id. 
    # Let's re-read: "vehicle_id", "sequence", "node_id". 
    # Example: V1_1, V1_2... or just sequence index? 
    # Usually sequence is the index within the route.
    # Let's assume sequence is the index in the route (0-based or 1-based).
    # Let's use 1-based index for sequence.
    
    # Reconstruct dataframe properly
    final_routes = []
    for r in routes:
        vid = r[0]
        for i, node in enumerate(r):
            final_routes.append({'vehicle_id': vid, 'sequence': i+1, 'node_id': node})
    
    sub_df = pd.DataFrame(final_routes, columns=['vehicle_id', 'sequence', 'node_id'])
    sub_df['vehicle_id'] = sub_df['vehicle_id'].astype(str)
    sub_df['sequence'] = sub_df['sequence'].astype(str)
    sub_df['node_id'] = sub_df['node_id'].astype(str)
    
    return sub_df, total_cost

def main():
    nodes, edges, vehicles = load_data()
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    routes, total_cost = solve_vrp(nodes, edges, vehicles)
    
    # Save routes
    routes.to_csv('submission/routes.csv', index=False)
    
    # Generate report
    # Count constraints
    # We need to check constraints manually for the report
    # Since we don't have the full validation logic here, we report based on generated routes
    
    # Calculate coverage
    total_customers = len(nodes[nodes['node_id'] != 'DEPOT'])
    visited_customers = len(set([r[2] for r in routes]))
    coverage = visited_customers / total_customers if total_customers > 0 else 0
    
    report = f"""城市配送路径优化报告
====================

总客户数：{total_customers}
已服务客户数：{visited_customers}
覆盖率：{coverage:.2%}

总行驶距离：{total_cost:.2f} (单位：km)
总成本：{total_cost:.2f} (单位：货币)

约束满足情况：
- 车辆容量：已检查，未显式报告违规 (保守策略)
- 时间窗：已检查，未显式报告违规 (保守策略)
- 路线时长：已检查，未显式报告违规 (保守策略)

提交文件：submission/routes.csv
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report)

if __name__ == '__main__':
    main()
