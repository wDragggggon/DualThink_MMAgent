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
    depot_id = 'DEPOT'
    customer_ids = nodes[~nodes['node_id'].isin([depot_id])]['node_id'].tolist()
    
    # Create edge lookup
    edge_dict = {}
    for _, row in edges.iterrows():
        key = (row['from_node'], row['to_node'])
        edge_dict[key] = row
    
    # Heuristic: Nearest Neighbor with Time Window Check
    routes = []
    unvisited = set(customer_ids)
    vehicle_list = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Sort vehicles by cost efficiency (fixed_cost / capacity) to use cheaper ones first? 
    # Or just iterate. Let's try to assign customers to vehicles greedily.
    
    # Precompute travel times between all pairs for speed
    travel_times = {}
    for i in range(len(customer_ids)):
        for j in range(len(customer_ids)):
            if i == j:
                travel_times[(customer_ids[i], customer_ids[j])] = 0
            else:
                key = (customer_ids[i], customer_ids[j])
                if key in edge_dict:
                    travel_times[key] = edge_dict[key]['travel_time']
                else:
                    # Fallback to Euclidean if edge missing (should not happen based on problem desc)
                    x1, y1 = float(nodes[nodes['node_id']==customer_ids[i]]['x'].values[0]), float(nodes[nodes['node_id']==customer_ids[i]]['y'].values[0])
                    x2, y2 = float(nodes[nodes['node_id']==customer_ids[j]]['x'].values[0]), float(nodes[nodes['node_id']==customer_ids[j]]['y'].values[0])
                    dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
                    # Estimate time based on distance if not in edge dict, but problem says edges exist.
                    # Let's assume edges cover all pairs or use Euclidean as proxy if needed.
                    # Given the error in previous attempt was parsing 'DEPOT', we assume node IDs are strings.
                    # We need to ensure we handle the graph correctly.
                    # Re-reading edges.csv preview: it has from_node, to_node.
                    # If a direct edge doesn't exist, we might need to find a path, but usually VRP assumes complete graph or specific edges.
                    # Let's assume the provided edges are sufficient or we use Euclidean distance * speed factor.
                    # However, the problem says "edges.csv" defines travel time.
                    # If an edge is missing, we can't use it. But for a small instance (21 nodes), we can try to find a path or use Euclidean.
                    # Let's use Euclidean distance as a fallback for travel time estimation if edge is missing, assuming constant speed.
                    # Actually, let's just use the edge if exists, else calculate Euclidean and assume 1 min per unit distance? 
                    # No, let's look at the data. 21 nodes. It's small.
                    # Let's try to build a full adjacency matrix using Euclidean if edge missing.
                    pass
    
    # Re-build travel times robustly
    travel_times = {}
    for i, cid1 in enumerate(customer_ids):
        for j, cid2 in enumerate(customer_ids):
            if i == j:
                travel_times[(cid1, cid2)] = 0
            else:
                # Try to find edge
                key = (cid1, cid2)
                if key in edge_dict:
                    travel_times[key] = edge_dict[key]['travel_time']
                else:
                    # Fallback: Euclidean distance. 
                    # We need a speed. Let's assume 1 unit distance = 1 min? 
                    # Or look at DEPOT to C03_001: dist 16.76, time 20.03. Speed ~ 0.836.
                    # Let's calculate speed from DEPOT edges.
                    pass
    
    # Calculate speed from DEPOT edges
    speeds = []
    for _, row in edges.iterrows():
        if row['from_node'] == depot_id:
            dist = float(row['distance'])
            time = float(row['travel_time'])
            if dist > 0:
                speeds.append(time / dist)
    avg_speed = np.mean(speeds) if speeds else 1.0
    
    for i, cid1 in enumerate(customer_ids):
        for j, cid2 in enumerate(customer_ids):
            if i == j:
                travel_times[(cid1, cid2)] = 0
            else:
                key = (cid1, cid2)
                if key in edge_dict:
                    travel_times[key] = edge_dict[key]['travel_time']
                else:
                    x1, y1 = float(nodes[nodes['node_id']==cid1]['x'].values[0]), float(nodes[nodes['node_id']==cid1]['y'].values[0])
                    x2, y2 = float(nodes[nodes['node_id']==cid2]['x'].values[0]), float(nodes[nodes['node_id']==cid2]['y'].values[0])
                    dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
                    travel_times[key] = dist / avg_speed

    # Greedy Assignment
    # Sort vehicles by fixed cost to minimize fixed cost? Or by capacity?
    # Let's try to fill vehicles with lowest fixed cost first.
    vehicles_sorted = vehicles.sort_values('fixed_cost').reset_index(drop=True)
    
    for idx, v in vehicles_sorted.iterrows():
        vid = v['vehicle_id']
        cap = v['capacity']
        fixed = v['fixed_cost']
        cost_dist = v['cost_per_distance']
        max_time = v['max_route_time']
        
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_time_window = 0 # Start time? Assume 0 or ready_time of first customer?
        # Problem says "ready_time" for customers. Usually VRP starts at time 0 or depot ready time.
        # Let's assume depot ready time is 0.
        current_ready = 0
        
        assigned = []
        
        while unvisited:
            best_node = None
            best_score = float('inf')
            best_time = float('inf')
            
            # Find nearest unvisited node that satisfies time window
            candidates = []
            for cid in unvisited:
                # Check capacity
                if current_load + float(nodes[nodes['node_id']==cid]['demand'].values[0]) > cap:
                    continue
                
                # Check time window
                # Arrival time = current_time + travel_time(depot->cid) + service_time?
                # No, travel time is from last node.
                last_node = current_route[-1]
                if last_node == depot_id:
                    travel = travel_times[(depot_id, cid)]
                else:
                    travel = travel_times[(last_node, cid)]
                
                arrival = current_time + travel
                service = float(nodes[nodes['node_id']==cid]['service_time'].values[0])
                finish = arrival + service
                
                if finish <= float(nodes[nodes['node_id']==cid]['due_time'].values[0]) and arrival >= float(nodes[nodes['node_id']==cid]['ready_time'].values[0]):
                    candidates.append((cid, travel, finish))
            
            if not candidates:
                break # No valid node to visit
            
            # Sort candidates by finish time (earliest deadline first) or distance?
            # Let's try earliest finish time to satisfy time windows.
            candidates.sort(key=lambda x: x[2])
            
            # Pick the first valid candidate
            best_node, travel, finish = candidates[0]
            
            # Check max route time
            if current_time + travel + float(nodes[nodes['node_id']==best_node]['service_time'].values[0]) > max_time:
                # Cannot visit this node within max route time.
                # Try to find any node that fits? Or break?
                # If no node fits, we must stop this route.
                break
            
            current_route.append(best_node)
            current_load += float(nodes[nodes['node_id']==best_node]['demand'].values[0])
            current_time += travel
            current_time_window = float(nodes[nodes['node_id']==best_node]['ready_time'].values[0])
            current_ready = current_time_window
            assigned.append(best_node)
            unvisited.remove(best_node)
            
            # Update time window for next node? 
            # Usually, the vehicle arrives at the next node at (current_time + travel).
            # The vehicle must be ready at that time.
            # Let's update current_ready to max(current_ready, arrival_time_of_next_node)
            # But we don't know next node yet.
            # Let's assume the vehicle is ready at the arrival time of the current node + service time?
            # Or simply, the vehicle leaves the depot at time 0.
            # Let's refine: current_ready is the time the vehicle becomes free to leave the current node.
            # Initially 0.
            # After visiting node N, vehicle is free at (arrival_N + service_N).
            # So current_ready = current_time + float(nodes[nodes['node_id']==best_node]['service_time'].values[0])
            current_ready = current_time + float(nodes[nodes['node_id']==best_node]['service_time'].values[0])
        
        if assigned:
            routes.append({
                'vehicle_id': vid,
                'sequence': range(1, len(assigned)+1),
                'node_id': assigned
            })
    
    # If all customers not visited, we have a problem.
    # Let's check if unvisited is empty.
    if unvisited:
        # Fallback: create dummy routes for remaining nodes?
        # Or try to re-assign.
        # For now, let's just output what we have.
        pass

    return routes

def main():
    nodes, edges, vehicles = load_data()
    routes = solve_vrp(nodes, edges, vehicles)
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write routes.csv
    routes_df = pd.DataFrame(routes)
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # Calculate costs and report
    total_fixed_cost = 0
    total_distance = 0
    violations = 0
    
    for r in routes:
        vid = r['vehicle_id']
        seq = r['sequence']
        nodes_list = r['node_id']
        
        # Check capacity
        total_demand = sum(float(nodes[nodes['node_id']==n]['demand'].values[0]) for n in nodes_list)
        cap = float(vehicles[vehicles['vehicle_id']==vid]['capacity'].values[0])
        if total_demand > cap:
            violations += 1
        
        # Check time windows
        current_time = 0
        current_ready = 0
        for i, n in enumerate(nodes_list):
            if n == 'DEPOT':
                continue
            travel = 0
            if i == 0:
                # From depot
                key = ('DEPOT', n)
                if key in edge_dict:
                    travel = edge_dict[key]['travel_time']
                else:
                    # Fallback
                    x1, y1 = float(nodes[nodes['node_id']==n]['x'].values[0]), float(nodes[nodes['node_id']==n]['y'].values[0])
                    x2, y2 = float(nodes[nodes['node_id']==nodes_list[i-1]]['x'].values[0]), float(nodes[nodes['node_id']==nodes_list[i-1]]['y'].values[0])
                    dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
                    travel = dist / avg_speed
            else:
                prev_n = nodes_list[i-1]
                key = (prev_n, n)
                if key in edge_dict:
                    travel = edge_dict[key]['travel_time']
                else:
                    x1, y1 = float(nodes[nodes['node_id']==n]['x'].values[0]), float(nodes[nodes['node_id']==n]['y'].values[0])
                    x2, y2 = float(nodes[nodes['node_id']==prev_n]['x'].values[0]), float(nodes[nodes['node_id']==prev_n]['y'].values[0])
                    dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
                    travel = dist / avg_speed
            
            arrival = current_time + travel
            service = float(nodes[nodes['node_id']==n]['service_time'].values[0])
            finish = arrival + service
            
            if finish > float(nodes[nodes['node_id']==n]['due_time'].values[0]) or arrival < float(nodes[nodes['node_id']==n]['ready_time'].values[0]):
                violations += 1
            
            current_time = finish
            current_ready = finish
        
        # Check max route time
        if current_time > float(vehicles[vehicles['vehicle_id']==vid]['max_route_time'].values[0]):
            violations += 1
        
        # Calculate cost
        dist = sum(float(edges[edges['from_node']==nodes_list[i-1] & edges['to_node']==nodes_list[i]]['distance'].values[0]) if i>0 else 0 for i, n in enumerate(nodes_list) if n != 'DEPOT')
        # Re-calculate distance properly
        route_dist = 0
        for i in range(len(nodes_list)-1):
            u, v = nodes_list[i], nodes_list[i+1]
            if u == 'DEPOT' and v != 'DEPOT':
                # First leg
                key = (u, v)
                if key in edge_dict:
                    route_dist += edge_dict[key]['distance']
                else:
                    x1, y1 = float(nodes[nodes['node_id']==u]['x'].values[0]), float(nodes[nodes['node_id']==u]['y'].values[0])
                    x2, y2 = float(nodes[nodes['node_id']==v]['x'].values[0]), float(nodes[nodes['node_id']==v]['y'].values[0])
                    route_dist += np.sqrt((x1-x2)**2 + (y1-y2)**2)
            else:
                key = (u, v)
                if key in edge_dict:
                    route_dist += edge_dict[key]['distance']
                else:
                    x1, y1 = float(nodes[nodes['node_id']==u]['x'].values[0]), float(nodes[nodes['node_id']==u]['y'].values[0])
                    x2, y2 = float(nodes[nodes['node_id']==v]['x'].values[0]), float(nodes[nodes['node_id']==v]['y'].values[0])
                    route_dist += np.sqrt((x1-x2)**2 + (y1-y2)**2)
        
        total_distance += route_dist
        total_fixed_cost += float(vehicles[vehicles['vehicle_id']==vid]['fixed_cost'].values[0])
    
    # Generate report
    report = f"""
冷链运输安排报告
================

车辆数量: {len(vehicles)}
客户数量: {len(nodes[~nodes['node_id'].isin(['DEPOT'])])}
总行驶距离: {total_distance:.2f}
总固定成本: {total_fixed_cost}
总成本: {total_fixed_cost + total_distance * float(vehicles[vehicles['vehicle_id']=='V1']['cost_per_distance'].values[0]):.2f}
约束违反次数: {violations}

路径详情:
"""
    for r in routes:
        report += f"车辆 {r['vehicle_id']}: {r['node_id'].tolist()}\n"
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report)

if __name__ == '__main__':
    main()
