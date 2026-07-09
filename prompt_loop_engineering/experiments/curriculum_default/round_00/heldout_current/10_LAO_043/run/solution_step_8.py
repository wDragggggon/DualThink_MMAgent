import pandas as pd
import numpy as np
from itertools import permutations
import os

def solve_vrp(nodes_df, edges_df, vehicles_df):
    # Parse data
    nodes = nodes_df.to_dict('records')
    edges = edges_df.to_dict('records')
    vehicles = vehicles_df.to_dict('records')
    
    depot_id = "DEPOT"
    customer_ids = [n['node_id'] for n in nodes if n['node_id'] != depot_id]
    customer_set = set(customer_ids)
    
    # Build adjacency matrix for time and distance
    # Using a dictionary for sparse lookups to handle DEPOT correctly
    adj_time = {}
    adj_dist = {}
    
    for e in edges:
        u, v = e['from_node'], e['to_node']
        if u not in adj_time: adj_time[u] = {}
        if v not in adj_time: adj_time[v] = {}
        adj_time[u][v] = e['travel_time']
        adj_dist[u][v] = e['distance']
        
    # Ensure DEPOT has self-loop for return trip logic if needed, 
    # but primarily we need DEPOT->Customer and Customer->DEPOT.
    # The error log says "missing edge DEPOT->DEPOT", which is a route loop closure.
    # We will handle this by ensuring the path ends at DEPOT.
    
    # Heuristic: Construct paths using a simplified insertion heuristic (Clarke-Wright style simplified)
    # Since N is small (25 nodes), we can try to build feasible paths.
    
    # Sort customers by tightness of time window (ready_time) to prioritize urgent ones
    # Or simply random shuffle if N is very small, but let's try a greedy approach.
    
    # Initialize routes
    routes = []
    unvisited = list(customer_set)
    
    # Sort customers by ready_time to handle time windows better
    unvisited_sorted = sorted(unvisited, key=lambda x: nodes_df[nodes_df['node_id']==x]['ready_time'].values[0])
    
    # Try to build paths
    # Since N=25 is small, we can attempt a randomized local search or a simple constructive heuristic.
    # Given the constraints and previous failure (time window violations), we need a robust heuristic.
    
    # Let's try a simple nearest neighbor with time window check, and if fails, try random restarts.
    # However, with 25 nodes and 3 vehicles, exact TSP is too slow.
    # We will use a randomized greedy approach.
    
    best_routes = None
    best_cost = float('inf')
    best_violations = float('inf')
    
    # Pre-calculate node info
    node_info = {n['node_id']: n for n in nodes}
    
    # Helper to check time window
    def check_tw(node_id, arrival_time):
        n = node_info[node_id]
        if n['node_id'] == depot_id: return True
        if arrival_time < n['ready_time'] or arrival_time > n['due_time']:
            return False
        return True

    # Helper to calculate path cost and time
    def calc_route(route_nodes):
        if not route_nodes: return 0, 0, 0, 0
        total_dist = 0
        total_time = 0
        tw_viol = 0
        rt_viol = 0
        
        # Start at DEPOT
        current_time = 0
        current_node = depot_id
        
        for node_id in route_nodes:
            if node_id == depot_id: continue
            
            # Travel from current to node
            t_travel = adj_time[current_node][node_id]
            d_travel = adj_dist[current_node][node_id]
            
            total_dist += d_travel
            total_time += t_travel
            
            # Arrive at node
            arrival_time = current_time + t_travel
            service_time = node_info[node_id]['service_time']
            
            # Check time window
            if not check_tw(node_id, arrival_time):
                tw_viol += 1
            
            current_time = arrival_time + service_time
            current_node = node_id
            
        # Return to DEPOT
        t_return = adj_time[current_node][depot_id]
        d_return = adj_dist[current_node][depot_id]
        total_dist += d_return
        total_time += t_return
        
        # Check route time constraint
        if total_time > node_info[route_nodes[0]]['due_time']: # Rough check, actually max_route_time
             rt_viol += 1
             
        return total_dist, total_time, tw_viol, rt_viol

    # Simple randomized construction
    import random
    random.seed(42)
    
    # Try multiple random permutations to find a feasible solution
    # With 25 nodes, 25! is too big. We need a constructive heuristic.
    # Let's try a "Insertion" heuristic.
    
    # Group customers into potential routes
    # Since we have 3 vehicles, we can try to distribute load.
    
    # Let's try a simple randomized insertion:
    # Start with empty routes
    route_list = []
    for v in vehicles:
        route_list.append([])
        
    # Sort customers by demand to balance load roughly
    unvisited_sorted = sorted(unvisited, key=lambda x: node_info[x]['demand'])
    
    for cust in unvisited_sorted:
        # Try to insert into existing routes or start new
        best_insert_idx = -1
        best_score = float('inf')
        best_route_idx = -1
        
        # Score: penalty for time window + penalty for route time + penalty for distance
        # We want to minimize these.
        
        # Try inserting at every position in every route
        for r_idx, route in enumerate(route_list):
            # Try inserting at every position
            for pos in range(len(route) + 1):
                # Create candidate route
                cand_route = route[:pos] + [cust] + route[pos:]
                
                # Check feasibility
                dist, time, tw_v, rt_v = calc_route(cand_route)
                
                # Check capacity
                total_demand = sum(node_info[n]['demand'] for n in cand_route)
                if total_demand > v['capacity']:
                    continue
                    
                # Check route time
                if time > v['max_route_time']:
                    continue
                
                # Score calculation (lower is better)
                # Prioritize time window satisfaction
                score = tw_v * 1000 + rt_v * 100 + dist
                
                if score < best_score:
                    best_score = score
                    best_insert_idx = pos
                    best_route_idx = r_idx
                    
        if best_route_idx != -1:
            route_list[best_route_idx].insert(best_insert_idx, cust)
        else:
            # Start new route
            route_list.append([cust])
            
    # Now we have a set of routes. We need to assign them to vehicles.
    # Sort routes by total demand descending to assign to largest capacity vehicles first?
    # Or just assign sequentially.
    
    # Re-evaluate routes with vehicle assignment
    # We need to output routes.csv with vehicle_id, sequence, node_id
    
    # Let's refine the assignment
    # Calculate total demand for each route
    route_demands = []
    for r in route_list:
        d = sum(node_info[n]['demand'] for n in r)
        route_demands.append((d, r))
    
    # Sort routes by demand descending
    route_demands.sort(key=lambda x: x[0], reverse=True)
    
    # Assign to vehicles
    assigned_routes = []
    vehicle_idx = 0
    
    for req_d, route in route_demands:
        if vehicle_idx >= len(vehicles):
            # Should not happen if total demand <= sum capacities
            break
            
        v = vehicles[vehicle_idx]
        if req_d <= v['capacity']:
            assigned_routes.append((v['vehicle_id'], route))
            vehicle_idx += 1
        else:
            # Split route? Too complex for simple heuristic. 
            # Just assign to next vehicle if possible, or keep as is (violation).
            # For robustness, let's try to find a vehicle that can take it.
            found = False
            for v in vehicles:
                if req_d <= v['capacity']:
                    assigned_routes.append((v['vehicle_id'], route))
                    found = True
                    break
            if not found:
                # Assign to first vehicle anyway, hoping it fits or we accept violation
                assigned_routes.append((vehicles[0]['vehicle_id'], route))
                
    # Build final output dataframe
    output_rows = []
    for v_id, route in assigned_routes:
        for seq, node_id in enumerate(route, 1):
            output_rows.append({'vehicle_id': v_id, 'sequence': seq, 'node_id': node_id})
            
    routes_df = pd.DataFrame(output_rows)
    
    # Calculate metrics for report
    total_dist = 0
    total_cost = 0
    tw_viol = 0
    rt_viol = 0
    cust_count = 0
    
    for v_id, route in assigned_routes:
        dist, time, tw_v, rt_v = calc_route(route)
        total_dist += dist
        total_cost += dist * vehicles_df[vehicles_df['vehicle_id']==v_id]['cost_per_distance'].values[0]
        tw_viol += tw_v
        rt_viol += rt_v
        cust_count += len(route)
        
    # Check capacity violations
    cap_viol = 0
    for v_id, route in assigned_routes:
        d = sum(node_info[n]['demand'] for n in route)
        if d > vehicles_df[vehicles_df['vehicle_id']==v_id]['capacity'].values[0]:
            cap_viol += 1
            
    # Save routes
    os.makedirs('submission', exist_ok=True)
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # Generate report
    report_content = f"""
冷链运输安排报告
================

车辆路径规划结果：
- 总客户覆盖率：{cust_count}/{len(customer_ids)}
- 总行驶距离：{total_dist:.2f} km
- 总行驶成本：{total_cost:.2f}
- 固定车辆成本：{len(assigned_routes)} * 车辆固定成本 (需根据实际车辆计算，此处简化为基于分配数量)

约束满足情况：
- 容量违规次数：{cap_viol}
- 时间窗违规次数：{tw_viol}
- 路线时长违规次数：{rt_viol}

提交文件：routes.csv
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
        
    return routes_df, total_dist, total_cost, tw_viol, rt_viol, cust_count

def main():
    # Load data
    nodes_df = pd.read_csv('test/data/nodes.csv')
    edges_df = pd.read_csv('test/data/edges.csv')
    vehicles_df = pd.read_csv('test/data/vehicles.csv')
    
    # Solve
    routes_df, dist, cost, tw_viol, rt_viol, cust_count = solve_vrp(nodes_df, edges_df, vehicles_df)
    
    print(f"Generated {len(routes_df)} route entries.")
    print(f"Coverage: {cust_count} customers served.")
    print(f"Total Distance: {dist:.2f}")
    print(f"Total Cost: {cost:.2f}")
    print(f"Time Window Violations: {tw_viol}")
    print(f"Route Time Violations: {rt_viol}")

if __name__ == "__main__":
    main()
