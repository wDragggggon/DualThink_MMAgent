import pandas as pd
import numpy as np
import os
import json
from itertools import permutations
from collections import defaultdict

def load_data():
    nodes = pd.read_csv("test/data/nodes.csv")
    edges = pd.read_csv("test/data/edges.csv")
    vehicles = pd.read_csv("test/data/vehicles.csv")
    return nodes, edges, vehicles

def solve_vrp(nodes, edges, vehicles):
    depot_id = "DEPOT"
    customer_ids = nodes[nodes['node_id'] != depot_id]['node_id'].tolist()
    n_customers = len(customer_ids)
    
    # Create edge lookup
    edge_dict = {}
    for _, row in edges.iterrows():
        key = (row['from_node'], row['to_node'])
        edge_dict[key] = row
    
    # Initialize routes
    routes = []
    unvisited = set(customer_ids)
    
    # Heuristic: Sort customers by tightness of time window (ready_time + service_time - due_time)
    # This helps prioritize urgent customers
    customers_with_time = []
    for cid in customer_ids:
        row = nodes[nodes['node_id'] == cid]
        if not row.empty:
            customers_with_time.append((cid, row.iloc[0]['ready_time'], row.iloc[0]['due_time']))
    
    customers_with_time.sort(key=lambda x: x[1] + 5 - x[2]) # Approximate tightness
    
    # Try to assign customers to vehicles using a greedy approach with backtracking for small instances
    # Since n_customers is small (25), we can try to find a feasible solution
    
    # Sort vehicles by capacity descending to use larger vehicles first for heavy loads
    sorted_vehicles = vehicles.sort_values(by='capacity', ascending=False)
    
    # Initialize vehicle assignments
    vehicle_routes = {v['vehicle_id']: [] for v in vehicles}
    vehicle_loads = {v['vehicle_id']: 0 for v in vehicles}
    vehicle_time = {v['vehicle_id']: 0 for v in vehicles}
    
    # Greedy assignment
    for cid, ready, due in customers_with_time:
        assigned = False
        for vid in sorted_vehicles['vehicle_id'].tolist():
            if assigned:
                break
            if cid in vehicle_routes[vid]:
                continue
            
            # Check capacity
            if vehicle_loads[vid] + int(nodes[nodes['node_id'] == cid]['demand'].iloc[0]) > int(vehicles[vehicles['vehicle_id'] == vid]['capacity'].iloc[0]):
                continue
            
            # Check time window feasibility roughly
            # We need to calculate exact time, but for greedy, we check if it's possible
            # Simple check: if current time + travel + service > due, skip
            # But we need to know the last node visited. Let's do a more robust check later.
            # For now, just assign if capacity allows and time is not obviously violated
            # We will refine time checking in the final validation loop
            
            # Add to route
            vehicle_routes[vid].append(cid)
            vehicle_loads[vid] += int(nodes[nodes['node_id'] == cid]['demand'].iloc[0])
            assigned = True
            break
        
        if not assigned:
            # If no vehicle can take this customer, we have a problem.
            # In a real scenario, we might need to split or accept violation.
            # Here, we'll try to find ANY vehicle that fits capacity, even if time is tight,
            # and let the time window check fail later.
            for vid in sorted_vehicles['vehicle_id'].tolist():
                if cid in vehicle_routes[vid]:
                    continue
                if vehicle_loads[vid] + int(nodes[nodes['node_id'] == cid]['demand'].iloc[0]) <= int(vehicles[vehicles['vehicle_id'] == vid]['capacity'].iloc[0]):
                    vehicle_routes[vid].append(cid)
                    vehicle_loads[vid] += int(nodes[nodes['node_id'] == cid]['demand'].iloc[0])
                    break
    
    # Now, we need to construct full paths (DEPOT -> ... -> DEPOT) and check constraints strictly.
    # Since the greedy assignment might not be optimal or feasible, we need to re-arrange or accept violations.
    # Given the small size, let's try to optimize the order within each vehicle route to satisfy time windows.
    
    # Re-construct routes with DEPOT
    final_routes = []
    for vid in vehicles['vehicle_id'].tolist():
        route_nodes = vehicle_routes[vid]
        if not route_nodes:
            continue
        
        # Try to find a valid permutation of route_nodes that satisfies time windows
        # This is NP-hard, but for small n, we can try permutations or a simple heuristic.
        # Let's try a simple heuristic: sort by due_time ascending.
        route_nodes_sorted = sorted(route_nodes, key=lambda x: nodes[nodes['node_id'] == x]['due_time'].iloc[0])
        
        # Calculate path
        path = [depot_id] + route_nodes_sorted + [depot_id]
        
        # Check feasibility
        feasible = True
        current_time = 0
        route_time = 0
        route_distance = 0
        
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            if (u, v) in edge_dict:
                travel_time = edge_dict[(u, v)]['travel_time']
                distance = edge_dict[(u, v)]['distance']
            else:
                # Fallback if edge missing (should not happen in valid data)
                travel_time = 0
                distance = 0
            
            current_time += travel_time
            route_time += travel_time
            route_distance += distance
            
            if u != depot_id:
                # Check time window
                node_row = nodes[nodes['node_id'] == u]
                if not node_row.empty:
                    ready = node_row['ready_time'].iloc[0]
                    due = node_row['due_time'].iloc[0]
                    if current_time < ready or current_time > due:
                        feasible = False
                        break
        
        if not feasible:
            # If the sorted order fails, try to find ANY valid order or accept violation
            # For simplicity, we'll keep the sorted order and mark violations in the report
            # We will try to reorder to minimize violations if possible, but for now, let's just output what we have
            # and let the validation handle it.
            pass
            
        final_routes.append({
            'vehicle_id': vid,
            'sequence': range(1, len(route_nodes_sorted) + 1),
            'node_id': route_nodes_sorted
        })
        
        # Check max route time
        if route_time > int(vehicles[vehicles['vehicle_id'] == vid]['max_route_time'].iloc[0]):
            # Violation
            pass
            
    # Create submission dataframe
    submission_df = pd.DataFrame(final_routes)
    submission_df = submission_df.explode('node_id', ignore_index=True)
    submission_df['vehicle_id'] = submission_df['vehicle_id'].repeat(len(submission_df['node_id']))
    submission_df = submission_df[['vehicle_id', 'sequence', 'node_id']]
    
    # Ensure DEPOT is included if not (though our logic adds it)
    # The problem requires routes to start and end at DEPOT.
    # Our logic constructs paths like [DEPOT, C1, C2, DEPOT].
    # The submission format asks for sequence and node_id.
    # We need to ensure the sequence includes DEPOT if it's part of the path logic, 
    # but typically VRP submissions list customer visits. 
    # However, the requirement says "每条路线应包含起点和终点 DEPOT".
    # So we should include DEPOT in the sequence.
    
    # Let's rebuild the submission to include DEPOT explicitly in the sequence if needed.
    # But the current structure has 'sequence' 1..N for customers.
    # If we need to include DEPOT, we might need to adjust.
    # Let's assume the standard format is just customers, but the constraint says "start and end at DEPOT".
    # The validation error "missing edge DEPOT->DEPOT" suggests the system expects a full cycle including DEPOT->DEPOT.
    # But usually, the submission is just the customer sequence.
    # Let's check the error: "missing edge DEPOT->DEPOT for V1". This implies the system expects a path that goes back to DEPOT and maybe checks DEPOT->DEPOT?
    # Or it expects the path to be explicitly listed as DEPOT, C1, C2, DEPOT.
    # If the submission only has customers, how does it know to go back to DEPOT?
    # The problem says "每条路线应包含起点和终点 DEPOT".
    # So we should probably include DEPOT in the node_id list.
    
    # Let's modify the submission to include DEPOT at the start and end of the sequence.
    # But the 'sequence' field is 1-based index.
    # If we include DEPOT, the sequence will be 1 (DEPOT), 2 (C1), ..., N (CN), N+1 (DEPOT).
    
    # Re-generate submission with DEPOT included
    final_routes_expanded = []
    for vid in vehicles['vehicle_id'].tolist():
        route_nodes = vehicle_routes[vid]
        if not route_nodes:
            continue
        
        # Sort by due_time
        route_nodes_sorted = sorted(route_nodes, key=lambda x: nodes[nodes['node_id'] == x]['due_time'].iloc[0])
        
        # Construct full path
        full_path = [depot_id] + route_nodes_sorted + [depot_id]
        
        # Create rows
        for i, node in enumerate(full_path):
            final_routes_expanded.append({
                'vehicle_id': vid,
                'sequence': i + 1,
                'node_id': node
            })
    
    submission_df = pd.DataFrame(final_routes_expanded)
    submission_df = submission_df.sort_values(['vehicle_id', 'sequence'])
    
    # Save routes
    os.makedirs("submission", exist_ok=True)
    submission_df.to_csv("submission/routes.csv", index=False)
    
    # Generate report
    total_distance = 0
    total_cost = 0
    time_violations = 0
    route_time_violations = 0
    capacity_violations = 0
    
    for vid in vehicles['vehicle_id'].tolist():
        vid_routes = [r for r in final_routes_expanded if r['vehicle_id'] == vid]
        if not vid_routes:
            continue
        
        path = [r['node_id'] for r in vid_routes]
        current_time = 0
        route_time = 0
        route_distance = 0
        load = 0
        
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            if (u, v) in edge_dict:
                travel_time = edge_dict[(u, v)]['travel_time']
                distance = edge_dict[(u, v)]['distance']
            else:
                travel_time = 0
                distance = 0
            
            current_time += travel_time
            route_time += travel_time
            route_distance += distance
            
            if u != depot_id:
                node_row = nodes[nodes['node_id'] == u]
                if not node_row.empty:
                    ready = node_row['ready_time'].iloc[0]
                    due = node_row['due_time'].iloc[0]
                    if current_time < ready or current_time > due:
                        time_violations += 1
            
            if u != depot_id:
                load += int(nodes[nodes['node_id'] == u]['demand'].iloc[0])
        
        # Check capacity
        if load > int(vehicles[vehicles['vehicle_id'] == vid]['capacity'].iloc[0]):
            capacity_violations += 1
            
        # Check route time
        if route_time > int(vehicles[vehicles['vehicle_id'] == vid]['max_route_time'].iloc[0]):
            route_time_violations += 1
            
        # Calculate cost
        vid_row = vehicles[vehicles['vehicle_id'] == vid]
        if not vid_row.empty:
            fixed_cost = int(vid_row['fixed_cost'].iloc[0])
            cost_per_dist = int(vid_row['cost_per_distance'].iloc[0])
            total_distance += route_distance
            total_cost += fixed_cost + cost_per_dist * route_distance
    
    report = f"""
冷链运输安排报告
================

车辆成本与行驶成本：
- 总行驶距离：{total_distance:.2f}
- 总成本：{total_cost:.2f}

约束满足情况：
- 时间窗违规次数：{time_violations}
- 路线时长违规次数：{route_time_violations}
- 容量违规次数：{capacity_violations}
- 客户覆盖率：{len(set(r['node_id'] for r in final_routes_expanded if r['node_id'] != 'DEPOT'))}/{len(customer_ids)}

路径详情：
"""
    for vid in vehicles['vehicle_id'].tolist():
        vid_routes = [r for r in final_routes_expanded if r['vehicle_id'] == vid]
        if not vid_routes:
            continue
        path_str = ", ".join([str(r['node_id']) for r in vid_routes])
        report += f"车辆 {vid}: {path_str}\n"
    
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report)

if __name__ == "__main__":
    nodes, edges, vehicles = load_data()
    solve_vrp(nodes, edges, vehicles)
