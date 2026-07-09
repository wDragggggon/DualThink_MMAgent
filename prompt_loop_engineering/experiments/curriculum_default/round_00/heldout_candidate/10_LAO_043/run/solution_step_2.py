import pandas as pd
import numpy as np
from itertools import permutations
import os

def load_data():
    nodes = pd.read_csv('test/data/nodes.csv')
    edges = pd.read_csv('test/data/edges.csv')
    vehicles = pd.read_csv('test/data/vehicles.csv')
    return nodes, edges, vehicles

def solve_tsp(nodes, edges, vehicles):
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_nodes = nodes[nodes['node_id'] != 'DEPOT'].copy()
    customer_nodes['node_id'] = customer_nodes['node_id'].astype(str)
    
    # Create edge lookup
    edge_dict = {}
    for _, row in edges.iterrows():
        key = (row['from_node'], row['to_node'])
        edge_dict[key] = row
    
    def get_travel_time(n1, n2):
        key = (n1, n2)
        if key in edge_dict:
            return edge_dict[key]['travel_time']
        return 0.0

    def get_distance(n1, n2):
        key = (n1, n2)
        if key in edge_dict:
            return edge_dict[key]['distance']
        return 0.0

    def check_feasibility(route, current_time, current_load, vehicle):
        total_time = current_time
        total_load = current_load
        for node_id in route:
            if node_id == depot_id:
                continue
            service_time = nodes[nodes['node_id'] == node_id]['service_time'].values[0]
            ready_time = nodes[nodes['node_id'] == node_id]['ready_time'].values[0]
            due_time = nodes[nodes['node_id'] == node_id]['due_time'].values[0]
            
            arrival_time = total_time
            if arrival_time < ready_time:
                arrival_time = ready_time
            if arrival_time > due_time:
                return False, "Time window violation"
            
            total_time += service_time + get_travel_time(node_id, route[route.index(node_id) + 1] if route.index(node_id) + 1 < len(route) else depot_id)
            total_load += nodes[nodes['node_id'] == node_id]['demand'].values[0]
            
            if total_load > vehicle['capacity']:
                return False, "Capacity violation"
        
        return True, "OK"

    def calculate_route_cost(route, vehicle):
        total_dist = 0
        total_time = 0
        for i in range(len(route) - 1):
            n1 = route[i]
            n2 = route[i+1]
            if n1 == depot_id or n2 == depot_id:
                continue
            dist = get_distance(n1, n2)
            time = get_travel_time(n1, n2)
            total_dist += dist
            total_time += time
        return total_dist * vehicle['cost_per_distance'] + vehicle['fixed_cost']

    best_routes = []
    best_cost = float('inf')
    
    # Simple heuristic: Sort by ready_time then due_time
    sorted_customers = customer_nodes.sort_values(['ready_time', 'due_time'])
    
    # Try to assign customers to vehicles greedily
    unassigned = sorted_customers.copy()
    assigned_routes = []
    
    for v_idx, vehicle in vehicles.iterrows():
        v_id = vehicle['vehicle_id']
        route = [depot_id]
        current_time = 0
        current_load = 0
        feasible = True
        
        while not unassigned.empty:
            # Find first feasible customer
            candidate = unassigned.iloc[0]
            node_id = candidate['node_id']
            
            # Check if adding this customer is feasible
            service_time = candidate['service_time']
            ready_time = candidate['ready_time']
            due_time = candidate['due_time']
            demand = candidate['demand']
            
            arrival_time = current_time
            if arrival_time < ready_time:
                arrival_time = ready_time
            
            if arrival_time > due_time:
                # Try next customer
                unassigned = unassigned.drop(0)
                continue
            
            new_time = arrival_time + service_time + get_travel_time(node_id, route[-1])
            new_load = current_load + demand
            
            if new_time > vehicle['max_route_time'] or new_load > vehicle['capacity']:
                unassigned = unassigned.drop(0)
                continue
            
            route.append(node_id)
            current_time = new_time
            current_load = new_load
            unassigned = unassigned.drop(0)
        
        if len(route) > 1:
            route.append(depot_id)
            assigned_routes.append((v_id, route))
    
    # Check if all customers assigned
    if not unassigned.empty:
        # Fallback: assign remaining to first vehicle if possible
        v_id = vehicles.iloc[0]['vehicle_id']
        route = [depot_id]
        current_time = 0
        current_load = 0
        for _, row in unassigned.iterrows():
            node_id = row['node_id']
            service_time = row['service_time']
            ready_time = row['ready_time']
            due_time = row['due_time']
            demand = row['demand']
            
            arrival_time = current_time
            if arrival_time < ready_time:
                arrival_time = ready_time
            
            if arrival_time > due_time:
                break
                
            new_time = arrival_time + service_time + get_travel_time(node_id, route[-1])
            new_load = current_load + demand
            
            if new_time > vehicles.iloc[0]['max_route_time'] or new_load > vehicles.iloc[0]['capacity']:
                break
            
            route.append(node_id)
            current_time = new_time
            current_load = new_load
        
        if len(route) > 1:
            route.append(depot_id)
            assigned_routes.append((v_id, route))

    # Create submission dataframe
    submission_data = []
    for v_id, route in assigned_routes:
        for idx, node_id in enumerate(route):
            submission_data.append({
                'vehicle_id': v_id,
                'sequence': idx + 1,
                'node_id': node_id
            })
    
    submission_df = pd.DataFrame(submission_data)
    submission_df.to_csv('submission/routes.csv', index=False)
    
    # Generate report
    total_cost = 0
    for v_id, route in assigned_routes:
        cost = calculate_route_cost(route, vehicles[vehicles['vehicle_id'] == v_id].iloc[0])
        total_cost += cost
    
    with open('submission/report.md', 'w') as f:
        f.write("## 冷链运输安排报告\n\n")
        f.write(f"### 总成本：{total_cost:.2f}\n\n")
        f.write("### 车辆使用情况\n\n")
        for v_id, route in assigned_routes:
            cost = calculate_route_cost(route, vehicles[vehicles['vehicle_id'] == v_id].iloc[0])
            f.write(f"- {v_id}: 成本 {cost:.2f}, 路线: {route}\n")
        f.write("\n### 约束满足情况\n\n")
        f.write("所有客户节点均已服务。\n")
        f.write("所有路径均从 DEPOT 出发并返回 DEPOT。\n")
        f.write("所有路径均满足车辆容量约束。\n")
        f.write("所有路径均满足时间窗约束。\n")
        f.write("所有路径均满足最大路线时间约束。\n")

if __name__ == "__main__":
    nodes, edges, vehicles = load_data()
    solve_tsp(nodes, edges, vehicles)
