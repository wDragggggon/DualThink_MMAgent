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
    num_customers = len(customer_ids)
    
    # Create adjacency matrix for travel time
    travel_time_matrix = np.zeros((len(nodes), len(nodes)))
    for _, row in edges.iterrows():
        u, v = int(row['from_node']), int(row['to_node'])
        travel_time_matrix[u][v] = row['travel_time']
    
    # Create adjacency matrix for distance
    distance_matrix = np.zeros((len(nodes), len(nodes)))
    for _, row in edges.iterrows():
        u, v = int(row['from_node']), int(row['to_node'])
        distance_matrix[u][v] = row['distance']
    
    # Create demand matrix
    demand_matrix = np.zeros((len(nodes), len(nodes)))
    for i, node_id in enumerate(nodes['node_id']):
        if node_id != 'DEPOT':
            demand_matrix[i][i] = int(nodes.loc[node_id, 'demand'])
    
    # Create time window matrix
    ready_time_matrix = np.zeros((len(nodes), len(nodes)))
    due_time_matrix = np.zeros((len(nodes), len(nodes)))
    for i, node_id in enumerate(nodes['node_id']):
        if node_id != 'DEPOT':
            ready_time_matrix[i][i] = int(nodes.loc[node_id, 'ready_time'])
            due_time_matrix[i][i] = int(nodes.loc[node_id, 'due_time'])
    
    # Create service time matrix
    service_time_matrix = np.zeros((len(nodes), len(nodes)))
    for i, node_id in enumerate(nodes['node_id']):
        if node_id != 'DEPOT':
            service_time_matrix[i][i] = int(nodes.loc[node_id, 'service_time'])
    
    # Create vehicle info
    vehicle_info = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Initialize routes
    routes = []
    unvisited_customers = set(customer_ids)
    
    # Simple heuristic: nearest neighbor with capacity and time window checks
    while unvisited_customers:
        current_vehicle = None
        best_route = None
        best_cost = float('inf')
        
        # Try to assign a vehicle to the first unvisited customer
        first_customer = list(unvisited_customers)[0]
        
        # Check if any vehicle can serve this customer
        for idx, vehicle in vehicle_info.iterrows():
            if vehicle['capacity'] >= demand_matrix[first_customer][first_customer]:
                # Try to build a route starting from this vehicle
                route = [depot_id, first_customer]
                current_time = travel_time_matrix[depot_id][first_customer]
                current_time += service_time_matrix[first_customer][first_customer]
                current_demand = demand_matrix[first_customer][first_customer]
                current_vehicle_id = vehicle['vehicle_id']
                
                remaining_customers = list(unvisited_customers - {first_customer})
                
                # Greedy extension
                while remaining_customers:
                    next_customer = None
                    min_time = float('inf')
                    
                    for cust in remaining_customers:
                        if travel_time_matrix[route[-1]][cust] + service_time_matrix[cust][cust] + current_time <= vehicle['max_route_time']:
                            if travel_time_matrix[route[-1]][cust] + service_time_matrix[cust][cust] + current_time < min_time:
                                min_time = travel_time_matrix[route[-1]][cust] + service_time_matrix[cust][cust] + current_time
                                next_customer = cust
                    
                    if next_customer is None:
                        break
                    
                    route.append(next_customer)
                    current_time += travel_time_matrix[route[-2]][next_customer] + service_time_matrix[next_customer][next_customer]
                    current_demand += demand_matrix[next_customer][next_customer]
                    remaining_customers.remove(next_customer)
                
                if current_demand <= vehicle['capacity']:
                    route.append(depot_id)
                    current_time += travel_time_matrix[route[-2]][depot_id]
                    
                    # Check time window violations
                    tw_violations = 0
                    for cust in route[1:-1]:
                        cust_idx = nodes[nodes['node_id'] == cust].index[0]
                        arrival_time = current_time - service_time_matrix[cust][cust]
                        if arrival_time < ready_time_matrix[cust_idx][cust_idx] or arrival_time > due_time_matrix[cust_idx][cust_idx]:
                            tw_violations += 1
                    
                    # Check route time
                    rt_violation = 0
                    if current_time > vehicle['max_route_time']:
                        rt_violation = 1
                    
                    if tw_violations == 0 and rt_violation == 0:
                        if current_time < best_cost:
                            best_cost = current_time
                            best_route = route
                            current_vehicle_id = vehicle['vehicle_id']
        
        if best_route:
            routes.append(best_route)
            for cust in best_route[1:-1]:
                unvisited_customers.remove(cust)
        else:
            # Fallback: create a route with just the first customer if no valid route found
            route = [depot_id, first_customer, depot_id]
            routes.append(route)
            unvisited_customers.remove(first_customer)
    
    # Create routes dataframe
    routes_df = pd.DataFrame(routes, columns=['vehicle_id', 'sequence', 'node_id'])
    routes_df['vehicle_id'] = routes_df['vehicle_id'].astype(str)
    routes_df['sequence'] = routes_df['vehicle_id'].cumcount() + 1
    
    # Calculate costs and violations
    total_distance = 0
    total_cost = 0
    tw_violations = 0
    rt_violations = 0
    cust_count = 0
    
    for route in routes:
        vehicle_id = route[0]
        vehicle = vehicle_info[vehicle_info['vehicle_id'] == vehicle_id].iloc[0]
        
        dist = 0
        time = 0
        tw_v = 0
        rt_v = 0
        
        for i in range(len(route) - 1):
            u, v = route[i], route[i+1]
            dist += distance_matrix[u][v]
            time += travel_time_matrix[u][v]
            
            if i > 0:
                cust_idx = nodes[nodes['node_id'] == route[i]].index[0]
                arrival_time = time - service_time_matrix[route[i]][route[i]]
                if arrival_time < ready_time_matrix[cust_idx][cust_idx] or arrival_time > due_time_matrix[cust_idx][cust_idx]:
                    tw_v += 1
        
        if time > vehicle['max_route_time']:
            rt_v += 1
        
        total_distance += dist
        total_cost += vehicle['fixed_cost'] + dist * vehicle['cost_per_distance']
        tw_violations += tw_v
        rt_violations += rt_v
        cust_count += len(route) - 2
    
    return routes_df, total_distance, total_cost, tw_violations, rt_violations, cust_count

def main():
    nodes, edges, vehicles = load_data()
    routes_df, dist, cost, tw_viol, rt_viol, cust_count = solve_vrp(nodes, edges, vehicles)
    
    # Save routes
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # Generate report
    report = f"""
# 冷链运输安排报告

## 路径成本
- 总行驶距离：{dist:.2f}
- 总成本：{cost:.2f}

## 约束满足情况
- 客户覆盖率：{cust_count/len(nodes[nodes['node_id'] != 'DEPOT']):.2%}
- 时间窗违规次数：{tw_viol}
- 路线时长违规次数：{rt_viol}
"""
    
    with open('submission/report.md', 'w') as f:
        f.write(report)

if __name__ == "__main__":
    main()
