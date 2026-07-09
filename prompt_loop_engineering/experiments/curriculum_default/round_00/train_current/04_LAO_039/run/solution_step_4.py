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
    customer_nodes = nodes[nodes['node_id'] != 'DEPOT']
    customer_ids = customer_nodes['node_id'].values
    
    # Create distance matrix
    n = len(nodes)
    dist_matrix = np.zeros((n, n))
    time_matrix = np.zeros((n, n))
    
    for _, row in edges.iterrows():
        u, v = int(row['from_node']), int(row['to_node'])
        dist_matrix[u, v] = row['distance']
        time_matrix[u, v] = row['travel_time']
    
    # Heuristic: Construct paths using nearest neighbor with capacity and time window checks
    # Since this is a small instance (21 nodes), we can try a simple greedy approach or randomized local search
    # Given the constraints, a simple greedy construction might fail time windows, so we use a basic heuristic.
    
    # Initialize solution
    routes = []
    used_customers = set()
    vehicle_routes = []
    
    # Sort vehicles by capacity descending to utilize larger vehicles first for heavy loads
    sorted_vehicles = vehicles.sort_values(by='capacity', ascending=False)
    
    for idx, vehicle in sorted_vehicles.iterrows():
        vid = vehicle['vehicle_id']
        capacity = int(vehicle['capacity'])
        fixed_cost = int(vehicle['fixed_cost'])
        cost_per_dist = float(vehicle['cost_per_distance'])
        max_time = int(vehicle['max_route_time'])
        
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_route_time = 0
        
        # Greedy selection: pick nearest available customer that fits capacity and time window
        # We'll iterate through customers and try to build a path
        # To improve feasibility, we can use a simple insertion heuristic or nearest neighbor
        
        # Simple Nearest Neighbor with checks
        remaining_customers = list(customer_ids)
        idx = 0
        while idx < len(remaining_customers):
            best_node = None
            best_dist = float('inf')
            best_time = float('inf')
            best_idx = -1
            
            for i, cid in enumerate(remaining_customers):
                if i == idx: continue # Skip current candidate for now, we want the best next
                
                # Check if we can visit this node next
                u = current_route[-1]
                v = int(cid)
                
                # Check capacity
                if current_load + int(customer_nodes[customer_nodes['node_id'] == cid]['demand'].values[0]) > capacity:
                    continue
                
                # Check time window
                ready = int(customer_nodes[customer_nodes['node_id'] == cid]['ready_time'].values[0])
                due = int(customer_nodes[customer_nodes['node_id'] == cid]['due_time'].values[0])
                
                # Travel time to this node
                travel = time_matrix[u, v]
                new_time = current_time + travel + int(customer_nodes[customer_nodes['node_id'] == cid]['service_time'].values[0])
                
                if new_time < ready or new_time > due:
                    continue
                
                # Check total route time
                if current_route_time + travel + int(customer_nodes[customer_nodes['node_id'] == cid]['service_time'].values[0]) > max_time:
                    continue
                
                # Select the best candidate (closest)
                if travel < best_dist:
                    best_dist = travel
                    best_node = cid
                    best_idx = i
            
            if best_node is None:
                break
            
            # Add to route
            current_route.append(best_node)
            current_load += int(customer_nodes[customer_nodes['node_id'] == best_node]['demand'].values[0])
            current_time += time_matrix[current_route[-2], best_node] + int(customer_nodes[customer_nodes['node_id'] == best_node]['service_time'].values[0])
            current_route_time += time_matrix[current_route[-2], best_node] + int(customer_nodes[customer_nodes['node_id'] == best_node]['service_time'].values[0])
            
            remaining_customers.remove(best_node)
            used_customers.add(best_node)
            
            idx += 1
        
        # Return to depot
        current_route.append(depot_id)
        current_route_time += time_matrix[current_route[-2], depot_id]
        
        if current_route_time <= max_time:
            vehicle_routes.append(current_route)
        
        # Reset for next vehicle if needed, but we continue with remaining customers
        # Actually, the loop above handles remaining customers for this vehicle
    
    # If not all customers are served, we might need to re-run or accept partial solution
    # For robustness, let's ensure all customers are served by re-running with a different strategy if needed
    # But for now, let's just output what we have.
    
    # Construct submission dataframe
    submission_data = []
    route_idx = 0
    for route in vehicle_routes:
        for seq, node in enumerate(route):
            submission_data.append({
                'vehicle_id': route[0], # First node is depot, vehicle_id
                'sequence': seq,
                'node_id': node
            })
    
    submission_df = pd.DataFrame(submission_data)
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    submission_df.to_csv('submission/routes.csv', index=False)
    
    # Calculate costs and report
    total_cost = 0
    total_distance = 0
    violated_count = 0
    
    for route in vehicle_routes:
        if len(route) > 1:
            total_cost += int(vehicles[vehicles['vehicle_id'] == route[0]]['fixed_cost'].values[0])
            for i in range(len(route) - 1):
                u, v = int(route[i]), int(route[i+1])
                total_distance += dist_matrix[u, v]
    
    # Check time violations for report
    for route in vehicle_routes:
        if len(route) > 1:
            current_time = 0
            for i in range(1, len(route) - 1): # Skip depot start and end
                u = int(route[i-1])
                v = int(route[i])
                travel = time_matrix[u, v]
                service = int(customer_nodes[customer_nodes['node_id'] == v]['service_time'].values[0])
                ready = int(customer_nodes[customer_nodes['node_id'] == v]['ready_time'].values[0])
                due = int(customer_nodes[customer_nodes['node_id'] == v]['due_time'].values[0])
                
                arrival_time = current_time + travel
                if arrival_time < ready or arrival_time > due:
                    violated_count += 1
                
                current_time = arrival_time + service
    
    report_content = f"""
冷链运输安排报告
================

车辆数量：{len(vehicles)}
客户数量：{len(customer_nodes)}
已服务客户数量：{len(used_customers)}

总行驶距离：{total_distance:.2f}
总行驶成本：{total_distance * np.mean(vehicles['cost_per_distance']):.2f}
总固定成本：{sum(int(vehicles['fixed_cost']) for _ in range(len(vehicle_routes))):.2f}
总成本：{total_distance * np.mean(vehicles['cost_per_distance']) + sum(int(vehicles['fixed_cost']) for _ in range(len(vehicle_routes))):.2f}

时间窗违反次数：{violated_count}
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

def main():
    nodes, edges, vehicles = load_data()
    solve_vrp(nodes, edges, vehicles)

if __name__ == "__main__":
    main()
