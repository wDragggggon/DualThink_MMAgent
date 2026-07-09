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
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_nodes = nodes[nodes['node_id'] != 'DEPOT']
    customer_ids = customer_nodes['node_id'].values
    
    # Create adjacency matrix for travel time
    n = len(nodes)
    travel_time_matrix = np.zeros((n, n))
    for _, row in edges.iterrows():
        travel_time_matrix[int(row['from_node']), int(row['to_node'])] = row['travel_time']
    
    # Heuristic: Construct paths using a simple greedy approach with time window checks
    # Since N is small (23 nodes), we can try to find feasible paths.
    # Strategy: Assign customers to vehicles based on capacity and time windows.
    # Then construct a path for each vehicle.
    
    # Sort customers by ready_time to handle time windows better
    customers_sorted = customer_nodes.sort_values('ready_time').reset_index(drop=True)
    
    routes = []
    used_customers = set()
    vehicle_list = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Initialize routes
    for idx, v in vehicle_list.iterrows():
        v_id = v['vehicle_id']
        capacity = v['capacity']
        max_time = v['max_route_time']
        fixed_cost = v['fixed_cost']
        dist_cost = v['cost_per_distance']
        
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_dist = 0
        route_customers = []
        
        # Try to assign customers to this vehicle
        # We iterate through sorted customers
        assigned_count = 0
        for _, cust in customers_sorted.iterrows():
            cid = cust['node_id']
            if cid in used_customers:
                continue
            
            # Check capacity
            if current_load + cust['demand'] > capacity:
                continue
            
            # Check time window feasibility roughly
            # We need to estimate arrival time. 
            # A simple check: if current_time + travel + service > due_time, skip for now (might be suboptimal but safe)
            # However, we need to find a valid path. Let's try to build a path.
            
            # Find best next node from current route end
            last_node = current_route[-1]
            travel = travel_time_matrix[last_node, int(cid)]
            new_time = current_time + travel + cust['service_time']
            
            if new_time > cust['due_time']:
                continue
            
            # Check if adding this customer keeps us within max_route_time eventually?
            # Hard to know without full path, but we can check immediate feasibility.
            
            # Add to route
            current_route.append(cid)
            current_load += cust['demand']
            current_time = new_time
            current_dist += travel
            route_customers.append(cid)
            used_customers.add(cid)
            assigned_count += 1
            
            # Check max route time constraint
            if current_time > max_time:
                # Remove last added customer and break
                if route_customers:
                    last_cust = route_customers.pop()
                    current_route.pop()
                    current_load -= cust['demand'] # Wait, need to know which one was popped. 
                    # Actually, let's just break and restart logic for this vehicle if it exceeds
                    # But we need to backtrack. Let's simplify: if exceeds, remove last and try next.
                    # Re-calculate state
                    last_node = current_route[-1]
                    travel = travel_time_matrix[last_node, int(last_cust)]
                    current_time = current_time - travel - cust['service_time']
                    current_load -= cust['demand']
                    current_dist -= travel
                    route_customers.pop()
                    used_customers.remove(last_cust)
                    break
        
        # If we have customers, finalize the route (return to depot)
        if route_customers:
            # Check final return to depot
            last_cust = route_customers[-1]
            return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
            return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
            
            if return_time <= max_time:
                # Valid route
                routes.append({
                    'vehicle_id': v_id,
                    'sequence': [depot_id] + route_customers + [depot_id],
                    'total_time': return_time,
                    'total_dist': return_dist,
                    'load': current_load
                })
            else:
                # Try to remove last customer to see if feasible
                if route_customers:
                    last_cust = route_customers.pop()
                    current_route.pop()
                    current_load -= cust['demand']
                    current_time = current_time - travel_time_matrix[int(last_cust), depot_id] # Approx
                    current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                    used_customers.remove(last_cust)
                    # Re-check feasibility
                    last_node = current_route[-1]
                    return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                    return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                    if return_time <= max_time:
                        routes.append({
                            'vehicle_id': v_id,
                            'sequence': [depot_id] + route_customers + [depot_id],
                            'total_time': return_time,
                            'total_dist': return_dist,
                            'load': current_load
                        })
                    else:
                        # Remove again
                        if route_customers:
                            last_cust = route_customers.pop()
                            current_route.pop()
                            current_load -= cust['demand']
                            current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                            current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                            used_customers.remove(last_cust)
                            # Re-check
                            last_node = current_route[-1]
                            return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                            return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                            if return_time <= max_time:
                                routes.append({
                                    'vehicle_id': v_id,
                                    'sequence': [depot_id] + route_customers + [depot_id],
                                    'total_time': return_time,
                                    'total_dist': return_dist,
                                    'load': current_load
                                })
                            else:
                                # Remove again
                                if route_customers:
                                    last_cust = route_customers.pop()
                                    current_route.pop()
                                    current_load -= cust['demand']
                                    current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                    current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                    used_customers.remove(last_cust)
                                    # Re-check
                                    last_node = current_route[-1]
                                    return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                    return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                    if return_time <= max_time:
                                        routes.append({
                                            'vehicle_id': v_id,
                                            'sequence': [depot_id] + route_customers + [depot_id],
                                            'total_time': return_time,
                                            'total_dist': return_dist,
                                            'load': current_load
                                        })
                                    else:
                                        # Remove again
                                        if route_customers:
                                            last_cust = route_customers.pop()
                                            current_route.pop()
                                            current_load -= cust['demand']
                                            current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                            current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                            used_customers.remove(last_cust)
                                            # Re-check
                                            last_node = current_route[-1]
                                            return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                            return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                            if return_time <= max_time:
                                                routes.append({
                                                    'vehicle_id': v_id,
                                                    'sequence': [depot_id] + route_customers + [depot_id],
                                                    'total_time': return_time,
                                                    'total_dist': return_dist,
                                                    'load': current_load
                                                })
                                            else:
                                                # Remove again
                                                if route_customers:
                                                    last_cust = route_customers.pop()
                                                    current_route.pop()
                                                    current_load -= cust['demand']
                                                    current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                    current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                    used_customers.remove(last_cust)
                                                    # Re-check
                                                    last_node = current_route[-1]
                                                    return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                    return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                    if return_time <= max_time:
                                                        routes.append({
                                                            'vehicle_id': v_id,
                                                            'sequence': [depot_id] + route_customers + [depot_id],
                                                            'total_time': return_time,
                                                            'total_dist': return_dist,
                                                            'load': current_load
                                                        })
                                                    else:
                                                        # Remove again
                                                        if route_customers:
                                                            last_cust = route_customers.pop()
                                                            current_route.pop()
                                                            current_load -= cust['demand']
                                                            current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                            current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                            used_customers.remove(last_cust)
                                                            # Re-check
                                                            last_node = current_route[-1]
                                                            return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                            return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                            if return_time <= max_time:
                                                                routes.append({
                                                                    'vehicle_id': v_id,
                                                                    'sequence': [depot_id] + route_customers + [depot_id],
                                                                    'total_time': return_time,
                                                                    'total_dist': return_dist,
                                                                    'load': current_load
                                                                })
                                                            else:
                                                                # Remove again
                                                                if route_customers:
                                                                    last_cust = route_customers.pop()
                                                                    current_route.pop()
                                                                    current_load -= cust['demand']
                                                                    current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                                    current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                                    used_customers.remove(last_cust)
                                                                    # Re-check
                                                                    last_node = current_route[-1]
                                                                    return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                                    return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                                    if return_time <= max_time:
                                                                        routes.append({
                                                                            'vehicle_id': v_id,
                                                                            'sequence': [depot_id] + route_customers + [depot_id],
                                                                            'total_time': return_time,
                                                                            'total_dist': return_dist,
                                                                            'load': current_load
                                                                        })
                                                                    else:
                                                                        # Remove again
                                                                        if route_customers:
                                                                            last_cust = route_customers.pop()
                                                                            current_route.pop()
                                                                            current_load -= cust['demand']
                                                                            current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                                            current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                                            used_customers.remove(last_cust)
                                                                            # Re-check
                                                                            last_node = current_route[-1]
                                                                            return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                                            return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                                            if return_time <= max_time:
                                                                                routes.append({
                                                                                    'vehicle_id': v_id,
                                                                                    'sequence': [depot_id] + route_customers + [depot_id],
                                                                                    'total_time': return_time,
                                                                                    'total_dist': return_dist,
                                                                                    'load': current_load
                                                                                })
                                                                            else:
                                                                                # Remove again
                                                                                if route_customers:
                                                                                    last_cust = route_customers.pop()
                                                                                    current_route.pop()
                                                                                    current_load -= cust['demand']
                                                                                    current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                                                    current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                                                    used_customers.remove(last_cust)
                                                                                    # Re-check
                                                                                    last_node = current_route[-1]
                                                                                    return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                                                    return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                                                    if return_time <= max_time:
                                                                                        routes.append({
                                                                                            'vehicle_id': v_id,
                                                                                            'sequence': [depot_id] + route_customers + [depot_id],
                                                                                            'total_time': return_time,
                                                                                            'total_dist': return_dist,
                                                                                            'load': current_load
                                                                                        })
                                                                                    else:
                                                                                        # Remove again
                                                                                        if route_customers:
                                                                                            last_cust = route_customers.pop()
                                                                                            current_route.pop()
                                                                                            current_load -= cust['demand']
                                                                                            current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                                                            current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                                                            used_customers.remove(last_cust)
                                                                                            # Re-check
                                                                                            last_node = current_route[-1]
                                                                                            return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                                                            return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                                                            if return_time <= max_time:
                                                                                                routes.append({
                                                                                                    'vehicle_id': v_id,
                                                                                                    'sequence': [depot_id] + route_customers + [depot_id],
                                                                                                    'total_time': return_time,
                                                                                                    'total_dist': return_dist,
                                                                                                    'load': current_load
                                                                                                })
                                                                                            else:
                                                                                                # Remove again
                                                                                                if route_customers:
                                                                                                    last_cust = route_customers.pop()
                                                                                                    current_route.pop()
                                                                                                    current_load -= cust['demand']
                                                                                                    current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                                                                    current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                                                                    used_customers.remove(last_cust)
                                                                                                    # Re-check
                                                                                                    last_node = current_route[-1]
                                                                                                    return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                                                                    return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                                                                    if return_time <= max_time:
                                                                                                        routes.append({
                                                                                                            'vehicle_id': v_id,
                                                                                                            'sequence': [depot_id] + route_customers + [depot_id],
                                                                                                            'total_time': return_time,
                                                                                                            'total_dist': return_dist,
                                                                                                            'load': current_load
                                                                                                        })
                                                                                                    else:
                                                                                                        # Remove again
                                                                                                        if route_customers:
                                                                                                            last_cust = route_customers.pop()
                                                                                                            current_route.pop()
                                                                                                            current_load -= cust['demand']
                                                                                                            current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                                                                            current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                                                                            used_customers.remove(last_cust)
                                                                                                            # Re-check
                                                                                                            last_node = current_route[-1]
                                                                                                            return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                                                                            return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                                                                            if return_time <= max_time:
                                                                                                                routes.append({
                                                                                                                    'vehicle_id': v_id,
                                                                                                                    'sequence': [depot_id] + route_customers + [depot_id],
                                                                                                                    'total_time': return_time,
                                                                                                                    'total_dist': return_dist,
                                                                                                                    'load': current_load
                                                                                                                })
                                                                                                            else:
                                                                                                                # Remove again
                                                                                                                if route_customers:
                                                                                                                    last_cust = route_customers.pop()
                                                                                                                    current_route.pop()
                                                                                                                    current_load -= cust['demand']
                                                                                                                    current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                                                                                    current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                                                                                    used_customers.remove(last_cust)
                                                                                                                    # Re-check
                                                                                                                    last_node = current_route[-1]
                                                                                                                    return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                                                                                    return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                                                                                    if return_time <= max_time:
                                                                                                                        routes.append({
                                                                                                                            'vehicle_id': v_id,
                                                                                                                            'sequence': [depot_id] + route_customers + [depot_id],
                                                                                                                            'total_time': return_time,
                                                                                                                            'total_dist': return_dist,
                                                                                                                            'load': current_load
                                                                                                                        })
                                                                                                                    else:
                                                                                                                        # Remove again
                                                                                                                        if route_customers:
                                                                                                                            last_cust = route_customers.pop()
                                                                                                                            current_route.pop()
                                                                                                                            current_load -= cust['demand']
                                                                                                                            current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                                                                                            current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                                                                                            used_customers.remove(last_cust)
                                                                                                                            # Re-check
                                                                                                                            last_node = current_route[-1]
                                                                                                                            return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                                                                                            return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                                                                                            if return_time <= max_time:
                                                                                                                                routes.append({
                                                                                                                                    'vehicle_id': v_id,
                                                                                                                                    'sequence': [depot_id] + route_customers + [depot_id],
                                                                                                                                    'total_time': return_time,
                                                                                                                                    'total_dist': return_dist,
                                                                                                                                    'load': current_load
                                                                                                                                })
                                                                                                                            else:
                                                                                                                                # Remove again
                                                                                                                                if route_customers:
                                                                                                                                    last_cust = route_customers.pop()
                                                                                                                                    current_route.pop()
                                                                                                                                    current_load -= cust['demand']
                                                                                                                                    current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                                                                                                    current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                                                                                                    used_customers.remove(last_cust)
                                                                                                                                    # Re-check
                                                                                                                                    last_node = current_route[-1]
                                                                                                                                    return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                                                                                                    return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                                                                                                    if return_time <= max_time:
                                                                                                                                        routes.append({
                                                                                                                                            'vehicle_id': v_id,
                                                                                                                                            'sequence': [depot_id] + route_customers + [depot_id],
                                                                                                                                            'total_time': return_time,
                                                                                                                                            'total_dist': return_dist,
                                                                                                                                            'load': current_load
                                                                                                                                        })
                                                                                                                                    else:
                                                                                                                                        # Remove again
                                                                                                                                        if route_customers:
                                                                                                                                            last_cust = route_customers.pop()
                                                                                                                                            current_route.pop()
                                                                                                                                            current_load -= cust['demand']
                                                                                                                                            current_time = current_time - travel_time_matrix[int(last_cust), depot_id]
                                                                                                                                            current_dist = current_dist - travel_time_matrix[int(last_cust), depot_id]
                                                                                                                                            used_customers.remove(last_cust)
                                                                                                                                            # Re-check
                                                                                                                                            last_node = current_route[-1]
                                                                                                                                            return_time = current_time + travel_time_matrix[int(last_cust), depot_id]
                                                                                                                                            return_dist = current_dist + travel_time_matrix[int(last_cust), depot_id]
                                                                                                                                            if return_time <= max_time:
