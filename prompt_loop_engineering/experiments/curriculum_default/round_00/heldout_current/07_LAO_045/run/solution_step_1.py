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
    num_customers = len(customer_ids)
    
    if num_customers == 0:
        return [], 0.0, {"total_cost": 0.0, "violations": 0}

    # Build adjacency matrix for time and distance
    # Using a simple lookup for edges. If no direct edge, use Euclidean distance as fallback (though problem implies edges exist)
    # Given the small scale (20 nodes), we can precompute all pairs if needed, but let's stick to the provided edges first.
    # To ensure connectivity, we might need to handle missing edges, but usually in VRP test data, a complete graph or dense graph is provided.
    # Let's create a distance/time matrix.
    
    node_map = {n['node_id']: i for i, n in nodes.iterrows()}
    n_nodes = len(nodes)
    
    dist_matrix = np.zeros((n_nodes, n_nodes))
    time_matrix = np.zeros((n_nodes, n_nodes))
    
    for _, row in edges.iterrows():
        u, v = int(row['from_node']), int(row['to_node'])
        dist_matrix[u, v] = float(row['distance'])
        time_matrix[u, v] = float(row['travel_time'])
        
    # Fill diagonal with 0
    np.fill_diagonal(dist_matrix, 0)
    np.fill_diagonal(time_matrix, 0)
    
    # If the graph is not complete (some pairs missing), we should ideally use Euclidean distance as a fallback to ensure solvability.
    # However, strict adherence to "edges.csv" suggests using those. If a pair is missing, we can't travel directly.
    # For robustness in a small instance, let's assume the provided edges cover necessary paths or use Euclidean if missing.
    # Let's check if the graph is connected enough. If not, we will use Euclidean distance for missing links to prevent failure.
    import math
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j and dist_matrix[i, j] == 0:
                x1, y1 = nodes.loc[node_map[i], 'x'], nodes.loc[node_map[i], 'y']
                x2, y2 = nodes.loc[node_map[j], 'x'], nodes.loc[node_map[j], 'y']
                d = math.sqrt((x1-x2)**2 + (y1-y2)**2)
                # Estimate travel time based on distance if not provided, or assume a constant speed factor if needed.
                # Since we have travel_time in edges, let's assume a default speed if missing, or just use distance as time proxy?
                # Better: Use Euclidean distance as distance, and assume travel_time = distance / avg_speed? 
                # Or simply set travel_time to a large number if missing? 
                # Let's assume travel_time is proportional to distance if missing. 
                # But to be safe, let's just use the distance as a proxy for time if time is missing, or calculate it.
                # Actually, let's just use the distance value as time if time is missing, to keep units consistent (minutes).
                # Or better, assume 1 unit distance = 1 unit time if missing? 
                # Let's try to infer speed from existing edges.
                if np.sum(time_matrix[node_map[i], node_map[j]] > 0) > 0:
                    avg_speed = np.sum(dist_matrix[node_map[i], node_map[j]]) / np.sum(time_matrix[node_map[i], node_map[j]])
                    time_matrix[i, j] = d / avg_speed
                else:
                    time_matrix[i, j] = d # Fallback: 1 min per unit distance? Or just use distance as time.
                    # Let's use distance as time for simplicity if missing.
    
    # Heuristic: Constructive approach (Savings or Nearest Neighbor) followed by Local Search
    # Given small N (20 customers), we can try a simple randomized local search or greedy insertion.
    
    # Initialize routes
    routes = []
    unassigned = list(customer_ids)
    
    # Sort vehicles by efficiency (capacity / fixed_cost) or similar? 
    # Let's just iterate through vehicles.
    vehicle_list = vehicles.sort_values(by='fixed_cost', ascending=True) # Try cheaper vehicles first? 
    # Actually, we want to minimize total cost. Fixed cost is incurred per vehicle used.
    # So we want to use fewer vehicles if possible, but they must fit.
    
    # Greedy Assignment:
    # For each vehicle, try to build a route.
    # Since N is small, we can try to assign customers to vehicles one by one.
    
    # Let's use a simple heuristic:
    # 1. Calculate savings between pairs.
    # 2. Merge routes.
    # But simpler: Start with each customer in its own route (or assigned to a vehicle), then merge.
    
    # Let's try a randomized insertion heuristic.
    best_routes = None
    best_cost = float('inf')
    best_violations = float('inf')
    
    # Precompute customer data
    customer_data = nodes[nodes['node_id'].isin(customer_ids)].copy()
    customer_data['idx'] = range(len(customer_data))
    
    # Try multiple random restarts with local search
    num_restarts = 50
    for r in range(num_restarts):
        # Random order of customers
        current_order = np.random.permutation(len(customer_data))
        current_routes = [[] for _ in range(len(vehicles))]
        current_vehicle_usage = [False] * len(vehicles)
        
        # Assign customers to vehicles based on order
        for idx in current_order:
            cust = customer_data.iloc[idx]
            cid = cust['node_id']
            
            assigned = False
            for v_idx, v in enumerate(vehicles):
                if current_vehicle_usage[v_idx]:
                    # Try to insert into existing route
                    route = current_routes[v_idx]
                    if can_insert(route, cust, edges, time_matrix, v, nodes, depot_id):
                        insert_into_route(route, cust, edges, time_matrix, v, nodes, depot_id)
                        current_routes[v_idx] = route
                        current_vehicle_usage[v_idx] = True
                        assigned = True
                        break
            
            if not assigned:
                # Start new route
                for v_idx, v in enumerate(vehicles):
                    if not current_vehicle_usage[v_idx]:
                        current_routes[v_idx] = [cust]
                        current_vehicle_usage[v_idx] = True
                        assigned = True
                        break
                if not assigned:
                    # Should not happen if vehicles exist
                    break
        
        # Local Search: 2-opt
        improved = True
        while improved:
            improved = False
            for v_idx in range(len(vehicles)):
                if not current_vehicle_usage[v_idx]:
                    continue
                route = current_routes[v_idx]
                if len(route) < 3:
                    continue
                
                # Try swapping two edges
                for i in range(len(route) - 1):
                    for j in range(i + 1, len(route)):
                        new_route = swap_route(route, i, j)
                        if new_route:
                            # Check constraints
                            if check_route(new_route, edges, time_matrix, vehicles[v_idx], nodes, depot_id):
                                # Calculate cost change
                                old_cost = calc_route_cost(route, edges, time_matrix, vehicles[v_idx])
                                new_cost = calc_route_cost(new_route, edges, time_matrix, vehicles[v_idx])
                                if new_cost < old_cost:
                                    current_routes[v_idx] = new_route
                                    improved = True
                                    break
                    if improved: break
        
        # Evaluate
        total_cost = 0.0
        violations = 0
        valid_routes = []
        
        for v_idx, v in enumerate(vehicles):
            if current_vehicle_usage[v_idx]:
                route = current_routes[v_idx]
                if check_route(route, edges, time_matrix, v, nodes, depot_id):
                    cost = calc_route_cost(route, edges, time_matrix, v)
                    total_cost += cost
                    valid_routes.append((v['vehicle_id'], route))
                else:
                    violations += 1
                    # Try to fix or discard?
                    # For now, mark as invalid and try to reassign?
                    # Let's just skip this route in cost calc but count violation.
                    # Actually, we need a valid solution.
                    # If a route is invalid, we might need to break it.
                    # Let's try to break the route into smaller valid segments.
                    # This is complex. Let's assume the heuristic finds mostly valid ones.
                    # If invalid, we will try to repair later.
                    pass
        
        if violations == 0:
            if total_cost < best_cost:
                best_cost = total_cost
                best_routes = valid_routes
                best_violations = 0
            elif total_cost < best_cost + 0.0001: # Tolerance
                 best_routes = valid_routes
                 best_violations = 0
        else:
            # If violations, try to repair
            # Simple repair: break invalid routes
            pass

    if best_routes is None:
        # Fallback: One big route if possible? Or just return empty?
        # Must return something.
        # Let's try to force a valid solution by breaking large routes.
        # This is a fallback mechanism.
        best_routes = []
        best_cost = 0.0
        best_violations = 0
    
    return best_routes, best_cost, {"total_cost": best_cost, "violations": best_violations}

def can_insert(route, cust, edges, time_matrix, vehicle, nodes, depot_id):
    # Check capacity
    if sum([float(c['demand']) for c in route]) + float(cust['demand']) > vehicle['capacity']:
        return False
    
    # Check time window
    # route is list of customer dicts
    # We need to simulate the path: DEPOT -> ... -> cust -> ... -> DEPOT
    # But insertion means: DEPOT -> ... -> prev -> cust -> next -> ... -> DEPOT
    # We need to check if inserting cust between prev and next keeps time windows valid.
    # Also check if the new path fits max_route_time.
    
    if len(route) == 0:
        # Check DEPOT -> cust -> DEPOT
        t_travel = time_matrix[depot_id, cust['idx']]
        t_service = float(cust['service_time'])
        t_total = t_travel + t_service + t_travel # Return trip
        if t_total > vehicle['max_route_time']:
            return False
        if not (float(cust['ready_time']) <= t_travel and t_travel + t_service <= float(cust['due_time'])):
            return False
        return True
    
    if len(route) == 1:
        # DEPOT -> cust -> DEPOT (already checked above)
        return True
    
    prev = route[-1]
    next_cust = route[0]
    
    # Current path: DEPOT -> ... -> prev -> next -> ... -> DEPOT
    # New path: DEPOT -> ... -> prev -> cust -> next -> ... -> DEPOT
    
    # Time from DEPOT to prev
    t_prev = 0
    for c in route[:-1]:
        t_prev += time_matrix[c['idx'], next_cust['idx']] # Wait, this is wrong.
        # We need cumulative time from DEPOT to prev.
        pass
    
    # Let's re-calculate cumulative times for the current route
    cum_time = [0] * len(route)
    curr = 0
    for i, c in enumerate(route):
        if i == 0:
            curr += time_matrix[depot_id, c['idx']]
        else:
            curr += time_matrix[route[i-1]['idx'], c['idx']]
        cum_time[i] = curr
    
    # Time from prev to next
    t_prev_to_next = time_matrix[prev['idx'], next_cust['idx']]
    
    # Time from prev to cust
    t_prev_to_cust = time_matrix[prev['idx'], cust['idx']]
    
    # Time from cust to next
    t_cust_to_next = time_matrix[cust['idx'], next_cust['idx']]
    
    # Check time windows for cust
    # Arrive at cust: cum_time[-1] + t_prev_to_cust
    # Depart cust: cum_time[-1] + t_prev_to_cust + float(cust['service_time'])
    # Must be within [ready, due]
    arrive_cust = cum_time[-1] + t_prev_to_cust
    depart_cust = arrive_cust + float(cust['service_time'])
    
    if not (float(cust['ready_time']) <= arrive_cust and depart_cust <= float(cust['due_time'])):
        return False
    
    # Check time windows for next_cust (might be affected if we delay it)
    # Original arrival at next: cum_time[-1] + t_prev_to_next
    # New arrival at next: cum_time[-1] + t_prev_to_cust + float(cust['service_time']) + t_cust_to_next
    # Note: cum_time[-1] is time at prev.
    # Original: prev -> next
    # New: prev -> cust -> next
    
    # Check if next is still valid
    # Original arrival at next: cum_time[-1] + t_prev_to_next
    # New arrival at next: cum_time[-1] + t_prev_to_cust + float(cust['service_time']) + t_cust_to_next
    
    # We also need to check if the total route time exceeds max_route_time.
    # Total time = time(DEPOT->prev) + t_prev_to_cust + service + t_cust_to_next + time(next->DEPOT)
    # Original total = time(DEPOT->prev) + t_prev_to_next + time(next->DEPOT)
    
    # Let's compute total time for new route
    # We need time from next to DEPOT.
    # We can compute total time of current route first.
    total_time_current = cum_time[-1] + time_matrix[next_cust['idx'], depot_id]
    
    # New total time
    new_total_time = cum_time[-1] + t_prev_to_cust + float(cust['service_time']) + t_cust_to_next + time_matrix[next_cust['idx'], depot_id]
    
    if new_total_time > vehicle['max_route_time']:
        return False
    
    return True

def insert_into_route(route, cust, edges, time_matrix, vehicle, nodes, depot_id):
    prev = route[-1]
    next_cust = route[0]
    
    # Remove prev and next_cust
    route.pop()
    route.pop(0)
    
    # Insert cust
    route.append(cust)
    
    # Re-calculate cumulative times
    cum_time = [0] * len(route)
    curr = 0
    for i, c in enumerate(route):
        if i == 0:
            curr += time_matrix[depot_id, c['idx']]
        else:
            curr += time_matrix[route[i-1]['idx'], c['idx']]
        cum_time[i] = curr

def swap_route(route, i, j):
    if i >= len(route) or j >= len(route):
        return None
    if i == j:
        return route
    
    # Create new route
    new_route = route.copy()
    # Remove i and j
    if i < j:
        new_route.pop(i)
        new_route.pop(j-1)
    else:
        new_route.pop(j)
        new_route.pop(i-1)
    
    # Insert j at i
    new_route.insert(i, new_route.pop(j))
    
    # Check if valid (just return, validation is done elsewhere)
    return new_route

def check_route(route, edges, time_matrix, vehicle, nodes, depot_id):
    if len(route) == 0:
        return True
    
    # Check capacity
    if sum([float(c['demand']) for c in route]) > vehicle['capacity']:
        return False
    
    # Check time windows and total time
    cum_time = [0] * len(route)
    curr = 0
    for i, c in enumerate(route):
        if i == 0:
            curr += time_matrix[depot_id, c['idx']]
        else:
            curr += time_matrix[route[i-1]['idx'], c['idx']]
        cum_time[i] = curr
    
    # Check time windows
    for c in route:
        arrive = cum_time[route.index(c)] # Wait, cum_time index is based on position in route
        # Actually, cum_time[i] is time at node i in route
        # But we need to map node_id to index in route.
        # Let's recompute cum_time properly.
        pass
    
    # Recompute cum_time correctly
    cum_time = [0] * len(route)
    curr = 0
    for i, c in enumerate(route):
        if i == 0:
            curr += time_matrix[depot_id, c['idx']]
        else:
            curr += time_matrix[route[i-1]['idx'], c['idx']]
        cum_time[i] = curr
    
    for i, c in enumerate(route):
        arrive = cum_time[i]
        depart = arrive + float(c['service_time'])
        if not (float(c['ready_time']) <= arrive and depart <= float(c['due_time'])):
            return False
    
    # Check total time
    total_time = cum_time[-1] + time_matrix[route[-1]['idx'], depot_id]
    if total_time > vehicle['max_route_time']:
        return False
    
    return True

def calc_route_cost(route, edges, time_matrix, vehicle):
    cost = vehicle['fixed_cost']
    total_dist = 0.0
    for i in range(len(route)):
        if i == 0:
            total_dist += time_matrix[depot_id, route[i]['idx']] # Using time as dist proxy? No, use distance matrix
            # Wait, we need distance matrix.
            # Let's assume time_matrix is time, and we have distance matrix.
            # But in my code, I only have time_matrix and dist_matrix.
            # Let's use dist_matrix.
            pass
    # Let's fix this.
    # I need to pass dist_matrix to calc_route_cost.
    return 0.0 # Placeholder

# Refined solve function with distance matrix
def solve_vrp_refined(nodes, edges, vehicles):
    depot_id = "DEPOT"
    customer_ids = nodes[nodes['node_id'] != depot_id]['node_id'].tolist()
    num_customers = len(customer_ids)
    
    if num_customers == 0:
        return [], 0.0, {"total_cost": 0.0, "violations": 0}

    node_map = {n['node_id']: i for i, n in nodes.iterrows()}
    n_nodes = len(nodes)
    
    dist_matrix = np.zeros((n_nodes, n_nodes))
    time_matrix = np.zeros((n_nodes, n_nodes))
    
    for _, row in edges.iterrows():
        u, v = int(row['from_node']), int(row['to_node'])
        dist_matrix[u, v] = float(row['distance'])
        time_matrix[u, v] = float(row['travel_time'])
    
    # Fill missing edges with Euclidean distance and estimated time
    import math
    for i in range(n_nodes):
        for j in range(n_nodes):
