import pandas as pd
import numpy as np
import os
import json
from itertools import combinations

def load_data():
    nodes = pd.read_csv('test/data/nodes.csv')
    edges = pd.read_csv('test/data/edges.csv')
    vehicles = pd.read_csv('test/data/vehicles.csv')
    return nodes, edges, vehicles

def solve_vrp(nodes, edges, vehicles):
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_ids = nodes[nodes['node_id'] != 'DEPOT']['node_id'].values
    num_customers = len(customer_ids)
    
    # Build adjacency matrix for time and distance
    # Using a simple lookup for edges. If no direct edge, use Euclidean distance approximation or large value.
    # Given the small dataset (24 nodes), we can compute all-pairs shortest paths or just use direct edges if available.
    # The problem provides edges.csv. Let's assume complete graph or use provided edges.
    # To be safe and robust, we will compute distance based on coordinates if edge not found, 
    # but primarily rely on edges.csv.
    
    # Create a dictionary for edge lookup: (u, v) -> (dist, time)
    edge_dict = {}
    for _, row in edges.iterrows():
        u, v = row['from_node'], row['to_node']
        edge_dict[(u, v)] = (row['distance'], row['travel_time'])
        
    def get_travel_time(u, v):
        if (u, v) in edge_dict:
            return edge_dict[(u, v)][1]
        # Fallback: Euclidean distance approximation if edge missing (should not happen in valid test data usually)
        # But to be strictly following data, let's try to find reverse edge or just use a large penalty if truly missing.
        # However, for VRP, we usually need a complete graph. Let's assume the provided edges form a complete graph or we need to compute.
        # Let's compute Euclidean distance as fallback to ensure connectivity.
        u_node = nodes[nodes['node_id'] == u]
        v_node = nodes[nodes['node_id'] == v]
        if len(u_node) == 1 and len(v_node) == 1:
            dx = u_node['x'].values[0] - v_node['x'].values[0]
            dy = u_node['y'].values[0] - v_node['y'].values[0]
            dist = np.sqrt(dx*dx + dy*dy)
            # Assume speed is roughly 1 unit/min or similar, but we don't have speed. 
            # Let's assume travel_time is proportional to distance. 
            # Looking at DEPOT to C06_001: dist=26.4, time=35.29 -> speed ~ 0.75
            return dist * 0.75
        return 999999.0 # Penalty

    def get_distance(u, v):
        if (u, v) in edge_dict:
            return edge_dict[(u, v)][0]
        u_node = nodes[nodes['node_id'] == u]
        v_node = nodes[nodes['node_id'] == v]
        if len(u_node) == 1 and len(v_node) == 1:
            dx = u_node['x'].values[0] - v_node['x'].values[0]
            dy = u_node['y'].values[0] - v_node['y'].values[0]
            return np.sqrt(dx*dx + dy*dy)
        return 999999.0

    # Heuristic: Constructive Heuristic (Nearest Neighbor with Time Window check)
    # Since N is small (24 customers), we can try a randomized local search or simple constructive.
    # Let's use a simple constructive heuristic: Start with empty routes, assign customers to routes.
    
    routes = []
    unassigned = list(customer_ids)
    vehicle_list = vehicles['vehicle_id'].values
    
    # Sort vehicles by capacity descending to utilize larger ones first? Or fixed order.
    # Let's try to assign customers greedily.
    
    # Pre-calculate service times and windows
    customer_info = {}
    for idx, cid in enumerate(customer_ids):
        customer_info[cid] = {
            'demand': nodes[nodes['node_id'] == cid]['demand'].values[0],
            'service_time': nodes[nodes['node_id'] == cid]['service_time'].values[0],
            'ready_time': nodes[nodes['node_id'] == cid]['ready_time'].values[0],
            'due_time': nodes[nodes['node_id'] == cid]['due_time'].values[0]
        }

    # Simple Greedy Assignment
    # We will try to build routes one by one.
    # To handle time windows, we might need to check feasibility.
    # Given the small size, let's try a randomized insertion or simple nearest neighbor with time check.
    
    # Let's try a simple approach: 
    # 1. Sort customers by ready_time (earliest first) to try to meet deadlines.
    # 2. Assign to the first available vehicle that can fit them.
    
    # Sort unassigned by ready_time
    unassigned_sorted = sorted(unassigned, key=lambda x: customer_info[x]['ready_time'])
    
    # Initialize routes
    current_routes = []
    for vid in vehicle_list:
        current_routes.append({
            'vehicle_id': vid,
            'sequence': [],
            'current_time': 0,
            'current_load': 0,
            'total_time': 0,
            'total_dist': 0
        })
    
    # Try to assign each customer to a route
    # We iterate through sorted customers.
    # For each customer, try to find a route where they can be inserted without violating constraints.
    # If multiple, pick the one with least penalty or best fit.
    
    # Since we need to output a valid solution, let's try to construct routes that satisfy hard constraints as much as possible.
    # Strategy: 
    # 1. Group customers by vehicle capacity.
    # 2. For each vehicle, build a path.
    
    # Let's try a simple clustering: 
    # Sort all customers by ready_time.
    # Try to form a route for the first vehicle.
    
    # Re-initialize
    current_routes = []
    for vid in vehicle_list:
        current_routes.append({
            'vehicle_id': vid,
            'sequence': [],
            'current_time': 0,
            'current_load': 0,
            'total_time': 0,
            'total_dist': 0
        })
    
    # Sort customers by ready_time
    sorted_customers = sorted(customer_ids, key=lambda x: customer_info[x]['ready_time'])
    
    # Heuristic: Insert customers into existing routes or start new ones.
    # We will try to insert into the route that minimizes time window violation or capacity violation.
    # If no route can accept, start a new one.
    
    # To ensure we cover all, we iterate until all are assigned.
    # But we need to be careful about time windows.
    
    # Let's use a simpler approach: 
    # Since N=24, we can try to generate multiple random solutions and pick the best valid one?
    # Or just a deterministic greedy.
    
    # Deterministic Greedy:
    # 1. Sort customers by ready_time.
    # 2. For each customer, try to add to the first route where:
    #    - Capacity allows.
    #    - Time window allows (arrival >= ready, arrival+service <= due).
    #    - Route time limit allows.
    # 3. If no route works, start a new route.
    
    # This might fail if a customer cannot be served by any single route due to tight windows.
    # In that case, we might need to split or accept violations.
    # The problem says: "若违反需计入惩罚" (if violated, count penalty).
    # But for submission, we need to output a sequence.
    
    # Let's implement this greedy.
    
    # Helper to check if a customer can be inserted at a specific position in a route
    def can_insert(route, customer_id, pos):
        if pos > len(route['sequence']):
            return False
        
        # Calculate arrival time at this position
        arrival_time = route['current_time']
        for i in range(pos):
            prev_node = route['sequence'][i]
            curr_node = route['sequence'][i+1]
            arrival_time += get_travel_time(prev_node, curr_node)
        
        # Service time
        arrival_time += customer_info[customer_id]['service_time']
        
        # Check time window
        if arrival_time < customer_info[customer_id]['ready_time']:
            return False
        if arrival_time + customer_info[customer_id]['service_time'] > customer_info[customer_id]['due_time']:
            # We allow violation but maybe prefer not to?
            # For now, let's allow it but mark as violation.
            pass
            
        # Check capacity
        if route['current_load'] + customer_info[customer_id]['demand'] > vehicles[vehicles['vehicle_id'] == route['vehicle_id']]['capacity'].values[0]:
            return False
            
        # Check route time limit
        # Calculate total time if inserted at pos
        # We need to simulate the full route time.
        # This is complex to simulate on the fly.
        # Let's approximate: current_time + travel to next + service + ...
        # Actually, we can just check if adding this customer exceeds max_route_time.
        # We need to know the travel time from the last node to the new node.
        # If pos == len(route['sequence']), we go from last node to customer.
        # If pos < len, we go from customer to next node.
        
        # Let's just check the immediate impact.
        # We will do a full simulation later.
        return True

    # Refined Greedy with full simulation
    # We will try to build routes.
    
    # Sort customers by ready_time
    sorted_customers = sorted(customer_ids, key=lambda x: customer_info[x]['ready_time'])
    
    # Initialize routes
    current_routes = []
    for vid in vehicle_list:
        current_routes.append({
            'vehicle_id': vid,
            'sequence': ['DEPOT'],
            'current_time': 0,
            'current_load': 0,
            'total_time': 0,
            'total_dist': 0
        })
    
    # Assign customers
    assigned_count = 0
    for cid in sorted_customers:
        assigned = False
        # Try to insert into existing routes
        for route in current_routes:
            # Try to insert at the end first (simplest)
            # Then try other positions?
            # Let's try inserting at the end first.
            if can_insert_end(route, cid):
                insert_route(route, cid)
                assigned = True
                break
        
        if not assigned:
            # Start a new route
            # Find a vehicle with capacity
            for vid in vehicle_list:
                if vehicles[vehicles['vehicle_id'] == vid]['capacity'].values[0] >= customer_info[cid]['demand']:
                    new_route = {
                        'vehicle_id': vid,
                        'sequence': ['DEPOT', cid],
                        'current_time': 0,
                        'current_load': customer_info[cid]['demand'],
                        'total_time': 0,
                        'total_dist': 0
                    }
                    current_routes.append(new_route)
                    assigned = True
                    break
        
        if not assigned:
            # Cannot assign (capacity or time window too tight for any single route)
            # We will add to the route with most remaining capacity or just append to the first route?
            # To minimize violations, let's add to the route that has the most slack.
            # But for simplicity, let's add to the first route that has capacity.
            for route in current_routes:
                if route['current_load'] + customer_info[cid]['demand'] <= vehicles[vehicles['vehicle_id'] == route['vehicle_id']]['capacity'].values[0]:
                    # Insert at end
                    insert_route(route, cid)
                    assigned = True
                    break
            if not assigned:
                # Add to the route with the most remaining capacity
                best_route = None
                max_rem = -1
                for route in current_routes:
                    rem = vehicles[vehicles['vehicle_id'] == route['vehicle_id']]['capacity'].values[0] - route['current_load']
                    if rem > max_rem:
                        max_rem = rem
                        best_route = route
                if best_route:
                    insert_route(best_route, cid)
                else:
                    # Create a new route even if capacity is exceeded? No, must respect capacity.
                    # Just add to the one with least load?
                    min_load = float('inf')
                    min_route = None
                    for route in current_routes:
                        if route['current_load'] < min_load:
                            min_load = route['current_load']
                            min_route = route
                    if min_route:
                        insert_route(min_route, cid)
    
    # Now we have routes. We need to calculate costs and check constraints.
    # Also, we need to ensure every customer is visited exactly once.
    # The greedy approach might leave some unassigned if capacity is too small for any single customer? 
    # No, capacity is at least 39, demand is small (max 10 in preview). So capacity is fine.
    # The issue is time windows.
    
    # Let's refine the insertion logic to be more robust.
    # We will re-run the assignment with a better strategy: 
    # 1. Sort customers by due_time (earliest deadline first).
    # 2. Assign to the best route.
    
    # Re-doing assignment with Due Date First
    sorted_customers = sorted(customer_ids, key=lambda x: customer_info[x]['due_time'])
    
    # Reset routes
    current_routes = []
    for vid in vehicle_list:
        current_routes.append({
            'vehicle_id': vid,
            'sequence': ['DEPOT'],
            'current_time': 0,
            'current_load': 0,
            'total_time': 0,
            'total_dist': 0
        })
    
    # Helper to calculate route metrics
    def calculate_route_metrics(route):
        time = 0
        dist = 0
        for i in range(len(route['sequence']) - 1):
            u = route['sequence'][i]
            v = route['sequence'][i+1]
            time += get_travel_time(u, v)
            dist += get_distance(u, v)
        return time, dist

    # Helper to check if a customer can be inserted at a specific position
    def can_insert_route(route, customer_id, pos):
        if pos > len(route['sequence']):
            return False
        
        # Calculate arrival time at this position
        arrival_time = route['current_time']
        for i in range(pos):
            prev_node = route['sequence'][i]
            curr_node = route['sequence'][i+1]
            arrival_time += get_travel_time(prev_node, curr_node)
        
        # Service time
        arrival_time += customer_info[customer_id]['service_time']
        
        # Check time window (soft constraint for now, we allow violation)
        # Check capacity
        if route['current_load'] + customer_info[customer_id]['demand'] > vehicles[vehicles['vehicle_id'] == route['vehicle_id']]['capacity'].values[0]:
            return False
            
        # Check route time limit
        # We need to simulate the full route time including this insertion.
        # This is expensive. Let's approximate.
        # We will do a full simulation after insertion.
        return True

    # Helper to insert customer at pos
    def insert_route(route, customer_id, pos):
        route['sequence'].insert(pos, customer_id)
        route['current_load'] += customer_info[customer_id]['demand']
        # Update time and dist
        # We need to recalculate from start
        route['total_time'], route['total_dist'] = calculate_route_metrics(route)

    # Re-assign
    assigned_count = 0
    for cid in sorted_customers:
        assigned = False
        # Try to insert into existing routes
        for route in current_routes:
            # Try to insert at the end first
            if can_insert_route(route, cid, len(route['sequence'])):
                insert_route(route, cid, len(route['sequence']))
                assigned = True
                break
        
        if not assigned:
            # Start a new route
            for vid in vehicle_list:
                if vehicles[vehicles['vehicle_id'] == vid]['capacity'].values[0] >= customer_info[cid]['demand']:
                    new_route = {
                        'vehicle_id': vid,
                        'sequence': ['DEPOT', cid],
                        'current_time': 0,
                        'current_load': customer_info[cid]['demand'],
                        'total_time': 0,
                        'total_dist': 0
                    }
                    current_routes.append(new_route)
                    assigned = True
                    break
        
        if not assigned:
            # Add to the route with the most remaining capacity
            best_route = None
            max_rem = -1
            for route in current_routes:
                rem = vehicles[vehicles['vehicle_id'] == route['vehicle_id']]['capacity'].values[0] - route['current_load']
                if rem > max_rem:
                    max_rem = rem
                    best_route = route
            if best_route:
                insert_route(best_route, cid, len(best_route['sequence']))
            else:
                # Add to the route with the least load
                min_load = float('inf')
                min_route = None
                for route in current_routes:
                    if route['current_load'] < min_load:
                        min_load = route['current_load']
                        min_route = route
                if min_route:
                    insert_route(min_route, cid, len(min_route['sequence']))
    
    # Check if all customers are assigned
    all_assigned = all(cid in [r['sequence'][i] for r in current_routes for i in range(len(r['sequence']))] for cid in customer_ids)
    
    # If not all assigned, we have a problem.
    # Let's try to force assign remaining.
    unassigned = [cid for cid in customer_ids if cid not in [r['sequence'][i] for r in current_routes for i in range(len(r['sequence']))]]
    for cid in unassigned:
        # Find a route with capacity
        for route in current_routes:
            if route['current_load'] + customer_info[cid]['demand'] <= vehicles[vehicles['vehicle_id'] == route['vehicle_id']]['capacity'].values[0]:
                insert_route(route, cid, len(route['sequence']))
                break
        else:
            # Create new route
            for vid in vehicle_list:
                if vehicles[vehicles['vehicle_id'] == vid]['capacity'].values[0] >= customer_info[cid]['demand']:
                    new_route = {
                        'vehicle_id': vid,
                        'sequence': ['DEPOT', cid],
                        'current_time': 0,
                        'current_load': customer_info[cid]['demand'],
                        'total_time': 0,
                        'total_dist': 0
                    }
                    current_routes.append(new_route)
                    break
    
    # Build output
    routes_output = []
    total_cost = 0
    total_distance = 0
    uncovered = []
    
    for route in current_routes:
        # Add DEPOT at the end
        route['sequence'].append('DEPOT')
        # Calculate final time and dist
        final_time, final_dist = calculate_route_metrics(route)
        
        # Check constraints
        time_violation = 0
        capacity
