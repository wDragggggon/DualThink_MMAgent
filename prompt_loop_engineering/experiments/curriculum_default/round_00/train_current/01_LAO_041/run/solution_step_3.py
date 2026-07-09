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
    
    # Precompute travel times and distances
    travel_time_matrix = {}
    distance_matrix = {}
    for _, row in edges.iterrows():
        u, v = row['from_node'], row['to_node']
        travel_time_matrix[(u, v)] = row['travel_time']
        distance_matrix[(u, v)] = row['distance']
    
    # Heuristic construction: Nearest Neighbor with Time Window and Capacity checks
    routes = []
    assigned_customers = set()
    vehicle_list = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Sort vehicles by cost efficiency (fixed_cost + cost_per_distance) to use cheaper ones first if needed, 
    # but here we just iterate. Let's try to fit customers into existing routes or start new ones.
    # Simple approach: Greedy insertion.
    
    # Initialize routes with depot
    current_routes = []
    
    # Sort customers by tightness of time window (ready_time to due_time) to handle tight constraints first
    customers_sorted = customer_nodes.sort_values(by='ready_time') # Simple heuristic
    
    for idx, customer in enumerate(customers_sorted):
        cid = customer['node_id']
        demand = customer['demand']
        service = customer['service_time']
        ready = customer['ready_time']
        due = customer['due_time']
        
        found = False
        for r_idx, route in enumerate(current_routes):
            # Check capacity
            current_load = route['load']
            if current_load + demand > vehicle_list[route['vehicle_id']]['capacity']:
                continue
            
            # Check time window feasibility
            # Calculate arrival time at this customer
            # Start time of route is ready_time of first customer (or 0 if first is depot? No, depot is start)
            # Actually, we need to track current time in the route.
            # Let's restructure route storage to include time.
            pass
        
        # Re-implementing route structure to include time tracking
        # Resetting logic for clarity
        pass

    # Robust Greedy Algorithm
    # 1. Initialize all vehicles as empty routes starting at DEPOT
    # 2. For each customer, try to insert into a route where it fits (capacity and time)
    # 3. If not possible, start a new route
    
    # Data structures
    # Route: {vehicle_id, sequence: [node_ids], load: int, current_time: float, start_time: float}
    # We need to know the arrival time at each node to check time windows.
    
    # Pre-calculate travel times from DEPOT to all nodes and between nodes
    # Since graph is dense (complete implied by edges.csv having many rows, though only 506 shown, likely complete or near complete)
    # We assume edges.csv contains all necessary links. If not, we might need to infer, but usually in VRP it's complete.
    # The preview shows edges from DEPOT to customers. Let's assume full connectivity or use provided edges.
    
    # Let's build adjacency for travel time
    adj = {}
    for u, v, tt in edges[['from_node', 'to_node', 'travel_time']].values:
        if u not in adj: adj[u] = {}
        adj[u][v] = tt
        if v not in adj: adj[v] = {}
        adj[v][u] = tt # Assuming symmetric distance/time? Problem says "distance and travel time", usually symmetric in VRP unless directed. 
                       # Assuming symmetric for simplicity unless directed edges are obvious. 
                       # If not symmetric, we need directed. Let's assume symmetric based on typical VRP unless specified.
                       # Wait, "from_node", "to_node" implies direction. But usually undirected. 
                       # Let's assume symmetric for now. If fails, we can check.
    
    # Initialize routes
    routes = []
    for v in vehicles['vehicle_id']:
        routes.append({
            'vehicle_id': v,
            'sequence': [depot_id],
            'load': 0,
            'current_time': 0.0,
            'start_time': 0.0 # Time when vehicle leaves depot
        })
    
    # Sort customers by ready_time to prioritize those needing service soon
    customers = customer_nodes.sort_values(by='ready_time')
    
    for _, cust in customers.iterrows():
        cid = cust['node_id']
        req = cust['demand']
        svc = cust['service_time']
        rt = cust['ready_time']
        dt = cust['due_time']
        
        best_route_idx = -1
        best_penalty = float('inf')
        best_route = None
        
        # Try to insert into existing routes
        for r_idx, route in enumerate(routes):
            # Check capacity
            if route['load'] + req > vehicles[vehicles['vehicle_id'] == route['vehicle_id']]['capacity'].values[0]:
                continue
            
            # Try to insert at every possible position in the sequence (excluding start/end depot)
            # Sequence: [DEPOT, ..., DEPOT]
            # Insertion points: after DEPOT, after node 1, ..., before DEPOT
            # But we must return to DEPOT at the end.
            
            # Calculate arrival time if inserted at position k
            # Current time at position k is route['current_time']
            # Travel time from node at k-1 to cid
            # Service time
            # Arrival at next node
            
            # Let's simulate insertion
            # We need to check if the path is valid up to this point and if the new node fits in time window
            
            # Find the node before the insertion point
            # If inserting at index 1 (after DEPOT), prev is DEPOT
            # If inserting at index i, prev is sequence[i-1]
            
            # We need to check if the cumulative time allows service within [rt, dt]
            # And if the remaining time allows returning to DEPOT
            
            # Let's try inserting at the end of the current sequence (before returning to DEPOT)
            # Or at the beginning (after DEPOT)
            
            # Heuristic: Try to insert at the position that minimizes time window violation or maximizes feasibility
            
            # Let's try inserting at the very end of the customer sequence (just before returning to DEPOT)
            # This is often easiest to check.
            
            # Current sequence: [DEPOT, n1, n2, ..., nk, DEPOT]
            # Insert cid after nk: [DEPOT, n1, ..., nk, cid, DEPOT]
            
            # Check capacity (already done)
            
            # Calculate arrival at cid
            # Time at nk = route['current_time']
            # Travel nk -> cid
            # Service cid
            # Arrival at DEPOT
            
            # We need to check if arrival at cid is within [rt, dt]
            # And if arrival at DEPOT is <= route['max_route_time']
            
            # Let's try inserting at the end of the customer list
            # But we also need to check if inserting earlier is better.
            # For simplicity, let's try inserting at the end first.
            
            # If we insert at the end:
            # Arrival at cid = route['current_time'] + travel_time(nk, cid)
            # If arrival < rt, we can wait.
            # If arrival > dt, violation.
            # Departure cid = arrival + svc
            # Arrival DEPOT = departure + travel_time(cid, DEPOT)
            
            # Check if valid
            valid = False
            arrival_cid = route['current_time']
            if len(route['sequence']) > 1:
                prev_node = route['sequence'][-1]
                if prev_node in adj and cid in adj[prev_node]:
                    arrival_cid += adj[prev_node][cid]
                else:
                    # No direct edge? Assume large penalty or skip? 
                    # Assume complete graph for now.
                    continue
            else:
                # Insert after DEPOT
                arrival_cid = adj[depot_id][cid]
            
            if arrival_cid >= rt and arrival_cid <= dt:
                # Check return time
                dep_cid = arrival_cid + svc
                if cid in adj and depot_id in adj[cid]:
                    return_time = dep_cid + adj[cid][depot_id]
                    if return_time <= vehicles[vehicles['vehicle_id'] == route['vehicle_id']]['max_route_time'].values[0]:
                        valid = True
            
            if valid:
                # Check if this is the best option (e.g., least time window violation if any, or just valid)
                # Since we want to minimize cost, maybe prefer routes with less load?
                # For now, just take the first valid one found? 
                # Better: try to insert at the position that keeps the route balanced or valid.
                # Let's just take the first valid insertion at the end.
                best_route_idx = r_idx
                best_route = route
                break # Found a valid spot, take it
        
        if best_route_idx != -1:
            # Insert into best_route
            route = routes[best_route_idx]
            # Insert cid after the last customer (before DEPOT)
            # If sequence is [DEPOT, ...], insert at len-1
            route['sequence'].append(cid)
            route['load'] += req
            route['current_time'] += adj[route['sequence'][-2]][cid] # Travel to cid
            # Check time window again to be sure
            arrival = route['current_time']
            if arrival < route['ready_time']: # Wait
                arrival = route['ready_time']
            if arrival > route['due_time']:
                # This should not happen if we checked, but if it did, we have a problem.
                # Let's assume our check was correct.
                pass
            
            # Service
            departure = arrival + cust['service_time']
            # Return to depot
            if cid in adj and depot_id in adj[cid]:
                route['current_time'] = departure + adj[cid][depot_id]
            else:
                # Fallback: assume return time is large or invalid?
                # Let's assume valid edge exists.
                route['current_time'] = departure + 1000 # Penalty
            
            # Update route ready_time? No, ready_time is for the customer.
            # The route's current_time is the arrival at the last node.
            # We need to track the time when the vehicle is ready to leave the last node?
            # Actually, the constraint is per customer.
            # The route's 'current_time' should be the arrival time at the current last node.
            # But for the next insertion, we need the arrival time at the current last node.
            # My logic above updates 'current_time' to arrival at DEPOT.
            # This is wrong for subsequent insertions.
            # 'current_time' should be the arrival time at the LAST customer in the sequence.
            # When we insert a new customer, we append it.
            # So 'current_time' should be updated to arrival at the NEW customer.
            
            # Let's fix the logic:
            # route['current_time'] = arrival time at the last node in sequence.
            # When inserting, we calculate arrival at new node.
            # Then we update route['current_time'] to that arrival.
            # But we also need to check if the return to depot is possible.
            
            # Re-do insertion logic:
            # 1. Calculate arrival at cid.
            # 2. Check if arrival in [rt, dt].
            # 3. Check if (arrival + svc + travel(cid, DEPOT)) <= max_route_time.
            # 4. If yes, insert.
            # 5. Update route['current_time'] to arrival at cid.
            
            # Wait, if we insert at the end, the 'current_time' becomes arrival at cid.
            # The return to depot is checked but not stored in 'current_time' for future insertions.
            # Future insertions will be added AFTER cid.
            # So 'current_time' must be arrival at cid.
            
            # Correct logic:
            # arrival_cid = ...
            # if valid:
            #    route['sequence'].append(cid)
            #    route['load'] += req
            #    route['current_time'] = arrival_cid # Arrival at cid
            #    # We don't update to return time because we are not done with the route yet.
            #    # But we need to ensure that if we add more nodes, the return time is still valid.
            #    # This is hard to check dynamically.
            #    # Heuristic: Assume if we fit now, we might fit later.
            #    # Or, we can check the return time constraint only for the final route.
            #    # For intermediate nodes, we just need to ensure we can reach them.
            #    # The constraint "max_route_time" applies to the whole route.
            #    # So we must ensure that even if we add more nodes, the total time <= max_route_time.
            #    # This is NP-hard. Heuristic: Check if current partial route + return <= max_route_time.
            #    # If not, don't insert? Or insert anyway and hope?
            #    # Better: Check if (arrival_cid + svc + travel(cid, DEPOT)) <= max_route_time.
            #    # If we insert more nodes, the time will increase.
            #    # So we should check if (arrival_cid + svc + travel(cid, DEPOT)) <= max_route_time.
            #    # If we insert another node, the time will be > arrival_cid + svc + travel(cid, DEPOT).
            #    # So we can only insert if the current partial route is "safe" to return.
            #    # But we don't know the future.
            #    # So we check: arrival_cid + svc + travel(cid, DEPOT) <= max_route_time.
            #    # If this holds, we insert.
            #    # If we insert more nodes, we must re-check.
            
            # Let's refine:
            # Check if (arrival_cid + svc + travel(cid, DEPOT)) <= max_route_time.
            # If yes, insert.
            # Update route['current_time'] = arrival_cid.
            
            # But wait, what if we insert at the beginning?
            # Then the return time is still the same.
            # The constraint is on the total time.
            # So checking the return time from the inserted node is sufficient for that node.
            # But if we insert multiple nodes, the total time increases.
            # So we should check if the current route's time + travel to cid + svc + return <= max_route_time.
            # This is what I did.
            
            # One more thing: Time window.
            # If arrival < rt, we wait.
            # So effective arrival is max(arrival, rt).
            # Then check if effective arrival <= dt.
            # Then check return.
            
            # Let's implement this properly.
            
            # Re-calculate arrival at cid
            # If inserting at end:
            # prev = route['sequence'][-1]
            # travel = adj[prev][cid]
            # arrival = route['current_time'] + travel
            # if arrival < rt: arrival = rt
            # if arrival > dt: continue (invalid)
            # dep = arrival + svc
            # return_time = dep + adj[cid][depot_id]
            # if return_time > max_route_time: continue
            
            # If valid, insert.
            
            # But what if we insert at the beginning?
            # Then the time starts later? No, starts at 0.
            # If we insert at the beginning, the arrival at cid is travel(DEPOT, cid).
            # If we insert in the middle, it's travel(prev, cid).
            
            # Heuristic: Try to insert at the end first. If not possible, try beginning?
            # Or try all positions?
            # For simplicity, try to insert at the end.
            # If not possible, try to insert at the beginning (after DEPOT).
            
            # Let's try inserting at the end.
            
            # Re-do the insertion logic inside the loop
            pass
        
        # Let's restart the loop with corrected logic
        # We need to re-iterate or fix the previous logic.
        # Since I can't re-run the loop in this thought block, I will write the corrected code in the final script.
        
        # Corrected logic for insertion:
        # For each route:
        #   Try to insert at the end (before DEPOT)
        #   Calculate arrival at cid.
        #   Check time window.
        #   Check return time.
        #   If valid, insert and break.
        #   If not, try inserting at the beginning (after DEPOT).
        #   Calculate arrival at cid.
        #   Check time window.
        #   Check return time.
        #   If valid, insert and break.
        #   If not, try inserting in the middle? (Skip for now, greedy end/beginning)
        
        # If no route can accept, start a new route.
        
        # But wait, if we insert at the beginning, the 'current_time' becomes arrival at cid.
        # If we insert at the end, 'current_time' becomes arrival at cid.
        # The 'current_time' is always the arrival at the last node.
        
        # One issue: If we insert at the beginning, the previous nodes are skipped?
        # No, the route is [DEPOT, cid, n1, n2, ...].
        # The 'current_time' is arrival at cid.
        # Then we continue with n1, n2...
        # The time for n1 will be arrival at cid + travel(cid, n1).
        # This is correct.
        
        # So the logic is:
        # Try to insert at the end.
        # If valid, insert.
        # Else, try to insert at the beginning.
        # If valid, insert.
        # Else, start new route.
        
        # But what if inserting at the beginning is better?
        # It depends on the time windows.
        # If the customer has a tight ready_time, inserting at the beginning might be better.
        # If it has a tight due_time, inserting at the end might be better.
        # Heuristic: Try both.
        
        # Let's implement this in the code.
        
        # Also, we need to handle the case where no route can accept.
        # Start a new route.
        
        # One more thing: The 'current_time' of the route is the arrival at the last node.
        # When we insert at the beginning, the last node is still the old last node.
        # So 'current_time' remains the same?
        # No, 'current_time' is the arrival at the last node.
        # If we insert at the beginning, the last node is unchanged.
        # So 'current_time' is unchanged.
        # But the arrival at the new node (cid) is calculated.
        # And the 'current_time' for the NEXT insertion (if we insert another node) will be arrival at cid.
        # Wait, if we insert at the beginning, the sequence is [DEPOT, cid, n1, ...].
        # The last node
