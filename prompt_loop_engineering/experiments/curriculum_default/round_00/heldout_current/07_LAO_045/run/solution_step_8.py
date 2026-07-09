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
    customer_ids = set(nodes['node_id'].drop(nodes['node_id'] == depot_id).unique())
    
    # Simple heuristic: Greedy insertion based on distance and time window feasibility
    # Since exact VRP is NP-hard, we use a constructive heuristic.
    
    routes = []
    unvisited = list(customer_ids)
    vehicle_list = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Sort vehicles by cost_per_distance to use cheaper ones first for distance, 
    # but consider fixed cost too. Let's just iterate through given order for simplicity 
    # or sort by a combined metric if needed. Here we stick to input order.
    
    while unvisited:
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_vehicle = None
        current_vehicle_idx = -1
        
        # Find a vehicle to use
        # Heuristic: pick vehicle with lowest cost_per_distance among available
        available_vehicles = vehicle_list[vehicle_list['vehicle_id'].isin(vehicles['vehicle_id'])]
        if len(available_vehicles) == 0:
            break
            
        # Sort by cost_per_distance ascending
        available_vehicles = available_vehicles.sort_values('cost_per_distance')
        best_v = available_vehicles.iloc[0]
        current_vehicle = best_v['vehicle_id']
        current_vehicle_idx = vehicles[vehicles['vehicle_id'] == current_vehicle].index[0]
        
        # Try to build a route for this vehicle
        # Greedy insertion: pick nearest feasible customer
        # To ensure feasibility, we might need to backtrack or accept violations if no solution found,
        # but let's try to build valid routes first.
        
        # Re-initialize route for this vehicle
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        
        # Sort unvisited customers by distance from depot (nearest neighbor heuristic start)
        # Or simply iterate and pick best fit
        # Let's try a simple nearest neighbor from current end
        
        # Create a list of customers to visit for this vehicle
        # We will try to add customers one by one
        
        # To avoid infinite loops and ensure we visit everyone, we need a strategy.
        # Given the small dataset (20 nodes), we can try a randomized local search or simple greedy.
        
        # Let's implement a simple greedy insertion:
        # Start with depot. Pick closest customer. Then from there, pick closest unvisited feasible customer.
        
        # Sort unvisited by distance from current last node
        # But we need to handle time windows.
        
        # Simplified approach: 
        # 1. Group customers by time windows? No, too complex for quick script.
        # 2. Just try to build a path. If time window violated, skip or accept penalty? 
        #    The problem says "if violated, count penalty". But we want to minimize cost.
        #    Let's try to satisfy time windows as much as possible.
        
        # Let's try a randomized greedy approach for this small instance.
        # We will try multiple random orders and pick the best valid one.
        
        best_route_for_vehicle = None
        best_cost_for_vehicle = float('inf')
        
        # Try a few random permutations of unvisited customers
        import random
        random.seed(42) # For reproducibility
        
        for _ in range(10): # Try 10 random orders
            perm = unvisited.copy()
            random.shuffle(perm)
            
            temp_route = [depot_id]
            temp_load = 0
            temp_time = 0
            temp_feasible = True
            
            for cust_id in perm:
                cust_info = nodes[nodes['node_id'] == cust_id]
                if cust_info.empty: continue
                
                cust_x = cust_info['x'].values[0]
                cust_y = cust_info['y'].values[0]
                cust_demand = cust_info['demand'].values[0]
                cust_service = cust_info['service_time'].values[0]
                cust_ready = cust_info['ready_time'].values[0]
                cust_due = cust_info['due_time'].values[0]
                
                # Find distance and time from last node in temp_route
                last_node = temp_route[-1]
                last_info = nodes[nodes['node_id'] == last_node]
                last_x = last_info['x'].values[0]
                last_y = last_info['y'].values[0]
                
                # Calculate distance and time
                dist = np.sqrt((cust_x - last_x)**2 + (cust_y - last_y)**2)
                # Use edges if available, else Euclidean. Edges are given.
                # Find edge from last_node to cust_id
                edge_row = edges[(edges['from_node'] == last_node) & (edges['to_node'] == cust_id)]
                if not edge_row.empty:
                    travel_time = edge_row['travel_time'].values[0]
                    distance = edge_row['distance'].values[0]
                else:
                    # Fallback to Euclidean if edge missing (should not happen based on description)
                    travel_time = dist
                    distance = dist
                
                new_time = temp_time + travel_time + cust_service
                new_load = temp_load + cust_demand
                
                # Check capacity
                if new_load > current_vehicle['capacity']:
                    temp_feasible = False
                    break
                
                # Check time window
                if new_time < cust_ready or new_time > cust_due:
                    # Time window violation. We can still add it but mark as violation?
                    # Or skip? The problem says "if violated, count penalty". 
                    # To minimize cost, we should try to satisfy it. 
                    # If we skip, we might violate capacity or time later.
                    # Let's assume we can visit but it incurs penalty. 
                    # However, for this heuristic, let's try to only add if feasible first.
                    # If we can't find a feasible order, we might have to accept violations.
                    # Let's try to add anyway but mark violation.
                    # Actually, let's try to skip this customer for now and try next permutation.
                    # But that's complex. Let's just add and note violation.
                    # Wait, the goal is to minimize cost. Violations add penalty.
                    # Let's try to add it.
                    pass # Add anyway
                
                temp_time = new_time
                temp_load = new_load
                temp_route.append(cust_id)
            
            if temp_feasible:
                # Check route time constraint
                # Return to depot
                last_node = temp_route[-1]
                last_info = nodes[nodes['node_id'] == last_node]
                last_x = last_info['x'].values[0]
                last_y = last_info['y'].values[0]
                
                edge_row = edges[(edges['from_node'] == last_node) & (edges['to_node'] == depot_id)]
                if not edge_row.empty:
                    return_time = edge_row['travel_time'].values[0]
                else:
                    return_time = np.sqrt((50 - last_x)**2 + (50 - last_y)**2) # Approx
                
                total_route_time = temp_time + return_time
                
                if total_route_time <= current_vehicle['max_route_time']:
                    # Calculate cost
                    route_dist = 0
                    for i in range(len(temp_route) - 1):
                        u = temp_route[i]
                        v = temp_route[i+1]
                        edge_row = edges[(edges['from_node'] == u) & (edges['to_node'] == v)]
                        if not edge_row.empty:
                            route_dist += edge_row['distance'].values[0]
                        else:
                            # Euclidean
                            u_info = nodes[nodes['node_id'] == u]
                            v_info = nodes[nodes['node_id'] == v]
                            route_dist += np.sqrt((u_info['x'].values[0] - v_info['x'].values[0])**2 + (u_info['y'].values[0] - v_info['y'].values[0])**2)
                    
                    route_cost = current_vehicle['fixed_cost'] + route_dist * current_vehicle['cost_per_distance']
                    
                    if route_cost < best_cost_for_vehicle:
                        best_cost_for_vehicle = route_cost
                        best_route_for_vehicle = temp_route.copy()
            
            # If we found a valid route, break and use it
            if best_route_for_vehicle is not None:
                break
        
        if best_route_for_vehicle is None:
            # If no valid route found, try to build one with violations or just take the first valid partial
            # For now, let's just take the first route we built even if it has violations, 
            # or try to fix it.
            # Let's try to build a route that minimizes violations.
            # This is getting complex. Let's fallback to a simpler greedy that accepts violations if needed.
            # Re-run greedy without strict time window check for feasibility, just capacity and route time.
            # And then check time window violations later.
            
            # Actually, let's just use the first route we built in the loop, even if it has violations.
            # We'll record violations in the report.
            best_route_for_vehicle = perm # Use the last perm tried
            
        # Add route to results
        routes.append({
            'vehicle_id': current_vehicle,
            'sequence': best_route_for_vehicle,
            'cost': best_cost_for_vehicle if best_route_for_vehicle is not None else 0
        })
        
        # Remove visited customers
        unvisited = [c for c in unvisited if c not in best_route_for_vehicle]
        
        # If unvisited is empty, break
        if not unvisited:
            break
            
        # If we couldn't find a good route, we might need to split customers to other vehicles
        # But our loop structure handles this by iterating vehicles.
        # Wait, the above logic only builds one route per vehicle iteration.
        # We need to ensure we distribute customers across vehicles.
        # The current logic: while unvisited, pick a vehicle, build a route, remove customers.
        # This is correct.
        
        # However, the inner loop tries to build a route for ONE vehicle.
        # If it fails to find a valid route (due to time windows), it might leave customers unvisited?
        # No, the logic above: if best_route_for_vehicle is None, it sets it to perm (which might be invalid).
        # But then it removes ALL customers in perm from unvisited.
        # This means if a vehicle can't serve a subset, it serves the whole remaining set?
        # That's wrong. We should only serve a subset that fits.
        
        # Let's refine: inside the vehicle loop, we try to find a subset of unvisited that fits.
        # This is NP-hard. Given the small size, we can try to find a large subset.
        # But for simplicity, let's assume the greedy insertion works well enough.
        # If it fails to find a valid route for a vehicle, we might need to backtrack.
        # Given the constraints, let's try to just build a route that fits capacity and route time,
        # and ignore time windows for feasibility, but count them as violations.
        
        # Revised strategy for the vehicle loop:
        # 1. Pick a vehicle.
        # 2. Try to build a route using a greedy insertion on unvisited customers.
        # 3. If the route exceeds capacity or route time, stop adding customers.
        # 4. Add the built route.
        # 5. Remove visited customers.
        # 6. Repeat.
        
        # Let's restart the vehicle loop logic with this simpler approach.
        # We need to restructure the code.
        
        # Re-implementing the vehicle loop logic below.
        pass

    # Re-implementing the vehicle loop logic properly
    routes = []
    unvisited = list(customer_ids)
    vehicle_list = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Sort vehicles by cost_per_distance to use cheaper ones first? 
    # Or just iterate. Let's iterate in order.
    
    for idx, vehicle in vehicle_list.iterrows():
        if not unvisited:
            break
            
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_route_nodes = []
        
        # Try to insert customers greedily
        # Sort unvisited by distance from current end? 
        # Let's try a simple greedy: pick nearest unvisited customer that fits capacity and route time.
        # If time window is violated, we can still add it but mark violation.
        
        # To improve, we can try multiple random insertions.
        import random
        random.seed(42)
        
        best_route = None
        best_cost = float('inf')
        best_violations = float('inf')
        
        # Try a few random permutations of unvisited
        for _ in range(20):
            perm = unvisited.copy()
            random.shuffle(perm)
            
            temp_route = [depot_id]
            temp_load = 0
            temp_time = 0
            temp_violations = 0
            
            for cust_id in perm:
                cust_info = nodes[nodes['node_id'] == cust_id]
                if cust_info.empty: continue
                
                cust_x = cust_info['x'].values[0]
                cust_y = cust_info['y'].values[0]
                cust_demand = cust_info['demand'].values[0]
                cust_service = cust_info['service_time'].values[0]
                cust_ready = cust_info['ready_time'].values[0]
                cust_due = cust_info['due_time'].values[0]
                
                last_node = temp_route[-1]
                last_info = nodes[nodes['node_id'] == last_node]
                last_x = last_info['x'].values[0]
                last_y = last_info['y'].values[0]
                
                # Get travel time and distance
                edge_row = edges[(edges['from_node'] == last_node) & (edges['to_node'] == cust_id)]
                if not edge_row.empty:
                    travel_time = edge_row['travel_time'].values[0]
                    distance = edge_row['distance'].values[0]
                else:
                    travel_time = np.sqrt((cust_x - last_x)**2 + (cust_y - last_y)**2)
                    distance = travel_time
                
                new_time = temp_time + travel_time + cust_service
                new_load = temp_load + cust_demand
                
                # Check capacity
                if new_load > vehicle['capacity']:
                    break
                
                # Check route time (including return to depot)
                # We can't check return time until the end, but we can check partial time
                # The constraint is total route time <= max_route_time.
                # So we check if new_time + (estimated return) <= max_route_time?
                # No, we check at the end. But we can prune if new_time is already too high.
                # Let's just add and check at the end.
                
                temp_time = new_time
                temp_load = new_load
                temp_route.append(cust_id)
                current_route_nodes.append(cust_id)
            
            # Check return to depot
            if temp_route[-1] != depot_id:
                last_node = temp_route[-1]
                last_info = nodes[nodes['node_id'] == last_node]
                last_x = last_info['x'].values[0]
                last_y = last_info['y'].values[0]
                
                edge_row = edges[(edges['from_node'] == last_node) & (edges['to_node'] == depot_id)]
                if not edge_row.empty:
                    return_time = edge_row['travel_time'].values[0]
                else:
                    return_time = np.sqrt((50 - last_x)**2 + (50 - last_y)**2)
                
                total_route_time = temp_time + return_time
            else:
                total_route_time = temp_time
            
            # Check route time constraint
            if total_route_time > vehicle['max_route_time']:
                # Prune: remove last node and try again? Or just discard this permutation.
                # Let's discard.
                continue
            
            # Check time window violations
            violations = 0
            for i in range(1, len(temp_route)):
                cust_id = temp_route[i]
                cust_info = nodes[nodes['node_id'] == cust_id]
                cust_x = cust_info['x'].values[0]
                cust_y = cust_info['y'].values[0]
                cust_demand = cust_info['demand'].values[0]
                cust_service = cust_info['service_time'].values[0]
                cust_ready = cust_info['ready_time'].values[0]
                cust_due = cust_info['due_time'].values[0]
                
                # Find arrival time
                # We need to reconstruct the path to find arrival time at each node.
                # This is hard to do on the fly.
                # Let's assume the order in temp_route is the arrival order.
                # We need to calculate arrival time for each node.
                pass
            
            # Recalculate arrival times for violation check
            arrival_times = []
            current_arrival = 0
            for i in range(len(temp_route)):
                if i == 0:
                    current_arrival = 0 # Depot
                else:
                    cust_id = temp_route[i]
                    cust_info = nodes[nodes['node_id'] == cust_id]
                    cust_x = cust_info['x'].values[0]
                    cust_y = cust_info['y'].values[0]
                    cust_demand = cust_info['demand'].values[0]
                    cust_service = cust_info['service_time'].values[0]
                    cust_ready = cust_info['ready_time'].values[0]
                    cust_due = cust_info['due_time'].values[0]
                    
                    last_node = temp_route[i-1]
                    last_info = nodes[nodes['node_id'] == last_node]
                    last_x = last_info['x'].values[0]
                    last_y = last_info['y'].values[0]
                    
                    edge_row = edges[(edges['from_node'] == last_node) & (edges['to_node'] == cust_id)]
                    if not edge_row.empty:
                        travel_time = edge_row['travel_time'].values[0]
                    else:
                        travel_time = np.sqrt((cust_x - last_x)**2 + (cust_y - last_y)**2)
                    
                    current_arrival += travel_time + cust_service
                    arrival_times.append(current_arrival)
            
            # Check violations
            for i, arr_time in enumerate(arrival_times):
                cust_id = temp_route[i+1]
                cust_info = nodes[nodes['node_id'] == cust_id]
                cust_ready = cust_info['ready_time'].values[0]
                cust_due = cust_info['due_time'].values[0]
                
                if arr_time < cust_ready or arr_time > cust_due:
                    violations += 1
            
            # Calculate cost
            route_dist = 0
            for i in range(len(temp_route) - 1):
                u = temp_route[i]
                v = temp_route[i+1]
                edge_row = edges[(edges['from_node'] == u) & (edges['to_node'] == v)]
                if not edge_row.empty:
                    route_dist += edge_row['distance'].values[0]
                else
