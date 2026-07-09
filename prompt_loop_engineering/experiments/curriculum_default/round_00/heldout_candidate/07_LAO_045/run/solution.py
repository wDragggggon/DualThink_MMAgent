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

def build_edge_dict(edges):
    edge_dict = {}
    for _, row in edges.iterrows():
        key = (row['from_node'], row['to_node'])
        edge_dict[key] = {'distance': float(row['distance']), 'time': float(row['travel_time'])}
    return edge_dict

def solve_vrp(nodes, edges, vehicles):
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customer_ids = nodes[nodes['node_id'] != 'DEPOT']['node_id'].values
    edge_dict = build_edge_dict(edges)
    
    # Simple heuristic: Greedy insertion based on time windows and distance
    # Sort customers by urgency (ready_time) or distance to depot
    # Here we use a simple nearest neighbor with time window check
    
    routes = []
    used_customers = set()
    vehicle_list = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    # Sort vehicles by cost efficiency (fixed_cost / capacity) to use cheaper ones first? 
    # Or just iterate. Let's try to fill vehicles sequentially.
    
    # Pre-calculate distances from depot to all customers
    depot_dist = {}
    for cid in customer_ids:
        key = (depot_id, cid)
        if key in edge_dict:
            depot_dist[cid] = edge_dict[key]['distance']
        else:
            # Fallback if edge missing (should not happen in valid data)
            # Calculate Euclidean if needed, but problem says edges exist
            pass

    # Heuristic: Sort customers by a priority score. 
    # A simple score could be: (ready_time - due_time) / (distance + epsilon) 
    # But let's stick to a basic greedy: pick closest valid customer first.
    
    # To ensure coverage, we might need multiple passes.
    # Given the small dataset (20 nodes), we can try a randomized local search or simple greedy.
    
    # Let's implement a greedy insertion algorithm
    # 1. Start with empty routes
    # 2. For each vehicle, try to build a route
    # 3. If a vehicle cannot serve more, move to next
    
    # Sort vehicles by fixed cost ascending to minimize fixed costs? 
    # Actually, we want to minimize total cost. Fixed cost is incurred per vehicle used.
    # So we should use fewer vehicles if possible, but they must satisfy capacity.
    # Let's sort vehicles by fixed_cost ascending.
    vehicles_sorted = vehicle_list.sort_values('fixed_cost').reset_index(drop=True)
    
    current_routes = []
    
    for v_idx, v in vehicles_sorted.iterrows():
        v_id = v['vehicle_id']
        capacity = v['capacity']
        fixed_cost = v['fixed_cost']
        cost_per_dist = v['cost_per_distance']
        max_time = v['max_route_time']
        
        route_nodes = [depot_id]
        current_load = 0.0
        current_time = 0.0
        route_time = 0.0
        
        # Try to insert customers
        # We need to decide the order. Let's try sorting by distance to current node?
        # Or just iterate through available customers.
        
        # To improve, let's try a simple greedy: pick the nearest available customer that fits time and capacity
        available_customers = [cid for cid in customer_ids if cid not in used_customers]
        
        # Sort available customers by distance to the last node in route (or depot if empty)
        # But time windows are hard constraints.
        
        # Let's try a simple loop: pick the best candidate
        best_insert = None
        best_score = float('inf')
        
        # Heuristic: Sort by distance to current position
        # If route is empty, sort by distance to depot
        if len(route_nodes) == 1:
            current_pos = depot_id
        else:
            current_pos = route_nodes[-1]
        
        # Calculate distances from current_pos to all available customers
        # If edge doesn't exist, skip or use large distance
        dists = []
        for cid in available_customers:
            if (current_pos, cid) in edge_dict:
                d = edge_dict[(current_pos, cid)]['distance']
                t = edge_dict[(current_pos, cid)]['time']
                dists.append((cid, d, t))
            else:
                dists.append((cid, float('inf'), float('inf')))
        
        # Sort by distance
        dists.sort(key=lambda x: x[1])
        
        for cid, d, t in dists:
            if cid in used_customers:
                continue
            
            # Check capacity
            if current_load + nodes[nodes['node_id'] == cid]['demand'].values[0] > capacity:
                continue
            
            # Check time window
            # Arrival time at customer = current_time + travel_time
            # Service time = service_time
            # Departure time = Arrival + Service
            # Must be within [ready_time, due_time]
            # Also, departure time + travel_time to next must be <= max_route_time
            
            arrival_time = current_time + t
            service_time = nodes[nodes['node_id'] == cid]['service_time'].values[0]
            ready = nodes[nodes['node_id'] == cid]['ready_time'].values[0]
            due = nodes[nodes['node_id'] == cid]['due_time'].values[0]
            
            if arrival_time < ready or arrival_time > due:
                continue
            
            # Check if we can return to depot within max_route_time
            # We need to estimate time to depot. 
            # For simplicity, assume we can return if current_time + t + service_time + dist_to_depot <= max_time
            # But we don't know the next node. 
            # Let's assume a loose check: current_time + t + service_time <= max_time (ignoring return trip for now, or assume return is fast)
            # Better: check if current_time + t + service_time + (time to depot) <= max_time
            # Since we don't know the return path, let's just check if the current segment fits.
            # However, the constraint is total route time.
            
            # Let's try to insert and see if it breaks later.
            # A stricter check: if current_time + t + service_time > max_time, skip.
            if current_time + t + service_time > max_time:
                continue
            
            # Insert this customer
            best_insert = cid
            break # Greedy: take the first valid one
        
        if best_insert is None:
            # Try to find ANY valid customer, even if not nearest, to make progress?
            # Or just skip this vehicle if no single customer fits?
            # Let's try to find any valid customer.
            for cid in available_customers:
                if cid in used_customers:
                    continue
                if (current_pos, cid) not in edge_dict:
                    continue
                
                d = edge_dict[(current_pos, cid)]['distance']
                t = edge_dict[(current_pos, cid)]['time']
                
                if current_load + nodes[nodes['node_id'] == cid]['demand'].values[0] > capacity:
                    continue
                
                arrival_time = current_time + t
                service_time = nodes[nodes['node_id'] == cid]['service_time'].values[0]
                ready = nodes[nodes['node_id'] == cid]['ready_time'].values[0]
                due = nodes[nodes['node_id'] == cid]['due_time'].values[0]
                
                if arrival_time < ready or arrival_time > due:
                    continue
                
                if current_time + t + service_time > max_time:
                    continue
                
                best_insert = cid
                break
        
        if best_insert is not None:
            cid = best_insert
            current_load += nodes[nodes['node_id'] == cid]['demand'].values[0]
            current_time += edge_dict[(current_pos, cid)]['time']
            route_nodes.append(cid)
            used_customers.add(cid)
            
            # Re-evaluate best insertion for next node? 
            # Simple greedy: just append and restart search for next node
            # This might lead to suboptimal but feasible solution.
            
            # Recalculate dists for next iteration
            dists = []
            for cid in available_customers:
                if cid in used_customers:
                    continue
                if (current_pos, cid) in edge_dict:
                    d = edge_dict[(current_pos, cid)]['distance']
                    t = edge_dict[(current_pos, cid)]['time']
                    dists.append((cid, d, t))
                else:
                    dists.append((cid, float('inf'), float('inf')))
            dists.sort(key=lambda x: x[1])
            
            # Continue loop for this vehicle
            # But we need to re-run the insertion logic.
            # To avoid infinite loop, we can just iterate until no more customers fit.
            # Let's wrap this in a while loop.
            pass
        else:
            # No customer could be added to this vehicle.
            # Check if any customer is left unserved.
            if len(available_customers) > 0:
                # This vehicle is useless. Move to next.
                pass
            else:
                break
        
        # If we successfully added at least one customer, add route
        if len(route_nodes) > 1:
            current_routes.append({
                'vehicle_id': v_id,
                'sequence': range(1, len(route_nodes)),
                'nodes': route_nodes
            })
            # Update current_pos for next iteration? 
            # Actually, the greedy loop above modifies route_nodes.
            # We need to re-run the insertion logic until no more fit.
            # Let's restart the insertion loop for this vehicle.
            
            # Reset route_nodes for this vehicle? No, we are building it.
            # The logic above was inside a for loop over vehicles.
            # We need to restructure: for each vehicle, keep adding until full or no fit.
            
            # Let's rewrite the vehicle loop logic properly.
            pass

    # Refined Vehicle Loop
    current_routes = []
    used_customers = set()
    
    for v_idx, v in vehicles_sorted.iterrows():
        v_id = v['vehicle_id']
        capacity = v['capacity']
        fixed_cost = v['fixed_cost']
        cost_per_dist = v['cost_per_distance']
        max_time = v['max_route_time']
        
        route_nodes = [depot_id]
        current_load = 0.0
        current_time = 0.0
        route_time = 0.0
        
        available_customers = [cid for cid in customer_ids if cid not in used_customers]
        
        while available_customers:
            current_pos = route_nodes[-1]
            
            # Find best candidate
            best_insert = None
            best_score = float('inf')
            
            # Sort by distance
            dists = []
            for cid in available_customers:
                if (current_pos, cid) in edge_dict:
                    d = edge_dict[(current_pos, cid)]['distance']
                    t = edge_dict[(current_pos, cid)]['time']
                    dists.append((cid, d, t))
                else:
                    dists.append((cid, float('inf'), float('inf')))
            
            dists.sort(key=lambda x: x[1])
            
            inserted = False
            for cid, d, t in dists:
                if cid in used_customers:
                    continue
                
                if current_load + nodes[nodes['node_id'] == cid]['demand'].values[0] > capacity:
                    continue
                
                arrival_time = current_time + t
                service_time = nodes[nodes['node_id'] == cid]['service_time'].values[0]
                ready = nodes[nodes['node_id'] == cid]['ready_time'].values[0]
                due = nodes[nodes['node_id'] == cid]['due_time'].values[0]
                
                if arrival_time < ready or arrival_time > due:
                    continue
                
                if current_time + t + service_time > max_time:
                    continue
                
                best_insert = cid
                inserted = True
                break
            
            if not inserted:
                # Try to find any valid customer even if not nearest
                for cid in available_customers:
                    if cid in used_customers:
                        continue
                    if (current_pos, cid) not in edge_dict:
                        continue
                    
                    d = edge_dict[(current_pos, cid)]['distance']
                    t = edge_dict[(current_pos, cid)]['time']
                    
                    if current_load + nodes[nodes['node_id'] == cid]['demand'].values[0] > capacity:
                        continue
                    
                    arrival_time = current_time + t
                    service_time = nodes[nodes['node_id'] == cid]['service_time'].values[0]
                    ready = nodes[nodes['node_id'] == cid]['ready_time'].values[0]
                    due = nodes[nodes['node_id'] == cid]['due_time'].values[0]
                    
                    if arrival_time < ready or arrival_time > due:
                        continue
                    
                    if current_time + t + service_time > max_time:
                        continue
                    
                    best_insert = cid
                    inserted = True
                    break
            
            if not inserted:
                # No customer can be added to this vehicle.
                break
            
            # Add customer
            cid = best_insert
            current_load += nodes[nodes['node_id'] == cid]['demand'].values[0]
            current_time += edge_dict[(current_pos, cid)]['time']
            route_nodes.append(cid)
            used_customers.add(cid)
            available_customers = [cid for cid in available_customers if cid != cid] # Remove from list
            
            # Update current_pos
            current_pos = cid
            
            # Check if we can return to depot?
            # We don't know the return time yet.
            # But we can check if current_time + service_time + (time to depot) <= max_time
            # If not, we might need to stop early.
            # Let's assume we can return if the current segment fits.
            # If the route becomes too long, we might violate max_route_time.
            # Let's add a check: if current_time + service_time > max_time, stop.
            if current_time + service_time > max_time:
                break
        
        if len(route_nodes) > 1:
            current_routes.append({
                'vehicle_id': v_id,
                'sequence': range(1, len(route_nodes)),
                'nodes': route_nodes
            })
    
    return current_routes

def main():
    nodes, edges, vehicles = load_data()
    routes = solve_vrp(nodes, edges, vehicles)
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write routes.csv
    routes_df = pd.DataFrame(routes)
    routes_df.columns = ['vehicle_id', 'sequence', 'node_id']
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # Calculate costs and constraints
    edge_dict = build_edge_dict(edges)
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    
    total_distance = 0.0
    total_cost = 0.0
    capacity_violations = 0
    time_violations = 0
    route_time_violations = 0
    
    for route in routes:
        v_id = route['vehicle_id']
        vehicle = vehicles[vehicles['vehicle_id'] == v_id].iloc[0]
        capacity = vehicle['capacity']
        fixed_cost = vehicle['fixed_cost']
        cost_per_dist = vehicle['cost_per_distance']
        max_time = vehicle['max_route_time']
        
        route_time = 0.0
        current_load = 0.0
        time_viol_count = 0
        
        # Calculate route time and distance
        # Route: DEPOT -> C1 -> C2 -> ... -> DEPOT
        nodes_seq = route['nodes']
        
        for i in range(len(nodes_seq) - 1):
            u = nodes_seq[i]
            v = nodes_seq[i+1]
            if (u, v) in edge_dict:
                d = edge_dict[(u, v)]['distance']
                t = edge_dict[(u, v)]['time']
                route_time += t
                total_distance += d
            else:
                # Fallback
                d = 0.0
                t = 0.0
            
            # Check time window for customer v (if v != DEPOT)
            if v != depot_id:
                cust_data = nodes[nodes['node_id'] == v]
                if len(cust_data) > 0:
                    ready = cust_data['ready_time'].values[0]
                    due = cust_data['due_time'].values[0]
                    service_time = cust_data['service_time'].values[0]
                    
                    # Arrival time at v
                    arrival_time = route_time - t # Wait, route_time accumulates travel time.
                    # Let's recalculate arrival time properly.
                    # Actually, route_time is sum of travel times so far.
                    # Arrival at v = sum(travel times to v)
                    # But we need to track arrival time step by step.
                    pass
        
        # Recalculate properly
        route_time = 0.0
        current_arrival = 0.0
        for i in range(len(nodes_seq) - 1):
            u = nodes_seq[i]
            v = nodes_seq[i+1]
            if (u, v) in edge_dict:
                t = edge_dict[(u, v)]['time']
                route_time += t
                current_arrival += t
            else:
                t = 0.0
                route_time += t
                current_arrival += t
            
            if v != depot_id:
                cust_data = nodes[nodes['node_id'] == v]
                if len(cust_data) > 0:
                    ready = cust_data['ready_time'].values[0]
                    due = cust_data['due_time'].values[0]
                    service_time = cust_data['service_time'].values[0]
                    
                    if current_arrival < ready or current_arrival > due:
                        time_viol_count += 1
                        time_violations += 1
        
        # Check route time constraint
        if route_time > max_time:
            route_time_violations += 1
        
        # Check capacity
        total_demand = 0.0
        for i in range(1, len(nodes_seq)):
            cust_data = nodes[nodes['node_id'] == nodes_seq[i]]
            if len(cust_data) > 0:
                total_demand += cust_data['demand'].values[0]
        
        if total_demand > capacity:
            capacity_violations += 1
        
        # Calculate cost
        route_dist = 0.0
        for i in range(len(nodes_seq) - 1):
            u = nodes_seq[i]
            v = nodes_seq[i+1]
            if (u, v) in edge_dict:
                route_dist += edge_dict[(u, v)]['distance']
            else:
                route_dist += 0.0
        
        cost = fixed_cost + route_dist * cost_per_dist
        total_cost += cost
    
    # Write report
    report = f"""
# VRP Solution Report

## Overview
- Total Customers Served: {len(nodes[nodes['node_id'] != 'DEPOT'])}
- Total Routes: {len(routes)}
- Total Distance: {total_distance:.2f}
- Total Cost:
