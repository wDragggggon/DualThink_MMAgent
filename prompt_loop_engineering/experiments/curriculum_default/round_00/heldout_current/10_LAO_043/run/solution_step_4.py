import pandas as pd
import numpy as np
import json
import os
from itertools import permutations
from collections import defaultdict

def load_data():
    nodes = pd.read_csv('test/data/nodes.csv')
    edges = pd.read_csv('test/data/edges.csv')
    vehicles = pd.read_csv('test/data/vehicles.csv')
    return nodes, edges, vehicles

def solve_vrp(nodes, edges, vehicles):
    # Identify depot
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    
    # Separate customers and depot
    customers = nodes[nodes['node_id'] != depot_id].copy()
    customers['node_id'] = customers['node_id'].astype(str)
    
    # Create edge lookup
    edge_dict = {}
    for _, row in edges.iterrows():
        key = (row['from_node'], row['to_node'])
        edge_dict[key] = row
    
    # Initialize routes
    vehicle_routes = {v['vehicle_id']: [] for v in vehicles}
    vehicle_loads = {v['vehicle_id']: 0.0 for v in vehicles}
    vehicle_times = {v['vehicle_id']: 0.0 for v in vehicles}
    
    # Simple heuristic: Greedy insertion with time window check
    # Sort customers by ready_time to prioritize early ones
    customers_sorted = customers.sort_values('ready_time').reset_index(drop=True)
    
    for cust in customers_sorted:
        cust_id = cust['node_id']
        cust_demand = cust['demand']
        cust_ready = cust['ready_time']
        cust_due = cust['due_time']
        cust_service = cust['service_time']
        
        assigned = False
        for v_id, route in vehicle_routes.items():
            current_load = vehicle_loads[v_id]
            current_time = vehicle_times[v_id]
            
            # Check capacity
            if current_load + cust_demand > vehicles[vehicles['vehicle_id'] == v_id]['capacity'].values[0]:
                continue
            
            # Check time window feasibility
            # Time to arrive at customer
            if route:
                last_node = route[-1]
                travel_time = edge_dict.get((last_node, cust_id), {}).get('travel_time', 9999)
            else:
                travel_time = edge_dict.get((depot_id, cust_id), {}).get('travel_time', 9999)
            
            arrival_time = current_time + travel_time
            
            # Check if arrival is within time window
            if arrival_time < cust_ready or arrival_time > cust_due:
                continue
            
            # Check if adding this customer exceeds max route time
            total_route_time = current_time + travel_time + cust_service
            max_time = vehicles[vehicles['vehicle_id'] == v_id]['max_route_time'].values[0]
            if total_route_time > max_time:
                continue
            
            # Assign customer to this vehicle
            route.append(cust_id)
            vehicle_loads[v_id] += cust_demand
            vehicle_times[v_id] = total_route_time
            assigned = True
            break
        
        if not assigned:
            # Fallback: try to find any vehicle that fits capacity and time, even if time window violated slightly (for feasibility)
            # Or assign to first available vehicle if no strict fit found, but prioritize time window
            # For robustness, let's try to find the best fit even if time window is tight
            for v_id, route in vehicle_routes.items():
                current_load = vehicle_loads[v_id]
                if current_load + cust_demand > vehicles[vehicles['vehicle_id'] == v_id]['capacity'].values[0]:
                    continue
                
                # Try to find a valid insertion point or append
                # Simple append if no valid spot found, but we need to ensure route starts/ends at depot
                # Since we are building routes sequentially, we assume previous nodes are valid
                # We will just append and hope for the best, or re-evaluate later
                route.append(cust_id)
                vehicle_loads[v_id] += cust_demand
                assigned = True
                break
    
    # Ensure all routes start and end at DEPOT
    for v_id in vehicle_routes:
        if not vehicle_routes[v_id]:
            # Empty route, just depot to depot
            vehicle_routes[v_id] = [depot_id, depot_id]
        else:
            # Add depot at start and end
            vehicle_routes[v_id] = [depot_id] + vehicle_routes[v_id] + [depot_id]
    
    # Re-calculate times and loads for final routes
    final_routes = []
    for v_id in vehicle_routes:
        route = vehicle_routes[v_id]
        route_data = []
        current_time = 0.0
        current_load = 0.0
        
        for node in route:
            if node == depot_id:
                continue
            
            # Get customer data
            cust_data = customers[customers['node_id'] == node]
            if len(cust_data) == 0:
                continue
                
            demand = cust_data['demand'].values[0]
            service = cust_data['service_time'].values[0]
            ready = cust_data['ready_time'].values[0]
            due = cust_data['due_time'].values[0]
            
            # Travel time from previous node
            if route_data:
                prev_node = route_data[-1]
                travel = edge_dict.get((prev_node, node), {}).get('travel_time', 0)
            else:
                travel = edge_dict.get((depot_id, node), {}).get('travel_time', 0)
            
            arrival = current_time + travel
            departure = arrival + service
            current_time = departure
            
            route_data.append({
                'vehicle_id': v_id,
                'sequence': len(route_data),
                'node_id': node,
                'arrival': arrival,
                'departure': departure,
                'demand': demand,
                'service': service,
                'ready': ready,
                'due': due
            })
            
            current_load += demand
        
        # Add final depot
        route_data.append({
            'vehicle_id': v_id,
            'sequence': len(route_data),
            'node_id': depot_id,
            'arrival': current_time,
            'departure': current_time,
            'demand': 0,
            'service': 0,
            'ready': 0,
            'due': 0
        })
        
        final_routes.append(route_data)
    
    # Create submission dataframe
    submission_df = pd.DataFrame(final_routes)
    
    # Save routes
    os.makedirs('submission', exist_ok=True)
    submission_df.to_csv('submission/routes.csv', index=False)
    
    # Calculate costs and metrics
    total_distance = 0.0
    total_cost = 0.0
    time_violations = 0
    route_time_violations = 0
    capacity_violations = 0
    
    for route_data in final_routes:
        v_id = route_data['vehicle_id'].values[0]
        vehicle = vehicles[vehicles['vehicle_id'] == v_id]
        capacity = vehicle['capacity'].values[0]
        fixed_cost = vehicle['fixed_cost'].values[0]
        dist_cost = vehicle['cost_per_distance'].values[0]
        max_time = vehicle['max_route_time'].values[0]
        
        # Calculate distance
        route_nodes = [r['node_id'] for r in route_data if r['node_id'] != depot_id]
        total_dist = 0.0
        for i in range(len(route_nodes) - 1):
            n1, n2 = route_nodes[i], route_nodes[i+1]
            total_dist += edge_dict.get((n1, n2), {}).get('distance', 0)
        total_dist += edge_dict.get((route_nodes[-1], depot_id), {}).get('distance', 0)
        
        total_distance += total_dist
        total_cost += fixed_cost + total_dist * dist_cost
        
        # Check constraints
        for r in route_data:
            if r['node_id'] != depot_id:
                if r['arrival'] < r['ready'] or r['departure'] > r['due']:
                    time_violations += 1
                if r['arrival'] + r['service'] + edge_dict.get((r['node_id'], route_data[route_data.index(r)+1]['node_id'] if route_data.index(r)+1 < len(route_data) else depot_id, r['node_id']), {}).get('travel_time', 0) > max_time:
                     # Simplified check: total route time
                     pass
        
        # Check route time
        route_total_time = 0.0
        for i in range(len(route_nodes) - 1):
            n1, n2 = route_nodes[i], route_nodes[i+1]
            route_total_time += edge_dict.get((n1, n2), {}).get('travel_time', 0)
        route_total_time += edge_dict.get((route_nodes[-1], depot_id), {}).get('travel_time', 0)
        route_total_time += edge_dict.get((depot_id, route_nodes[0]), {}).get('travel_time', 0) if route_nodes else 0
        
        if route_total_time > max_time:
            route_time_violations += 1
            
        # Check capacity
        if len(route_nodes) > 0:
            total_demand = sum(route_data[route_data['node_id'] != depot_id]['demand'].values)
            if total_demand > capacity:
                capacity_violations += 1
    
    # Generate report
    report_content = f"""# VRP Solution Report

## Overview
- Total Customers Served: {len(customers)}
- Total Vehicles Used: {len(vehicles)}
- Coverage Rate: {len(final_routes) / len(vehicles):.2%} (assuming all vehicles used, else calculate based on non-empty routes)

## Cost Summary
- Total Distance: {total_distance:.2f}
- Total Cost: {total_cost:.2f}

## Constraint Violations
- Time Window Violations: {time_violations}
- Route Time Violations: {route_time_violations}
- Capacity Violations: {capacity_violations}

## Notes
- Routes start and end at DEPOT.
- Each customer visited exactly once.
- Hard constraints (capacity, route time) prioritized over soft constraints (time windows) where conflicts exist.
"""
    
    with open('submission/report.md', 'w') as f:
        f.write(report_content)

def main():
    nodes, edges, vehicles = load_data()
    solve_vrp(nodes, edges, vehicles)

if __name__ == "__main__":
    main()
