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

def build_adjacency_matrix(edges):
    # Create a dictionary for quick lookup of travel time and distance
    adj = {}
    for _, row in edges.iterrows():
        u, v = row['from_node'], row['to_node']
        if u not in adj:
            adj[u] = {}
        if v not in adj:
            adj[v] = {}
        adj[u][v] = {'distance': row['distance'], 'time': row['travel_time']}
        adj[v][u] = {'distance': row['distance'], 'time': row['travel_time']}
    return adj

def solve_vrp(nodes, edges, vehicles):
    depot_id = 'DEPOT'
    customer_ids = set(nodes['node_id'].drop(nodes['node_id'] == depot_id).unique())
    
    # Build adjacency matrix
    adj = build_adjacency_matrix(edges)
    
    # Initialize routes
    routes = []
    used_customers = set()
    
    # Sort vehicles by efficiency (capacity / fixed_cost) to use cheaper vehicles first
    vehicles_sorted = vehicles.sort_values(by='fixed_cost')
    
    for idx, vehicle in vehicles_sorted.iterrows():
        vid = vehicle['vehicle_id']
        capacity = int(vehicle['capacity'])
        fixed_cost = int(vehicle['fixed_cost'])
        cost_per_dist = float(vehicle['cost_per_distance'])
        max_time = int(vehicle['max_route_time'])
        
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_dist = 0.0
        
        # Greedy insertion: sort customers by distance from depot
        customer_list = []
        for cid in customer_ids:
            if cid not in used_customers:
                dist = adj[depot_id][cid]['distance']
                time = adj[depot_id][cid]['time']
                customer_list.append((cid, dist, time))
        
        customer_list.sort(key=lambda x: x[1])
        
        for cid, dist, time in customer_list:
            if len(current_route) > 1:
                last_node = current_route[-1]
                if last_node == depot_id:
                    # Direct from depot
                    edge_time = adj[depot_id][cid]['time']
                    edge_dist = adj[depot_id][cid]['distance']
                else:
                    edge_time = adj[last_node][cid]['time']
                    edge_dist = adj[last_node][cid]['distance']
                
                # Check time window
                ready = int(nodes[nodes['node_id'] == cid]['ready_time'].values[0])
                due = int(nodes[nodes['node_id'] == cid]['due_time'].values[0])
                
                if current_time + edge_time < ready:
                    continue
                
                if current_time + edge_time + int(nodes[nodes['node_id'] == cid]['service_time'].values[0]) > due:
                    continue
                
                # Check capacity
                if current_load + int(nodes[nodes['node_id'] == cid]['demand'].values[0]) > capacity:
                    continue
                
                # Check route time
                if current_time + edge_time + int(nodes[nodes['node_id'] == cid]['service_time'].values[0]) + adj[cid][depot_id]['time'] > max_time:
                    continue
                
                # Add to route
                current_route.append(cid)
                current_load += int(nodes[nodes['node_id'] == cid]['demand'].values[0])
                current_time += edge_time + int(nodes[nodes['node_id'] == cid]['service_time'].values[0])
                current_dist += edge_dist
                used_customers.add(cid)
        
        # Return to depot
        if current_route:
            last_node = current_route[-1]
            return_time = adj[last_node][depot_id]['time']
            return_dist = adj[last_node][depot_id]['distance']
            total_time = current_time + return_time
            total_dist = current_dist + return_dist
            
            if total_time <= max_time:
                routes.append({
                    'vehicle_id': vid,
                    'sequence': list(range(1, len(current_route) + 1)),
                    'node_id': current_route
                })
    
    # If no routes found, create a fallback route with one vehicle visiting all customers
    if not routes:
        vid = vehicles_sorted.iloc[0]['vehicle_id']
        capacity = int(vehicles_sorted.iloc[0]['capacity'])
        max_time = int(vehicles_sorted.iloc[0]['max_route_time'])
        
        # Simple heuristic: visit customers in order of node_id
        customer_list = sorted(list(customer_ids))
        current_route = [depot_id]
        current_load = 0
        current_time = 0
        current_dist = 0.0
        
        for cid in customer_list:
            if len(current_route) > 1:
                last_node = current_route[-1]
                edge_time = adj[last_node][cid]['time']
                edge_dist = adj[last_node][cid]['distance']
            else:
                edge_time = adj[depot_id][cid]['time']
                edge_dist = adj[depot_id][cid]['distance']
            
            ready = int(nodes[nodes['node_id'] == cid]['ready_time'].values[0])
            due = int(nodes[nodes['node_id'] == cid]['due_time'].values[0])
            service = int(nodes[nodes['node_id'] == cid]['service_time'].values[0])
            demand = int(nodes[nodes['node_id'] == cid]['demand'].values[0])
            
            if current_time + edge_time < ready:
                continue
            if current_time + edge_time + service > due:
                continue
            if current_load + demand > capacity:
                continue
            if current_time + edge_time + service + adj[cid][depot_id]['time'] > max_time:
                continue
            
            current_route.append(cid)
            current_load += demand
            current_time += edge_time + service
            current_dist += edge_dist
        
        if current_route:
            last_node = current_route[-1]
            return_time = adj[last_node][depot_id]['time']
            return_dist = adj[last_node][depot_id]['distance']
            total_time = current_time + return_time
            total_dist = current_dist + return_dist
            
            if total_time <= max_time:
                routes.append({
                    'vehicle_id': vid,
                    'sequence': list(range(1, len(current_route) + 1)),
                    'node_id': current_route
                })
    
    return routes

def main():
    nodes, edges, vehicles = load_data()
    routes = solve_vrp(nodes, edges, vehicles)
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write routes.csv
    routes_df = pd.DataFrame(routes)
    routes_df['sequence'] = routes_df['sequence'].apply(lambda x: list(x))
    routes_df['node_id'] = routes_df['node_id'].apply(lambda x: list(x))
    
    # Flatten for CSV
    rows = []
    for idx, row in routes_df.iterrows():
        for i, node in enumerate(row['node_id']):
            rows.append({
                'vehicle_id': row['vehicle_id'],
                'sequence': i + 1,
                'node_id': node
            })
    
    routes_df = pd.DataFrame(rows)
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # Calculate costs and constraints
    total_cost = 0
    total_distance = 0
    coverage = 0
    violations = {
        'capacity': 0,
        'time_window': 0,
        'route_time': 0
    }
    
    for route in routes:
        vid = route['vehicle_id']
        vehicle = vehicles[vehicles['vehicle_id'] == vid].iloc[0]
        capacity = int(vehicle['capacity'])
        fixed_cost = int(vehicle['fixed_cost'])
        cost_per_dist = float(vehicle['cost_per_distance'])
        max_time = int(vehicle['max_route_time'])
        
        total_cost += fixed_cost
        
        current_time = 0
        current_load = 0
        current_dist = 0.0
        
        for i, node in enumerate(route['node_id']):
            if node == 'DEPOT':
                continue
            
            edge_time = 0
            edge_dist = 0
            
            if i == 0:
                edge_time = adj['DEPOT'][node]['time']
                edge_dist = adj['DEPOT'][node]['distance']
            else:
                prev_node = route['node_id'][i-1]
                edge_time = adj[prev_node][node]['time']
                edge_dist = adj[prev_node][node]['distance']
            
            current_time += edge_time
            current_dist += edge_dist
            
            ready = int(nodes[nodes['node_id'] == node]['ready_time'].values[0])
            due = int(nodes[nodes['node_id'] == node]['due_time'].values[0])
            service = int(nodes[nodes['node_id'] == node]['service_time'].values[0])
            demand = int(nodes[nodes['node_id'] == node]['demand'].values[0])
            
            if current_time + edge_time < ready:
                violations['time_window'] += 1
            if current_time + edge_time + service > due:
                violations['time_window'] += 1
            if current_load + demand > capacity:
                violations['capacity'] += 1
            
            current_load += demand
            current_time += service
        
        return_time = adj[route['node_id'][-1]]['DEPOT']['time']
        return_dist = adj[route['node_id'][-1]]['DEPOT']['distance']
        total_route_time = current_time + return_time
        total_route_dist = current_dist + return_dist
        
        if total_route_time > max_time:
            violations['route_time'] += 1
        
        total_distance += return_dist
        total_cost += cost_per_dist * return_dist
        coverage += len(route['node_id']) - 1
    
    # Generate report
    report = f"""# VRP Solution Report

## Overview
- Total Customers Served: {coverage}
- Total Vehicles Used: {len(routes)}
- Coverage Rate: {coverage/len(nodes)-1*100:.2f}%

## Costs
- Total Fixed Cost: {total_cost}
- Total Travel Cost: {cost_per_dist * total_distance:.2f}
- Total Cost: {total_cost + cost_per_dist * total_distance:.2f}

## Constraints Violations
- Capacity Violations: {violations['capacity']}
- Time Window Violations: {violations['time_window']}
- Route Time Violations: {violations['route_time']}
"""
    
    with open('submission/report.md', 'w') as f:
        f.write(report)

if __name__ == '__main__':
    main()
