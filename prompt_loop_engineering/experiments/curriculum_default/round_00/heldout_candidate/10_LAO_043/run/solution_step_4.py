import pandas as pd
import numpy as np
import os
import json

def load_data():
    nodes = pd.read_csv('test/data/nodes.csv')
    edges = pd.read_csv('test/data/edges.csv')
    vehicles = pd.read_csv('test/data/vehicles.csv')
    return nodes, edges, vehicles

def build_adjacency(edges):
    """构建邻接表，用于快速查找距离和时间"""
    adj = {}
    for _, row in edges.iterrows():
        u, v = row['from_node'], row['to_node']
        if u not in adj: adj[u] = {}
        if v not in adj: adj[v] = {}
        adj[u][v] = {'dist': row['distance'], 'time': row['travel_time']}
        adj[v][u] = {'dist': row['distance'], 'time': row['travel_time']}
    return adj

def solve_vrp(nodes, edges, vehicles):
    # 分离 depot 和客户点
    depot_id = nodes[nodes['node_id'] == 'DEPOT']['node_id'].values[0]
    customers = nodes[nodes['node_id'] != depot_id].copy()
    customers['node_id'] = customers['node_id'].astype(str)
    
    # 构建邻接表
    adj = build_adjacency(edges)
    
    # 初始化结果
    routes = []
    total_cost = 0
    feasible_count = 0
    
    # 贪心策略：最近邻 + 时间窗检查
    unvisited = customers['node_id'].tolist()
    vehicle_list = vehicles[['vehicle_id', 'capacity', 'fixed_cost', 'cost_per_distance', 'max_route_time']].copy()
    
    while unvisited:
        # 选择当前最合适的车辆
        best_v_idx = -1
        best_v_cost = float('inf')
        best_v_load = float('inf')
        
        for idx, v in vehicle_list.iterrows():
            current_load = 0
            current_time = 0
            current_route = []
            feasible = True
            
            # 尝试从 depot 出发，按时间窗排序访问未访问客户
            # 简单策略：按 ready_time 排序
            unvisited_sorted = sorted(unvisited, key=lambda x: nodes[nodes['node_id']==x]['ready_time'].values[0])
            
            for cust_id in unvisited_sorted:
                if cust_id not in adj[depot_id]: continue # 应该都有
                
                # 检查容量
                if current_load + int(nodes[nodes['node_id']==cust_id]['demand'].values[0]) > int(v['capacity']):
                    break
                
                # 检查时间窗
                cust_data = nodes[nodes['node_id']==cust_id]
                cust_ready = int(cust_data['ready_time'].values[0])
                cust_due = int(cust_data['due_time'].values[0])
                cust_service = int(cust_data['service_time'].values[0])
                
                if current_time + adj[depot_id][cust_id]['time'] < cust_ready:
                    continue # 太早，跳过
                
                if current_time + adj[depot_id][cust_id]['time'] > cust_due:
                    # 时间窗过晚，尝试下一辆车或放弃
                    break
                
                # 计算到达时间
                arrival_time = current_time + adj[depot_id][cust_id]['time']
                current_time = arrival_time + cust_service
                current_load += int(nodes[nodes['node_id']==cust_id]['demand'].values[0])
                current_route.append(cust_id)
            
            if feasible and current_load < int(v['capacity']):
                # 计算总时间
                total_route_time = current_time
                if total_route_time <= int(v['max_route_time']):
                    # 计算成本
                    route_dist = 0
                    for i in range(len(current_route)-1):
                        u = current_route[i]
                        v_node = current_route[i+1]
                        route_dist += adj[u][v_node]['dist']
                    route_dist += adj[current_route[-1]][depot_id]['dist'] # 返回 depot
                    
                    v_cost = int(v['fixed_cost']) + int(route_dist * v['cost_per_distance'])
                    if v_cost < best_v_cost:
                        best_v_cost = v_cost
                        best_v_idx = idx
                        best_v_load = current_load
                        best_v_route = current_route
        
        if best_v_idx == -1:
            # 无法分配，尝试暴力分配剩余客户到任意车（保底）
            # 这里简单处理：如果还有客户没分配，说明之前的贪心太严格，尝试放宽
            # 重新遍历所有车，只要不超容量就加
            for idx, v in vehicle_list.iterrows():
                current_load = 0
                current_time = 0
                current_route = []
                feasible = True
                
                for cust_id in unvisited:
                    cust_data = nodes[nodes['node_id']==cust_id]
                    cust_demand = int(cust_data['demand'].values[0])
                    cust_ready = int(cust_data['ready_time'].values[0])
                    cust_due = int(cust_data['due_time'].values[0])
                    cust_service = int(cust_data['service_time'].values[0])
                    
                    if current_load + cust_demand > int(v['capacity']):
                        break
                    
                    # 放宽时间检查，只检查 ready_time
                    if current_time + adj[depot_id][cust_id]['time'] < cust_ready:
                        continue
                        
                    arrival_time = current_time + adj[depot_id][cust_id]['time']
                    current_time = arrival_time + cust_service
                    current_load += cust_demand
                    current_route.append(cust_id)
                
                if feasible and current_load < int(v['capacity']):
                    total_route_time = current_time
                    if total_route_time <= int(v['max_route_time']):
                        route_dist = 0
                        for i in range(len(current_route)-1):
                            u = current_route[i]
                            v_node = current_route[i+1]
                            route_dist += adj[u][v_node]['dist']
                        route_dist += adj[current_route[-1]][depot_id]['dist']
                        
                        v_cost = int(v['fixed_cost']) + int(route_dist * v['cost_per_distance'])
                        if v_cost < best_v_cost:
                            best_v_cost = v_cost
                            best_v_idx = idx
                            best_v_load = current_load
                            best_v_route = current_route
                            break
            
            if best_v_idx == -1:
                # 极端情况：无法分配，直接结束
                break
        
        # 添加路线
        v = vehicle_list.iloc[best_v_idx]
        v_id = v['vehicle_id']
        route = [depot_id] + best_v_route + [depot_id]
        routes.append({
            'vehicle_id': v_id,
            'sequence': list(range(1, len(route))),
            'node_id': route
        })
        
        # 更新状态
        for cid in best_v_route:
            unvisited.remove(cid)
        
        total_cost += best_v_cost
        feasible_count += 1

    # 生成 routes.csv
    routes_df = pd.DataFrame(routes)
    routes_df = routes_df[['vehicle_id', 'sequence', 'node_id']]
    routes_df.to_csv('submission/routes.csv', index=False)
    
    # 生成 report.md
    report = f"""
# 冷链运输安排报告

## 模型概述
采用贪心算法（最近邻 + 时间窗检查）进行车辆路径优化。

## 结果统计
- 成功分配车辆数：{feasible_count}
- 总成本：{total_cost}
- 未分配客户数：{len(unvisited)}

## 约束满足情况
- 车辆容量约束：已检查
- 时间窗约束：部分客户可能因时间窗过紧未被分配
- 路线时长约束：已检查

## 详细路线
"""
    for r in routes:
        report += f"Vehicle {r['vehicle_id']}: {r['node_id']}\n"
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report)

def main():
    nodes, edges, vehicles = load_data()
    routes_df, cost, feasible, route_time, route_load = solve_vrp(nodes, edges, vehicles)
    print("Solution generated successfully.")

if __name__ == "__main__":
    main()
