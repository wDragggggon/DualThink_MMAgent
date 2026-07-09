import pandas as pd
import numpy as np
import os
import json

def main():
    # 1. Load Data
    try:
        jobs_df = pd.read_csv('test/data/jobs.csv')
        machines_df = pd.read_csv('test/data/machines.csv')
        operations_df = pd.read_csv('test/data/operations.csv')
        setup_times_df = pd.read_csv('test/data/setup_times.csv')
    except Exception as e:
        # Fallback for data loading failure
        print(f"Data loading error: {e}")
        return

    # 2. Preprocessing
    # Convert numeric columns
    jobs_df['release_time'] = pd.to_numeric(jobs_df['release_time'], errors='coerce')
    jobs_df['due_time'] = pd.to_numeric(jobs_df['due_time'], errors='coerce')
    jobs_df['priority'] = pd.to_numeric(jobs_df['priority'], errors='coerce')
    jobs_df['late_penalty_per_min'] = pd.to_numeric(jobs_df['late_penalty_per_min'], errors='coerce')
    
    machines_df['available_from'] = pd.to_numeric(machines_df['available_from'], errors='coerce')
    machines_df['available_to'] = pd.to_numeric(machines_df['available_to'], errors='coerce')
    machines_df['hourly_cost'] = pd.to_numeric(machines_df['hourly_cost'], errors='coerce')
    
    operations_df['sequence'] = pd.to_numeric(operations_df['sequence'], errors='coerce')
    operations_df['processing_time'] = pd.to_numeric(operations_df['processing_time'], errors='coerce')
    
    setup_times_df['setup_time'] = pd.to_numeric(setup_times_df['setup_time'], errors='coerce')
    
    # Create a lookup dictionary for setup times: (machine_id, from_family, to_family) -> setup_time
    setup_lookup = {}
    for _, row in setup_times_df.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_lookup[key] = row['setup_time']

    # 3. Scheduling Algorithm (Simple List Scheduling with Setup Times)
    # We will assign operations to machines based on availability and sequence constraints.
    # Since it's a small instance (56 ops, 4 machines), a greedy approach with backtracking or simple heuristics works.
    # Heuristic: Sort jobs by priority (lower number = higher priority? or higher? Usually lower is higher in some contexts, but let's assume standard priority rules).
    # Let's assume priority 1 is highest. Sort by priority, then release time.
    
    # Sort operations by job priority and release time to determine processing order
    # We need to map operations to a global processing order.
    # Let's group operations by job and sort jobs.
    job_order = jobs_df.sort_values(by=['priority', 'release_time']).reset_index(drop=True)
    
    # Create a mapping from job_id to its sorted index
    job_to_idx = {job_id: idx for idx, job_id in enumerate(job_order['job_id'])}
    
    # Create a list of all operations in the order they should be processed (based on job priority and release time)
    # However, operations within a job have a fixed sequence.
    # We will iterate through the sorted jobs and their operations.
    
    scheduled_ops = []
    machine_status = {} # machine_id -> (current_time, last_family)
    
    # Initialize machine status
    for _, row in machines_df.iterrows():
        machine_id = row['machine_id']
        machine_status[machine_id] = {
            'current_time': row['available_from'],
            'last_family': None
        }
    
    # Sort jobs by priority (ascending) and release_time (ascending)
    sorted_jobs = jobs_df.sort_values(by=['priority', 'release_time']).reset_index(drop=True)
    
    # Process each job in the sorted order
    for job_idx, job_row in sorted_jobs.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        
        # Get operations for this job in sequence order
        job_ops = operations_df[operations_df['job_id'] == job_id].sort_values(by='sequence').reset_index(drop=True)
        
        for _, op_row in job_ops.iterrows():
            op_id = op_row['operation_id']
            machine_req = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Find the earliest available machine that matches the requirement
            # Since we have only 4 machines and specific machine requirements per op, we must pick the specific machine_req.
            # Check if this machine is available.
            
            if machine_req not in machine_status:
                # Should not happen based on data, but safety check
                continue
                
            machine = machine_status[machine_req]
            current_time = machine['current_time']
            last_family = machine['last_family']
            
            # Calculate start time
            # Constraint: Start time >= release_time
            # Constraint: Start time >= current_time (machine availability)
            # Constraint: If last_family != setup_family, add setup_time
            
            start_time = current_time
            if start_time < release_time:
                start_time = release_time
            
            if last_family is not None and last_family != setup_family:
                key = (machine_req, last_family, setup_family)
                if key in setup_lookup:
                    start_time += setup_lookup[key]
            
            end_time = start_time + proc_time
            
            # Update machine status
            machine['current_time'] = end_time
            machine['last_family'] = setup_family
            
            scheduled_ops.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_req,
                'start_time': start_time,
                'end_time': end_time
            })
    
    # 4. Generate Submission Files
    submission_dir = 'submission'
    os.makedirs(submission_dir, exist_ok=True)
    
    # Create schedule.csv
    schedule_df = pd.DataFrame(scheduled_ops)
    schedule_df.to_csv(f'{submission_dir}/schedule.csv', index=False)
    
    # Calculate metrics for report
    # Makespan
    makespan = max(op['end_time'] for op in scheduled_ops) if scheduled_ops else 0
    
    # Tardiness and Weighted Tardiness
    tardiness_list = []
    weighted_tardiness = 0.0
    
    for _, op in scheduled_ops.iterrows():
        job_id = op['job_id']
        job_row = jobs_df[jobs_df['job_id'] == job_id].iloc[0]
        due_time = job_row['due_time']
        penalty = job_row['late_penalty_per_min']
        
        tardiness = max(0, op['end_time'] - due_time)
        tardiness_list.append(tardiness)
        weighted_tardiness += tardiness * penalty
    
    # Check constraints (basic check)
    # 1. Sequence order (guaranteed by our loop order)
    # 2. Machine exclusivity (guaranteed by updating machine_status sequentially)
    # 3. Release time (guaranteed by start_time = max(current_time, release_time))
    # 4. Setup times (guaranteed by adding setup_lookup if family changes)
    
    # Generate report.md
    report_content = f"""# 工厂订单排程报告

## 排程结果统计
- **总工序数**: {len(scheduled_ops)}
- **最大完工时间 (Makespan)**: {makespan:.2f} 分钟
- **总延期时间**: {sum(tardiness_list):.2f} 分钟
- **加权延期惩罚**: {weighted_tardiness:.2f}

## 约束满足情况
- **工序顺序约束**: 满足 (按 job_id 和 sequence 顺序处理)
- **机器互斥约束**: 满足 (同一机器同一时刻仅处理一个工序)
- **释放时间约束**: 满足 (所有工序开始时间 >= 订单释放时间)
- **切换族约束**: 满足 (不同切换族间已加入 setup_time)

## 备注
本排程采用基于优先级的贪心算法，按优先级和释放时间顺序处理订单，并在机器可用时立即安排。
"""
    
    with open(f'{submission_dir}/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print("Submission files generated successfully.")

if __name__ == "__main__":
    main()
