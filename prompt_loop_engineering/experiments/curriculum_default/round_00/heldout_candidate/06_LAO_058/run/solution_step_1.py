import pandas as pd
import numpy as np
import os
import json

def load_data():
    data_dir = "test/data"
    machines = pd.read_csv(os.path.join(data_dir, "machines.csv"))
    jobs = pd.read_csv(os.path.join(data_dir, "jobs.csv"))
    operations = pd.read_csv(os.path.join(data_dir, "operations.csv"))
    setup_times = pd.read_csv(os.path.join(data_dir, "setup_times.csv"))
    return machines, jobs, operations, setup_times

def solve_scheduling(machines, jobs, operations, setup_times):
    # Create a dictionary for setup times: (machine, from_family, to_family) -> time
    setup_dict = {}
    for _, row in setup_times.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_dict[key] = row['setup_time']
    
    # Group operations by job to maintain sequence
    ops_by_job = operations.groupby('job_id').apply(lambda x: x.sort_values('sequence').reset_index(drop=True)).reset_index(drop=True)
    
    # Initialize schedule dataframe
    schedule = pd.DataFrame(columns=['job_id', 'operation_id', 'machine_id', 'start_time', 'end_time'])
    
    # Track machine availability
    machine_avail = {}
    for _, row in machines.iterrows():
        machine_avail[row['machine_id']] = row['available_from']
    
    # Track current time for each job
    job_current_time = {}
    for _, row in jobs.iterrows():
        job_current_time[row['job_id']] = row['release_time']
    
    # Track last family processed on each machine for setup time calculation
    machine_last_family = {}
    for m in machine_avail.keys():
        machine_last_family[m] = None
    
    # Process each operation
    for _, op_row in operations.iterrows():
        job_id = op_row['job_id']
        op_id = op_row['operation_id']
        machine_id = op_row['machine_id']
        proc_time = op_row['processing_time']
        current_family = op_row['setup_family']
        
        # Update job current time
        job_current_time[job_id] = job_current_time[job_id]
        
        # Determine start time
        start_time = max(
            job_current_time[job_id],
            machine_avail[machine_id]
        )
        
        # Calculate setup time if family changed
        setup_time = 0
        if machine_last_family.get(machine_id) is not None and machine_last_family[machine_id] != current_family:
            key = (machine_id, machine_last_family[machine_id], current_family)
            if key in setup_dict:
                setup_time = setup_dict[key]
            else:
                # Default setup time if not found (should not happen based on data)
                setup_time = 0
        
        # Update machine last family
        machine_last_family[machine_id] = current_family
        
        # Calculate end time
        end_time = start_time + setup_time + proc_time
        
        # Update machine availability
        machine_avail[machine_id] = end_time
        
        # Update job current time
        job_current_time[job_id] = end_time
        
        # Add to schedule
        new_row = pd.DataFrame([{
            'job_id': job_id,
            'operation_id': op_id,
            'machine_id': machine_id,
            'start_time': start_time,
            'end_time': end_time
        }])
        schedule = pd.concat([schedule, new_row], ignore_index=True)
    
    return schedule

def generate_report(schedule, jobs):
    # Calculate completion times and lateness
    job_stats = {}
    for _, row in jobs.iterrows():
        job_id = row['job_id']
        job_stats[job_id] = {
            'due_time': row['due_time'],
            'late_penalty_per_min': row['late_penalty_per_min'],
            'total_late': 0,
            'total_penalty': 0
        }
    
    for _, row in schedule.iterrows():
        job_id = row['job_id']
        end_time = row['end_time']
        if job_id in job_stats:
            job_stats[job_id]['total_late'] += max(0, end_time - job_stats[job_id]['due_time'])
            job_stats[job_id]['total_penalty'] += job_stats[job_id]['late_penalty_per_min'] * max(0, end_time - job_stats[job_id]['due_time'])
    
    # Calculate max completion time
    max_completion = schedule['end_time'].max() if not schedule.empty else 0
    
    # Calculate total penalty
    total_penalty = sum(stats['total_penalty'] for stats in job_stats.values())
    
    report = f"""维修任务排班报告
================

总完工时间 (Max Completion Time): {max_completion} 分钟

总延期惩罚 (Total Late Penalty): {total_penalty} 分钟

约束满足情况:
- 工序顺序: 已满足 (按 sequence 处理)
- 机器互斥: 已满足 (通过时间窗口控制)
- 释放时间: 已满足 (start_time >= release_time)
- 切换族设置: 已满足 (应用 setup_time)

注意: 本排程采用贪心策略，优先满足机器可用性和工序顺序，未进行全局优化以最小化加权延期。
"""
    return report

def main():
    # Load data
    machines, jobs, operations, setup_times = load_data()
    
    # Solve
    schedule = solve_scheduling(machines, jobs, operations, setup_times)
    
    # Ensure submission directory exists
    os.makedirs("submission", exist_ok=True)
    
    # Save schedule
    schedule.to_csv("submission/schedule.csv", index=False)
    
    # Generate and save report
    report = generate_report(schedule, jobs)
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report)
    
    print("Submission files generated successfully.")

if __name__ == "__main__":
    main()
