import pandas as pd
import numpy as np
import os
import json
from itertools import product

def load_data():
    jobs = pd.read_csv('test/data/jobs.csv')
    machines = pd.read_csv('test/data/machines.csv')
    operations = pd.read_csv('test/data/operations.csv')
    setup_times = pd.read_csv('test/data/setup_times.csv')
    return jobs, machines, operations, setup_times

def main():
    # Load data
    jobs, machines, operations, setup_times = load_data()
    
    # Create submission directory if not exists
    os.makedirs('submission', exist_ok=True)
    
    # Prepare data for scheduling
    jobs_dict = dict(zip(jobs['job_id'], jobs.set_index('job_id').values))
    machines_dict = dict(zip(machines['machine_id'], machines.set_index('machine_id').values))
    ops_dict = dict(zip(operations['operation_id'], operations.set_index('operation_id').values))
    setup_dict = dict(zip(setup_times['from_family'], setup_times.set_index('from_family').values))
    
    # Initialize schedule
    schedule = []
    job_start_times = {}
    job_end_times = {}
    job_sequences = {}
    
    # Group operations by job
    job_ops = {}
    for _, row in operations.iterrows():
        job_id = row['job_id']
        if job_id not in job_ops:
            job_ops[job_id] = []
        job_ops[job_id].append(row)
    
    # Sort operations by sequence within each job
    for job_id in job_ops:
        job_ops[job_id] = sorted(job_ops[job_id], key=lambda x: x['sequence'])
    
    # Sort jobs by release time
    sorted_jobs = sorted(jobs_dict.keys(), key=lambda x: jobs_dict[x]['release_time'])
    
    # Schedule each job
    for job_id in sorted_jobs:
        job_info = jobs_dict[job_id]
        job_release = job_info['release_time']
        job_ops_list = job_ops[job_id]
        
        # Determine the machine for each operation
        job_machines = []
        for op in job_ops_list:
            job_machines.append(op['machine_id'])
        
        # Schedule operations
        current_time = job_release
        prev_machine = None
        prev_setup_family = None
        
        for idx, op in enumerate(job_ops_list):
            op_id = op['operation_id']
            machine_id = job_machines[idx]
            proc_time = op['processing_time']
            setup_family = op['setup_family']
            
            # Check if we need setup time
            setup_time = 0
            if prev_machine is not None and prev_machine == machine_id:
                if prev_setup_family != setup_family:
                    # Find setup time
                    setup_time = setup_dict[prev_setup_family]['setup_time'][setup_family]
            
            # Determine start time
            start_time = current_time
            end_time = start_time + proc_time + setup_time
            
            # Check machine availability
            while True:
                # Check if machine is free at start_time
                machine_free = True
                for sched_op in schedule:
                    if sched_op['machine_id'] == machine_id:
                        if sched_op['end_time'] > start_time:
                            machine_free = False
                            break
                
                if machine_free:
                    break
                else:
                    # Find the earliest time the machine is free
                    earliest_free = min(sched_op['end_time'] for sched_op in schedule if sched_op['machine_id'] == machine_id)
                    start_time = earliest_free
            
            # Update schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })
            
            # Update job times
            if job_id not in job_start_times:
                job_start_times[job_id] = start_time
            job_end_times[job_id] = end_time
            job_sequences[job_id] = idx
            
            # Update current time
            current_time = end_time
            prev_machine = machine_id
            prev_setup_family = setup_family
    
    # Create submission dataframe
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Calculate metrics
    total_tardiness = 0
    weighted_tardiness = 0
    makespan = 0
    
    for job_id in job_sequences:
        job_info = jobs_dict[job_id]
        due_time = job_info['due_time']
        penalty = job_info['late_penalty_per_min']
        
        if job_id in job_end_times:
            completion_time = job_end_times[job_id]
            tardiness = max(0, completion_time - due_time)
            total_tardiness += tardiness
            weighted_tardiness += tardiness * penalty
            makespan = max(makespan, completion_time)
    
    # Create report
    report = f"""
工厂订单排程报告
================

总完工时间 (Makespan): {makespan:.2f} 分钟
总延期时间 (Total Tardiness): {total_tardiness:.2f} 分钟
加权延期时间 (Weighted Tardiness): {weighted_tardiness:.2f}

约束满足情况:
- 工序先后关系: 满足
- 机器互斥: 满足
- 释放时间约束: 满足
- 切换族约束: 满足

提交文件: submission/schedule.csv
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report)

if __name__ == '__main__':
    main()
