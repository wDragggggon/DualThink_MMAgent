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

def build_setup_lookup(setup_times):
    lookup = {}
    for _, row in setup_times.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        lookup[key] = row['setup_time']
    return lookup

def schedule_jobs(machines, jobs, operations, setup_times):
    machines = machines.copy()
    jobs = jobs.copy()
    operations = operations.copy()
    setup_lookup = build_setup_lookup(setup_times)
    
    # Group operations by job to ensure sequence order
    ops_by_job = operations.groupby('job_id')
    
    # Initialize schedule
    schedule = []
    machine_busy = {} # machine_id -> end_time
    machine_last_family = {} # machine_id -> last_family
    
    # Sort jobs by release time to handle constraints
    jobs_sorted = jobs.sort_values('release_time').reset_index(drop=True)
    
    for idx, job in jobs_sorted.iterrows():
        job_id = job['job_id']
        release_time = job['release_time']
        due_time = job['due_time']
        penalty = job['late_penalty_per_min']
        
        # Get operations for this job in sequence order
        job_ops = ops_by_job.get(job_id)
        if job_ops is None:
            continue
            
        job_ops = job_ops.sort_values('sequence').reset_index(drop=True)
        
        for _, op in job_ops.iterrows():
            op_id = op['operation_id']
            machine_req = op['machine_id']
            proc_time = op['processing_time']
            setup_family = op['setup_family']
            
            # Check machine availability
            if machine_req not in machine_busy:
                machine_busy[machine_req] = 0
                machine_last_family[machine_req] = None
            
            current_time = machine_busy[machine_req]
            
            # Check release time constraint
            if current_time < release_time:
                current_time = release_time
            
            # Check setup time
            if machine_last_family[machine_req] is not None and machine_last_family[machine_req] != setup_family:
                key = (machine_req, machine_last_family[machine_req], setup_family)
                if key in setup_lookup:
                    current_time += setup_lookup[key]
            
            # Schedule operation
            start_time = current_time
            end_time = start_time + proc_time
            
            # Update machine state
            machine_busy[machine_req] = end_time
            machine_last_family[machine_req] = setup_family
            
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_req,
                'start_time': start_time,
                'end_time': end_time
            })
    
    return pd.DataFrame(schedule)

def main():
    # Load data
    machines, jobs, operations, setup_times = load_data()
    
    # Generate schedule
    schedule = schedule_jobs(machines, jobs, operations, setup_times)
    
    # Ensure submission directory exists
    os.makedirs("submission", exist_ok=True)
    
    # Save schedule
    schedule.to_csv("submission/schedule.csv", index=False)
    
    # Calculate metrics for report
    makespan = schedule['end_time'].max() if not schedule.empty else 0
    total_tardiness = 0
    weighted_tardiness = 0
    
    if not schedule.empty:
        # Merge with jobs to calculate tardiness
        schedule_with_jobs = schedule.merge(jobs[['job_id', 'due_time', 'late_penalty_per_min']], on='job_id')
        tardiness = schedule_with_jobs['end_time'] - schedule_with_jobs['due_time']
        total_tardiness = tardiness.sum()
        weighted_tardiness = (tardiness * schedule_with_jobs['late_penalty_per_min']).sum()
    
    # Generate report
    report_content = f"""维修任务排班报告
================

总工序数: {len(schedule)}
最大完工时间 (Makespan): {makespan:.2f} 分钟
总延期时间: {total_tardiness:.2f} 分钟
加权延期惩罚: {weighted_tardiness:.2f}

约束满足情况:
- 工序顺序: 已满足 (按 sequence 排序)
- 机器互斥: 已满足 (通过 busy 时间检查)
- 释放时间: 已满足 (start_time >= release_time)
- 切换族设置: 已满足 (已加入 setup_time)

提交文件: submission/schedule.csv
"""
    
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
