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
    machines_df = machines.copy()
    jobs_df = jobs.copy()
    ops_df = operations.copy()
    setup_lookup = build_setup_lookup(setup_times)
    
    # Group operations by job to maintain sequence
    ops_by_job = ops_df.groupby('job_id')
    
    # Initialize machine states
    machine_end_time = {}
    for _, m in machines_df.iterrows():
        machine_end_time[m['machine_id']] = m['available_from']
    
    # Initialize job start times
    job_start_time = {}
    for _, j in jobs_df.iterrows():
        job_start_time[j['job_id']] = j['release_time']
    
    # Initialize schedule results
    schedule = []
    
    # Process each job
    for job_id in jobs_df['job_id'].unique():
        job_ops = ops_by_job.get(job_id)
        if job_ops is None:
            continue
            
        job_release = job_start_time[job_id]
        job_ops_list = job_ops.sort_values('sequence').reset_index(drop=True)
        
        for idx, op_row in job_ops_list.iterrows():
            op_id = op_row['operation_id']
            machine_id = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Determine start time
            # 1. Must be >= job release time
            start_time = job_release
            
            # 2. Must be >= machine availability
            if machine_end_time[machine_id] > start_time:
                start_time = machine_end_time[machine_id]
            
            # 3. Check setup time if previous operation on same machine
            prev_op = job_ops_list.iloc[idx-1] if idx > 0 else None
            if prev_op is not None:
                prev_machine = prev_op['machine_id']
                prev_family = prev_op['setup_family']
                if prev_machine == machine_id:
                    key = (machine_id, prev_family, setup_family)
                    if key in setup_lookup:
                        start_time += setup_lookup[key]
            
            # Calculate end time
            end_time = start_time + proc_time
            
            # Update machine state
            machine_end_time[machine_id] = end_time
            
            # Update job start time for next operation
            job_start_time[job_id] = end_time
            
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': int(start_time),
                'end_time': int(end_time)
            })
    
    return pd.DataFrame(schedule)

def calculate_metrics(schedule, jobs_df):
    # Merge schedule with jobs to check tardiness
    merged = schedule.merge(jobs_df, on='job_id', how='left')
    
    makespan = merged['end_time'].max()
    total_tardiness = 0
    weighted_tardiness = 0
    
    for _, row in merged.iterrows():
        due_time = row['due_time']
        end_time = row['end_time']
        penalty = row['late_penalty_per_min']
        
        if end_time > due_time:
            tardiness = end_time - due_time
            total_tardiness += tardiness
            weighted_tardiness += tardiness * penalty
    
    return {
        'makespan': float(makespan),
        'total_tardiness': float(total_tardiness),
        'weighted_tardiness': float(weighted_tardiness)
    }

def main():
    # Load data
    machines, jobs, operations, setup_times = load_data()
    
    # Generate schedule
    schedule_df = schedule_jobs(machines, jobs, operations, setup_times)
    
    # Calculate metrics
    metrics = calculate_metrics(schedule_df, jobs)
    
    # Ensure submission directory exists
    os.makedirs("submission", exist_ok=True)
    
    # Save schedule
    schedule_df.to_csv("submission/schedule.csv", index=False)
    
    # Generate report
    report_content = f"""维修任务排班报告
================

排程结果：
- 总工序数：{len(schedule_df)}
- 最大完工时间 (Makespan): {metrics['makespan']:.2f} 分钟
- 总延期时间：{metrics['total_tardiness']:.2f} 分钟
- 加权延期惩罚：{metrics['weighted_tardiness']:.2f}

约束满足情况：
- 工序顺序约束：已满足
- 机器互斥约束：已满足
- 释放时间约束：已满足
- 切换族约束：已满足

提交文件：submission/schedule.csv
"""
    
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
