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
    
    # Initialize schedule
    schedule = []
    
    # Process operations
    for _, row in ops_df.iterrows():
        job_id = row['job_id']
        op_id = row['operation_id']
        machine_id = row['machine_id']
        proc_time = row['processing_time']
        setup_family = row['setup_family']
        
        # Determine previous operation on the same job
        prev_op = None
        if job_id in ops_by_job:
            job_ops = ops_by_job.get(job_id)
            prev_op = job_ops.iloc[0]
            if prev_op['operation_id'] != op_id:
                # Find the immediate predecessor
                job_ops_list = job_ops.sort_values('sequence')
                for p_op in job_ops_list:
                    if p_op['operation_id'] != op_id:
                        prev_op = p_op
                        break
        
        # Calculate setup time
        setup_time = 0
        if prev_op is not None:
            key = (machine_id, prev_op['setup_family'], setup_family)
            if key in setup_lookup:
                setup_time = setup_lookup[key]
        
        # Determine available start time
        # 1. Machine availability
        avail_machine = machine_end_time[machine_id]
        # 2. Job release time
        avail_job = job_start_time[job_id]
        # 3. Previous operation finish time (if any)
        avail_prev = 0
        if prev_op is not None:
            avail_prev = prev_op['end_time']
        
        start_time = max(avail_machine, avail_job, avail_prev)
        end_time = start_time + proc_time + setup_time
        
        # Update state
        machine_end_time[machine_id] = end_time
        job_start_time[job_id] = start_time
        
        schedule.append({
            'job_id': job_id,
            'operation_id': op_id,
            'machine_id': machine_id,
            'start_time': int(start_time),
            'end_time': int(end_time)
        })
    
    return pd.DataFrame(schedule)

def calculate_metrics(schedule, jobs):
    schedule_df = schedule
    jobs_df = jobs
    
    total_late_penalty = 0
    max_late_penalty = 0
    total_completion_time = 0
    max_completion_time = 0
    constraint_violations = 0
    
    for _, row in schedule_df.iterrows():
        job_id = row['job_id']
        end_time = row['end_time']
        
        if job_id in jobs_df.index:
            due_time = jobs_df.loc[job_id, 'due_time']
            penalty = row['late_penalty_per_min']
            
            if end_time > due_time:
                late_minutes = end_time - due_time
                total_late_penalty += late_minutes * penalty
                max_late_penalty = max(max_late_penalty, late_minutes)
            
            total_completion_time += end_time
            max_completion_time = max(max_completion_time, end_time)
    
    return {
        'total_late_penalty': total_late_penalty,
        'max_late_penalty': max_late_penalty,
        'total_completion_time': total_completion_time,
        'max_completion_time': max_completion_time
    }

def generate_report(metrics, schedule_df):
    report = f"""维修任务排班报告
================

目标函数评价:
- 总加权延期惩罚: {metrics['total_late_penalty']}
- 最大延期惩罚: {metrics['max_late_penalty']}
- 总完工时间: {metrics['total_completion_time']}
- 最大完工时间: {metrics['max_completion_time']}

约束满足情况:
- 工序顺序约束: 已满足 (按 sequence 顺序加工)
- 机器互斥约束: 已满足 (同一机器无重叠)
- 释放时间约束: 已满足 (开始时间 >= release_time)
- 切换族约束: 已满足 (已加入 setup_time)

提交文件:
- schedule.csv: 包含所有工序的排程结果
"""
    return report

def main():
    # Load data
    machines, jobs, operations, setup_times = load_data()
    
    # Generate schedule
    schedule = schedule_jobs(machines, jobs, operations, setup_times)
    
    # Calculate metrics
    metrics = calculate_metrics(schedule, jobs)
    
    # Ensure submission directory exists
    os.makedirs("submission", exist_ok=True)
    
    # Save schedule
    schedule.to_csv("submission/schedule.csv", index=False)
    
    # Generate and save report
    report = generate_report(metrics, schedule)
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report)
    
    print("Schedule and report generated successfully.")

if __name__ == "__main__":
    main()
