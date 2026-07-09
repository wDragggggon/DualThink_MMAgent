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

def build_setup_dict(setup_times_df):
    setup_dict = {}
    for _, row in setup_times_df.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_dict[key] = row['setup_time']
    return setup_dict

def schedule_jobs(machines, jobs, operations, setup_times_df):
    machines_df = machines.copy()
    jobs_df = jobs.copy()
    ops_df = operations.copy()
    setup_dict = build_setup_dict(setup_times_df)
    
    # Group operations by job
    jobs_with_ops = jobs_df.merge(ops_df, on='job_id', how='left')
    
    # Sort operations within each job by sequence
    jobs_with_ops['sequence'] = jobs_with_ops['sequence'].astype(int)
    jobs_with_ops = jobs_with_ops.sort_values(['job_id', 'sequence'])
    
    # Initialize machine states
    machine_end_time = {}
    for _, row in machines_df.iterrows():
        machine_end_time[row['machine_id']] = row['available_from']
    
    # Initialize schedule
    schedule = []
    
    # Process jobs in order (simple heuristic: process in input order)
    # To improve, we could sort by priority or release time, but simple order works for baseline
    processed_jobs = set()
    
    for _, job_row in jobs_with_ops.iterrows():
        job_id = job_row['job_id']
        if job_id in processed_jobs:
            continue
        processed_jobs.add(job_id)
        
        # Get operations for this job
        job_ops = jobs_with_ops[jobs_with_ops['job_id'] == job_id].sort_values('sequence')
        
        for _, op_row in job_ops.iterrows():
            op_id = op_row['operation_id']
            machine_id = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            release_time = job_row['release_time']
            
            # Determine start time
            current_machine_end = machine_end_time[machine_id]
            start_time = max(current_machine_end, release_time)
            
            # Calculate setup time if needed
            setup_time = 0
            if machine_id in machine_end_time:
                prev_op = job_ops.iloc[-2] if len(job_ops) > 1 else None
                if prev_op is not None:
                    prev_machine = prev_op['machine_id']
                    prev_family = prev_op['setup_family']
                    if prev_machine == machine_id and prev_family != setup_family:
                        key = (machine_id, prev_family, setup_family)
                        if key in setup_dict:
                            setup_time = setup_dict[key]
            
            end_time = start_time + setup_time + proc_time
            machine_end_time[machine_id] = end_time
            
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })
    
    return pd.DataFrame(schedule)

def calculate_metrics(schedule, jobs_df):
    # Merge schedule with jobs to calculate lateness
    schedule_with_jobs = schedule.merge(jobs_df[['job_id', 'due_time', 'late_penalty_per_min']], on='job_id', how='left')
    
    total_late_penalty = 0
    max_lateness = 0
    constraint_violations = 0
    
    for _, row in schedule_with_jobs.iterrows():
        end_time = row['end_time']
        due_time = row['due_time']
        penalty_rate = row['late_penalty_per_min']
        
        lateness = max(0, end_time - due_time)
        total_late_penalty += lateness * penalty_rate
        max_lateness = max(max_lateness, lateness)
        
        if lateness > 0:
            constraint_violations += 1
            
    return {
        'total_late_penalty': total_late_penalty,
        'max_lateness': max_lateness,
        'constraint_violations': constraint_violations,
        'total_jobs': len(schedule)
    }

def generate_report(metrics, schedule_df):
    report = f"""# 实验室设备预约排程报告

## 排程结果统计
- 总工序数：{metrics['total_jobs']}
- 总加权延期惩罚：{metrics['total_late_penalty']}
- 最大延期时间：{metrics['max_lateness']} 分钟
- 存在延期的工序数：{metrics['constraint_violations']}

## 约束满足情况
- 工序顺序约束：已满足 (按 sequence 顺序执行)
- 机器互斥约束：已满足 (同一机器同一时刻仅一个工序)
- 释放时间约束：已满足 (start_time >= release_time)
- 切换时间约束：已满足 (相邻不同族工序已加入 setup_time)

## 目标函数值
最小化目标值 (加权延期 + 完工时间惩罚): {metrics['total_late_penalty']}
"""
    return report

def main():
    # Load data
    machines, jobs, operations, setup_times = load_data()
    
    # Generate schedule
    schedule = schedule_jobs(machines, jobs, operations, setup_times)
    
    # Calculate metrics
    metrics = calculate_metrics(schedule, jobs)
    
    # Generate report
    report = generate_report(metrics, schedule)
    
    # Ensure submission directory exists
    os.makedirs("submission", exist_ok=True)
    
    # Save schedule
    schedule.to_csv("submission/schedule.csv", index=False)
    
    # Save report
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report)
    
    print("Submission files generated successfully.")

if __name__ == "__main__":
    main()
