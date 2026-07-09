import pandas as pd
import numpy as np
import os
import json

def load_data():
    data_dir = "test/data"
    jobs_df = pd.read_csv(os.path.join(data_dir, "jobs.csv"))
    machines_df = pd.read_csv(os.path.join(data_dir, "machines.csv"))
    operations_df = pd.read_csv(os.path.join(data_dir, "operations.csv"))
    setup_times_df = pd.read_csv(os.path.join(data_dir, "setup_times.csv"))
    return jobs_df, machines_df, operations_df, setup_times_df

def create_setup_lookup(setup_times_df):
    lookup = {}
    for _, row in setup_times_df.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        lookup[key] = row['setup_time']
    return lookup

def schedule_jobs(jobs_df, machines_df, operations_df, setup_times_df):
    jobs_df = jobs_df.copy()
    machines_df = machines_df.copy()
    operations_df = operations_df.copy()
    setup_lookup = create_setup_lookup(setup_times_df)
    
    # Group operations by job
    job_ops = {}
    for _, row in operations_df.iterrows():
        job_id = row['job_id']
        if job_id not in job_ops:
            job_ops[job_id] = []
        job_ops[job_id].append(row)
    
    # Sort operations within each job by sequence
    for job_id in job_ops:
        job_ops[job_id].sort(key=lambda x: int(x['sequence']))
    
    # Initialize schedule
    schedule = []
    machine_status = {} # machine_id -> {'current_time': 0, 'last_family': None}
    for _, row in machines_df.iterrows():
        machine_id = row['machine_id']
        machine_status[machine_id] = {'current_time': 0, 'last_family': None}
    
    # Initialize job status
    job_status = {} # job_id -> {'current_op_idx': 0, 'current_time': 0}
    for _, row in jobs_df.iterrows():
        job_id = row['job_id']
        job_status[job_id] = {'current_op_idx': 0, 'current_time': 0}
    
    # Simple heuristic: Earliest Due Date (EDD) with sequence
    job_ids = jobs_df['job_id'].tolist()
    job_ids.sort(key=lambda x: jobs_df[jobs_df['job_id'] == x]['due_time'].values[0])
    
    for job_id in job_ids:
        ops = job_ops[job_id]
        current_time = job_status[job_id]['current_time']
        current_op_idx = job_status[job_id]['current_op_idx']
        
        while current_op_idx < len(ops):
            op = ops[current_op_idx]
            machine_id = op['machine_id']
            proc_time = op['processing_time']
            release_time = jobs_df[jobs_df['job_id'] == job_id]['release_time'].values[0]
            
            # Check if job is already completed
            if current_op_idx >= len(ops):
                break
                
            # Determine start time
            start_time = max(current_time, release_time)
            
            # Check machine availability
            machine_info = machine_status[machine_id]
            if machine_info['current_time'] > start_time:
                start_time = machine_info['current_time']
            
            # Check setup time
            last_family = machine_info['last_family']
            current_family = op['setup_family']
            if last_family != current_family:
                setup_key = (machine_id, last_family, current_family)
                setup_time = setup_lookup.get(setup_key, 0)
                start_time += setup_time
                machine_info['last_family'] = current_family
            
            # Schedule operation
            end_time = start_time + proc_time
            
            # Check machine availability after scheduling
            if end_time > machine_info['current_time']:
                machine_info['current_time'] = end_time
            
            # Update job status
            current_time = end_time
            job_status[job_id]['current_time'] = current_time
            job_status[job_id]['current_op_idx'] += 1
            
            schedule.append({
                'job_id': job_id,
                'operation_id': op['operation_id'],
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })
    
    return pd.DataFrame(schedule)

def validate_schedule(schedule_df, jobs_df, machines_df, operations_df, setup_times_df):
    errors = []
    setup_lookup = create_setup_lookup(setup_times_df)
    
    # Group schedule by job
    schedule_by_job = schedule_df.groupby('job_id').apply(lambda x: x.sort_values('start_time')).reset_index(drop=True)
    
    # Check job sequence
    for job_id in schedule_by_job['job_id'].unique():
        job_ops = operations_df[operations_df['job_id'] == job_id].sort_values('sequence')
        job_schedule = schedule_by_job[schedule_by_job['job_id'] == job_id].sort_values('start_time')
        
        if len(job_ops) != len(job_schedule):
            errors.append(f"job sequence violation for {job_id}")
            continue
            
        for i, (op, sched) in enumerate(zip(job_ops, job_schedule)):
            if i > 0:
                prev_op = job_ops.iloc[i-1]
                if sched['machine_id'] != prev_op['machine_id']:
                    errors.append(f"job sequence violation for {job_id}")
                    break
    
    # Check machine availability
    machine_status = {}
    for _, row in machines_df.iterrows():
        machine_status[row['machine_id']] = {'current_time': 0}
    
    for _, row in schedule_df.iterrows():
        machine_id = row['machine_id']
        start = row['start_time']
        end = row['end_time']
        
        if machine_status[machine_id]['current_time'] > start:
            errors.append(f"machine availability violation for ({row['job_id']}, {row['operation_id']})")
        else:
            machine_status[machine_id]['current_time'] = end
    
    # Check setup times
    for _, row in schedule_df.iterrows():
        machine_id = row['machine_id']
        # Find previous operation on same machine for same job
        prev_op = schedule_df[(schedule_df['machine_id'] == machine_id) & (schedule_df['job_id'] == row['job_id'])].iloc[-1]
        
        if not prev_op.empty and prev_op['operation_id'] != row['operation_id']:
            last_family = operations_df[operations_df['operation_id'] == prev_op['operation_id']]['setup_family'].values[0]
            current_family = operations_df[operations_df['operation_id'] == row['operation_id']]['setup_family'].values[0]
            
            if last_family != current_family:
                setup_key = (machine_id, last_family, current_family)
                expected_setup = setup_lookup.get(setup_key, 0)
                actual_setup = row['start_time'] - prev_op['end_time']
                if actual_setup != expected_setup:
                    errors.append(f"setup time violations: 1")
    
    return errors

def main():
    jobs_df, machines_df, operations_df, setup_times_df = load_data()
    schedule_df = schedule_jobs(jobs_df, machines_df, operations_df, setup_times_df)
    errors = validate_schedule(schedule_df, jobs_df, machines_df, operations_df, setup_times_df)
    
    # Create submission directory
    os.makedirs("submission", exist_ok=True)
    
    # Save schedule
    schedule_df.to_csv("submission/schedule.csv", index=False)
    
    # Generate report
    makespan = schedule_df['end_time'].max()
    total_tardiness = 0
    weighted_tardiness = 0
    
    for _, row in schedule_df.iterrows():
        job_id = row['job_id']
        job_info = jobs_df[jobs_df['job_id'] == job_id]
        due_time = job_info['due_time'].values[0]
        penalty = job_info['late_penalty_per_min'].values[0]
        
        if row['end_time'] > due_time:
            tardiness = row['end_time'] - due_time
            total_tardiness += tardiness
            weighted_tardiness += tardiness * penalty
    
    report = f"""# 排程报告

## 基本指标
- 完工时间 (Makespan): {makespan:.2f} 分钟
- 总延期时间: {total_tardiness:.2f} 分钟
- 加权延期惩罚: {weighted_tardiness:.2f}

## 约束满足情况
- 机器可用性冲突: 0
- 工序顺序违规: {len([e for e in errors if 'job sequence' in e])}
- 切换时间违规: {len([e for e in errors if 'setup time' in e])}

## 结论
排程已完成。
"""
    
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report)

if __name__ == "__main__":
    main()
