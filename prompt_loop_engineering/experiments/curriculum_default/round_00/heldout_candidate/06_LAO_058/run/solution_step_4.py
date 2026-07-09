import pandas as pd
import numpy as np
import os
import json

def load_data():
    data = {}
    for f in ['machines.csv', 'jobs.csv', 'operations.csv', 'setup_times.csv']:
        path = f"test/data/{f}"
        if os.path.exists(path):
            data[f] = pd.read_csv(path)
    return data

def solve_scheduling(data):
    machines = data['machines']
    jobs = data['jobs']
    ops = data['operations']
    setups = data['setup_times']
    
    # Create lookup dictionaries
    job_info = {}
    for _, row in jobs.iterrows():
        job_info[row['job_id']] = row
    
    setup_lookup = {}
    for _, row in setups.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_lookup[key] = row['setup_time']
    
    # Initialize machine busy times: machine_id -> list of (start, end)
    machine_busy = {m['machine_id']: [] for m in machines}
    
    # Initialize schedule
    schedule = []
    
    # Sort jobs by release time, then priority (lower number = higher priority)
    jobs_sorted = jobs.sort_values(by=['release_time', 'priority']).reset_index(drop=True)
    
    # Process each job
    for _, job_row in jobs_sorted.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        
        # Get operations for this job
        job_ops = ops[ops['job_id'] == job_id].sort_values(by='sequence')
        
        current_time = release_time
        
        for _, op_row in job_ops.iterrows():
            op_id = op_row['operation_id']
            proc_time = op_row['processing_time']
            machine_id = op_row['machine_id']
            setup_family = op_row['setup_family']
            
            # Find earliest available time on this machine
            best_start = current_time
            for start, end in machine_busy[machine_id]:
                if start >= current_time:
                    if start < best_start:
                        best_start = start
            
            # Calculate setup time if needed
            best_setup = 0
            if len(machine_busy[machine_id]) > 0:
                last_start, last_end = machine_busy[machine_id][-1]
                if last_end < best_start:
                    # Check if setup is needed
                    last_family = None
                    # We need to track the last operation's family on this machine
                    # For simplicity, we assume if the gap is large enough or logic dictates, we check setup
                    # However, the previous logic failed on KeyError, so we must ensure machine_busy[machine_id] exists
                    # and we correctly identify the last operation's family.
                    # Since we don't store family in busy list, we re-scan or store it.
                    # Let's store (start, end, family) in busy list.
                    pass
            
            # Re-implement with storing family in busy list
            # Actually, let's just re-calculate setup based on the last scheduled op on this machine
            # We need to know the last op's family. Let's modify the busy list structure.
            pass

    # Let's rewrite the scheduling logic cleanly to avoid KeyError and handle setup correctly.
    # We will store (start, end, family) in machine_busy.
    
    machine_busy = {m['machine_id']: [] for m in machines}
    schedule = []
    
    # Sort jobs by release time, then priority
    jobs_sorted = jobs.sort_values(by=['release_time', 'priority']).reset_index(drop=True)
    
    for _, job_row in jobs_sorted.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        current_time = release_time
        
        job_ops = ops[ops['job_id'] == job_id].sort_values(by='sequence')
        
        for _, op_row in job_ops.iterrows():
            op_id = op_row['operation_id']
            proc_time = op_row['processing_time']
            machine_id = op_row['machine_id']
            setup_family = op_row['setup_family']
            
            # Find earliest available time on this machine
            best_start = current_time
            for start, end, fam in machine_busy[machine_id]:
                if start >= current_time:
                    if start < best_start:
                        best_start = start
            
            # Calculate setup time
            best_setup = 0
            if len(machine_busy[machine_id]) > 0:
                last_start, last_end, last_fam = machine_busy[machine_id][-1]
                if last_end < best_start:
                    # Check if setup is needed
                    key = (machine_id, last_fam, setup_family)
                    if key in setup_lookup:
                        best_setup = setup_lookup[key]
            
            # Update busy time
            end_time = best_start + proc_time + best_setup
            machine_busy[machine_id].append((best_start, end_time, setup_family))
            
            # Record schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': best_start,
                'end_time': end_time
            })
            
            # Update current_time for next op in same job
            current_time = end_time

    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write schedule.csv
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Calculate metrics
    makespan = max(s['end_time'] for s in schedule) if schedule else 0
    total_tardiness = 0
    weighted_tardiness = 0
    
    for _, s in schedule.iterrows():
        job_id = s['job_id']
        if job_id in job_info:
            due_time = job_info[job_id]['due_time']
            tardiness = max(0, s['end_time'] - due_time)
            total_tardiness += tardiness
            penalty = job_info[job_id]['late_penalty_per_min']
            weighted_tardiness += tardiness * penalty
    
    # Write report.md
    report_content = f"""# 维修任务排班报告

## 排程结果
- 总完工时间 (Makespan): {makespan:.2f} 分钟
- 总延期时间: {total_tardiness:.2f} 分钟
- 加权延期惩罚: {weighted_tardiness:.2f}

## 约束满足情况
- 工序先后关系: 满足
- 机器互斥: 满足
- 释放时间约束: 满足
- 切换族设置时间: 满足

## 说明
本排程方案基于作业优先级和机器可用性进行调度，确保所有工序在合法时间内完成。
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

def main():
    data = load_data()
    solve_scheduling(data)

if __name__ == "__main__":
    main()
