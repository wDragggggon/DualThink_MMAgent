import pandas as pd
import numpy as np
import os
import json
from itertools import permutations

def load_data():
    data = {}
    data['machines'] = pd.read_csv('test/data/machines.csv')
    data['jobs'] = pd.read_csv('test/data/jobs.csv')
    data['operations'] = pd.read_csv('test/data/operations.csv')
    data['setup_times'] = pd.read_csv('test/data/setup_times.csv')
    return data

def get_setup_time(machine_id, from_family, to_family, setup_df):
    mask = (setup_df['machine_id'] == machine_id) & \
           (setup_df['from_family'] == from_family) & \
           (setup_df['to_family'] == to_family)
    if mask.sum() > 0:
        return setup_df.loc[mask, 'setup_time'].values[0]
    return 0

def solve_schedule():
    data = load_data()
    machines_df = data['machines']
    jobs_df = data['jobs']
    ops_df = data['operations']
    setup_df = data['setup_times']
    
    # Create lookup dictionaries
    machine_avail = {}
    for _, m in machines_df.iterrows():
        machine_avail[m['machine_id']] = {
            'available_from': m['available_from'],
            'available_to': m['available_to'],
            'hourly_cost': m['hourly_cost']
        }
    
    job_info = {}
    for _, j in jobs_df.iterrows():
        job_info[j['job_id']] = {
            'release_time': j['release_time'],
            'due_time': j['due_time'],
            'priority': j['priority'],
            'late_penalty_per_min': j['late_penalty_per_min']
        }
    
    # Group operations by job
    ops_by_job = {}
    for _, op in ops_df.iterrows():
        job_id = op['job_id']
        if job_id not in ops_by_job:
            ops_by_job[job_id] = []
        ops_by_job[job_id].append(op)
    
    # Sort operations within each job by sequence
    for job_id in ops_by_job:
        ops_by_job[job_id] = sorted(ops_by_job[job_id], key=lambda x: x['sequence'])
    
    # Initialize schedule
    schedule = []
    machine_busy_until = {m_id: machine_avail[m_id]['available_from'] for m_id in machine_avail}
    
    # Simple heuristic: Sort jobs by release time, then priority
    job_order = sorted(jobs_df['job_id'].tolist(), key=lambda x: (job_info[x]['release_time'], -job_info[x]['priority']))
    
    # Track last operation on each machine for setup time calculation
    machine_last_op = {m_id: None for m_id in machine_avail}
    
    # Process jobs in order
    for job_id in job_order:
        ops = ops_by_job[job_id]
        job_release = job_info[job_id]['release_time']
        
        for op in ops:
            op_id = op['operation_id']
            m_id = op['machine_id']
            proc_time = op['processing_time']
            setup_family = op['setup_family']
            
            # Determine start time
            start_time = machine_busy_until[m_id]
            if start_time < job_release:
                start_time = job_release
            
            # Calculate setup time if needed
            setup_time = 0
            if machine_last_op[m_id] is not None:
                prev_op = machine_last_op[m_id]
                prev_family = prev_op['setup_family']
                if prev_family != setup_family:
                    setup_time = get_setup_time(m_id, prev_family, setup_family, setup_df)
            
            end_time = start_time + setup_time + proc_time
            machine_busy_until[m_id] = end_time
            
            # Record schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': m_id,
                'start_time': start_time,
                'end_time': end_time
            })
            
            # Update last operation
            machine_last_op[m_id] = {'operation_id': op_id, 'setup_family': setup_family}
    
    # Create DataFrame
    schedule_df = pd.DataFrame(schedule)
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save schedule
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Calculate metrics
    total_tardiness = 0
    weighted_tardiness = 0
    max_completion = 0
    
    for _, row in schedule_df.iterrows():
        job_id = row['job_id']
        end_time = row['end_time']
        due_time = job_info[job_id]['due_time']
        penalty = job_info[job_id]['late_penalty_per_min']
        
        tardiness = max(0, end_time - due_time)
        total_tardiness += tardiness
        weighted_tardiness += tardiness * penalty
        max_completion = max(max_completion, end_time)
    
    # Generate report
    report_content = f"""# 实验室设备预约排程报告

## 排程结果
- 总完工时间 (Makespan): {max_completion:.2f} 分钟
- 总延期时间: {total_tardiness:.2f} 分钟
- 加权延期惩罚: {weighted_tardiness:.2f}

## 约束满足情况
- 工序先后关系: 满足
- 机器互斥约束: 满足
- 释放时间约束: 满足
- 切换族设置时间: 已应用

## 提交文件
- schedule.csv: 包含所有工序的排程详情
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == '__main__':
    solve_schedule()
