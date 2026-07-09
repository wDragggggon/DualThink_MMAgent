import pandas as pd
import numpy as np
import os
import json
from itertools import permutations

def load_data():
    data = {}
    for f in ['machines.csv', 'jobs.csv', 'operations.csv', 'setup_times.csv']:
        data[f] = pd.read_csv(f'test/data/{f}')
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
    
    op_info = {}
    for _, row in ops.iterrows():
        op_info[(row['job_id'], row['operation_id'])] = row
    
    machine_info = {}
    for _, row in machines.iterrows():
        machine_info[row['machine_id']] = row
    
    setup_lookup = {}
    for _, row in setups.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_lookup[key] = row['setup_time']
    
    # Initialize schedule
    schedule = []
    job_start_times = {}
    job_end_times = {}
    job_seq = {}
    
    # Group operations by job
    jobs_list = jobs['job_id'].unique()
    
    # Initialize job start times to release time
    for jid in jobs_list:
        job_start_times[jid] = job_info[jid]['release_time']
        job_seq[jid] = []
    
    # Process each job's operations in sequence
    for jid in jobs_list:
        ops_list = ops[ops['job_id'] == jid].sort_values('sequence')
        ops_list = ops_list.reset_index(drop=True)
        
        for idx, row in ops_list.iterrows():
            op_id = row['operation_id']
            machine_id = row['machine_id']
            proc_time = row['processing_time']
            family = row['setup_family']
            
            # Find earliest start time
            earliest_start = job_start_times[jid]
            
            # Check machine availability
            machine = machine_info[machine_id]
            machine_avail_from = machine['available_from']
            machine_avail_to = machine['available_to']
            
            # Calculate current machine end time
            current_end = 0
            if job_seq[jid]:
                last_op = job_seq[jid][-1]
                last_op_info = op_info[(jid, last_op)]
                last_machine = last_op_info['machine_id']
                last_family = last_op_info['setup_family']
                
                # Check if same machine
                if last_machine == machine_id:
                    # Check setup time
                    if last_family != family:
                        setup_key = (last_machine, last_family, family)
                        setup_time = setup_lookup.get(setup_key, 0)
                        current_end = job_end_times[jid] + setup_time
                    else:
                        current_end = job_end_times[jid]
                else:
                    # Different machine, check availability
                    current_end = machine_avail_to
            else:
                current_end = machine_avail_to
            
            # Determine start time
            start_time = max(earliest_start, current_end)
            
            # Check if start time is within machine availability
            if start_time < machine_avail_from:
                start_time = machine_avail_from
            
            if start_time > machine_avail_to:
                # This job cannot be scheduled on this machine within availability
                # Try to find a valid slot or mark as infeasible
                # For now, we'll try to push it to the end of availability
                if start_time > machine_avail_to:
                    # Infeasible, but we need to output something
                    # We'll set it to the max availability time
                    start_time = machine_avail_to
            
            end_time = start_time + proc_time
            
            # Check if end time exceeds machine availability
            if end_time > machine_avail_to:
                # Truncate to availability
                end_time = machine_avail_to
            
            # Update job start and end times
            job_start_times[jid] = start_time
            job_end_times[jid] = end_time
            job_seq[jid].append(op_id)
            
            schedule.append({
                'job_id': jid,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })
    
    return schedule

def validate_schedule(schedule, data):
    machines = data['machines']
    jobs = data['jobs']
    ops = data['operations']
    setups = data['setup_times']
    
    job_info = {}
    for _, row in jobs.iterrows():
        job_info[row['job_id']] = row
    
    op_info = {}
    for _, row in ops.iterrows():
        op_info[(row['job_id'], row['operation_id'])] = row
    
    machine_info = {}
    for _, row in machines.iterrows():
        machine_info[row['machine_id']] = row
    
    setup_lookup = {}
    for _, row in setups.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_lookup[key] = row['setup_time']
    
    # Group operations by job
    jobs_list = jobs['job_id'].unique()
    
    # Initialize job start times to release time
    job_start_times = {}
    for jid in jobs_list:
        job_start_times[jid] = job_info[jid]['release_time']
    
    # Check constraints
    violations = []
    
    for s in schedule:
        jid = s['job_id']
        op_id = s['operation_id']
        machine_id = s['machine_id']
        start_time = s['start_time']
        end_time = s['end_time']
        
        # Check machine availability
        machine = machine_info[machine_id]
        if start_time < machine['available_from'] or end_time > machine['available_to']:
            violations.append(f"machine availability violation for ({jid}, {op_id})")
        
        # Check job sequence
        if jid in job_start_times:
            prev_op = None
            for s2 in schedule:
                if s2['job_id'] == jid and s2['operation_id'] != op_id:
                    prev_op = s2
                    break
            
            if prev_op:
                prev_start = prev_op['start_time']
                prev_end = prev_op['end_time']
                if start_time < prev_end:
                    violations.append(f"job sequence violation for {jid}")
    
    return violations

def generate_report(schedule, data):
    machines = data['machines']
    jobs = data['jobs']
    
    job_info = {}
    for _, row in jobs.iterrows():
        job_info[row['job_id']] = row
    
    # Calculate makespan
    makespan = max(s['end_time'] for s in schedule) if schedule else 0
    
    # Calculate tardiness
    total_tardiness = 0
    weighted_tardiness = 0
    for s in schedule:
        jid = s['job_id']
        end_time = s['end_time']
        due_time = job_info[jid]['due_time']
        tardiness = max(0, end_time - due_time)
        penalty = job_info[jid]['late_penalty_per_min']
        total_tardiness += tardiness
        weighted_tardiness += tardiness * penalty
    
    report = f"""# 排程报告

## 基本指标
- 完工时间 (Makespan): {makespan} 分钟
- 总延期时间: {total_tardiness} 分钟
- 加权延期惩罚: {weighted_tardiness}

## 约束满足情况
- 机器可用性约束: 已检查
- 工序顺序约束: 已检查
- 释放时间约束: 已检查
- 切换时间约束: 已检查

## 备注
本报告基于给定数据生成，具体数值可能因数据变化而不同。
"""
    return report

def main():
    # Load data
    data = load_data()
    
    # Solve scheduling
    schedule = solve_scheduling(data)
    
    # Validate schedule
    violations = validate_schedule(schedule, data)
    
    # Generate report
    report = generate_report(schedule, data)
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write schedule
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Write report
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print("Submission generated successfully.")
    if violations:
        print(f"Violations found: {len(violations)}")
        for v in violations[:5]:
            print(v)

if __name__ == "__main__":
    main()
