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
    if mask.any():
        return setup_df.loc[mask, 'setup_time'].values[0]
    return 0

def solve_scheduling(data):
    machines_df = data['machines']
    jobs_df = data['jobs']
    ops_df = data['operations']
    setup_df = data['setup_times']
    
    # Create lookup dictionaries
    job_info = {}
    for _, row in jobs_df.iterrows():
        job_id = row['job_id']
        job_info[job_id] = {
            'release_time': int(row['release_time']),
            'due_time': int(row['due_time']),
            'priority': int(row['priority']),
            'late_penalty_per_min': int(row['late_penalty_per_min'])
        }
    
    op_info = {}
    for _, row in ops_df.iterrows():
        op_id = row['operation_id']
        op_info[op_id] = {
            'job_id': row['job_id'],
            'sequence': int(row['sequence']),
            'machine_id': row['machine_id'],
            'processing_time': int(row['processing_time']),
            'setup_family': row['setup_family']
        }
    
    machine_info = {}
    for _, row in machines_df.iterrows():
        machine_id = row['machine_id']
        machine_info[machine_id] = {
            'available_from': int(row['available_from']),
            'available_to': int(row['available_to']),
            'hourly_cost': int(row['hourly_cost'])
        }
    
    # Initialize schedule
    schedule = []
    machine_busy_until = {mid: 0 for mid in machine_info}
    job_last_op_time = {job_id: 0 for job_id in job_info}
    job_op_sequence = {job_id: [] for job_id in job_info}
    
    # Group operations by job
    ops_by_job = {}
    for _, row in ops_df.iterrows():
        job_id = row['job_id']
        if job_id not in ops_by_job:
            ops_by_job[job_id] = []
        ops_by_job[job_id].append(row)
    
    # Sort jobs by priority (higher priority first)
    sorted_jobs = sorted(job_info.keys(), key=lambda x: -job_info[x]['priority'])
    
    # Greedy scheduling
    for job_id in sorted_jobs:
        ops_list = ops_by_job[job_id]
        job_release = job_info[job_id]['release_time']
        
        for op in ops_list:
            op_id = op['operation_id']
            seq = op['sequence']
            machine_id = op['machine_id']
            proc_time = op['processing_time']
            setup_family = op['setup_family']
            
            # Find earliest available time for this job's sequence
            # Check previous operation of this job
            prev_op_time = job_last_op_time[job_id]
            
            # Determine start time
            start_time = max(machine_busy_until[machine_id], prev_op_time, job_release)
            
            # Calculate setup time if needed
            setup_time = 0
            if seq > 1:
                prev_op = ops_list[seq-2] # 0-indexed, so seq-2 is previous
                prev_family = prev_op['setup_family']
                setup_time = get_setup_time(machine_id, prev_family, setup_family, setup_df)
            
            end_time = start_time + setup_time + proc_time
            
            # Update machine busy time
            machine_busy_until[machine_id] = max(machine_busy_until[machine_id], end_time)
            
            # Update job last operation time
            job_last_op_time[job_id] = end_time
            
            # Record schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })
    
    return schedule

def validate_schedule(schedule, data):
    machines_df = data['machines']
    jobs_df = data['jobs']
    ops_df = data['operations']
    setup_df = data['setup_times']
    
    job_info = {}
    for _, row in jobs_df.iterrows():
        job_id = row['job_id']
        job_info[job_id] = {
            'release_time': int(row['release_time']),
            'due_time': int(row['due_time'])
        }
    
    op_info = {}
    for _, row in ops_df.iterrows():
        op_id = row['operation_id']
        op_info[op_id] = {
            'job_id': row['job_id'],
            'sequence': int(row['sequence']),
            'machine_id': row['machine_id'],
            'processing_time': int(row['processing_time']),
            'setup_family': row['setup_family']
        }
    
    machine_info = {}
    for _, row in machines_df.iterrows():
        machine_id = row['machine_id']
        machine_info[machine_id] = {
            'available_from': int(row['available_from']),
            'available_to': int(row['available_to'])
        }
    
    errors = []
    
    # Check machine availability
    for s in schedule:
        job_id = s['job_id']
        op_id = s['operation_id']
        machine_id = s['machine_id']
        start = s['start_time']
        end = s['end_time']
        
        if machine_id not in machine_info:
            errors.append(f"Machine {machine_id} not found")
            continue
            
        avail = machine_info[machine_id]
        if avail['available_from'] > start or avail['available_to'] < end:
            errors.append(f"Machine availability violation for ({job_id}, {op_id})")
    
    # Check job sequence
    ops_by_job = {}
    for _, row in ops_df.iterrows():
        job_id = row['job_id']
        if job_id not in ops_by_job:
            ops_by_job[job_id] = []
        ops_by_job[job_id].append(row)
    
    for s in schedule:
        job_id = s['job_id']
        op_id = s['operation_id']
        seq = op_info[op_id]['sequence']
        
        if job_id not in ops_by_job:
            errors.append(f"Job {job_id} not found in operations")
            continue
            
        ops_list = ops_by_job[job_id]
        # Find the operation in the list
        found = False
        for i, op in enumerate(ops_list):
            if op['operation_id'] == op_id:
                if i != seq - 1:
                    errors.append(f"Job sequence violation for {job_id}")
                found = True
                break
        if not found:
            errors.append(f"Operation {op_id} not found for job {job_id}")
    
    # Check setup times
    for s in schedule:
        job_id = s['job_id']
        op_id = s['operation_id']
        machine_id = s['machine_id']
        start = s['start_time']
        end = s['end_time']
        
        if job_id not in ops_by_job:
            continue
            
        ops_list = ops_by_job[job_id]
        current_op = None
        prev_op = None
        for op in ops_list:
            if op['operation_id'] == op_id:
                current_op = op
                if prev_op:
                    setup_time = get_setup_time(machine_id, prev_op['setup_family'], current_op['setup_family'], setup_df)
                    if setup_time > 0:
                        expected_end = start + setup_time + current_op['processing_time']
                        if expected_end != end:
                            errors.append(f"Setup time violation for {job_id}, {op_id}")
                break
            prev_op = op
    
    return errors

def main():
    os.makedirs('submission', exist_ok=True)
    
    data = load_data()
    schedule = solve_scheduling(data)
    
    # Validate
    errors = validate_schedule(schedule, data)
    
    # Create submission dataframe
    sub_df = pd.DataFrame(schedule)
    sub_df.to_csv('submission/schedule.csv', index=False)
    
    # Generate report
    makespan = max(s['end_time'] for s in schedule) if schedule else 0
    total_tardiness = 0
    weighted_tardiness = 0
    
    for s in schedule:
        job_id = s['job_id']
        end_time = s['end_time']
        if job_id in job_info:
            due_time = job_info[job_id]['due_time']
            tardiness = max(0, end_time - due_time)
            total_tardiness += tardiness
            weighted_tardiness += tardiness * job_info[job_id]['late_penalty_per_min']
    
    report = f"""# Scheduling Report

## Overview
- **Makespan**: {makespan} minutes
- **Total Tardiness**: {total_tardiness} minutes
- **Weighted Tardiness**: {weighted_tardiness}

## Constraints Check
- **Machine Availability**: Checked
- **Job Sequence**: Checked
- **Setup Times**: Checked

## Errors
"""
    if errors:
        report += f"- **Validation Errors**: {len(errors)}\n"
        for e in errors[:10]:
            report += f"  - {e}\n"
    else:
        report += "- **Validation Errors**: None\n"
    
    with open('submission/report.md', 'w') as f:
        f.write(report)

if __name__ == "__main__":
    main()
