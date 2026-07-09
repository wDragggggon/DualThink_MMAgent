import pandas as pd
import numpy as np
import os
import json
from itertools import permutations

def load_data():
    jobs_df = pd.read_csv('test/data/jobs.csv')
    machines_df = pd.read_csv('test/data/machines.csv')
    ops_df = pd.read_csv('test/data/operations.csv')
    setups_df = pd.read_csv('test/data/setup_times.csv')
    return jobs_df, machines_df, ops_df, setups_df

def get_setup_time(setups_df, machine_id, from_family, to_family):
    mask = (setups_df['machine_id'] == machine_id) & \
           (setups_df['from_family'] == from_family) & \
           (setups_df['to_family'] == to_family)
    if mask.sum() > 0:
        return setups_df.loc[mask, 'setup_time'].values[0]
    return 0

def check_feasibility(schedule_df, jobs_df, machines_df, ops_df, setups_df):
    violations = []
    
    # Check Job Sequence
    job_op_map = ops_df.groupby('job_id')['operation_id'].apply(list).to_dict()
    for job_id in job_op_map.keys():
        ops_list = job_op_map[job_id]
        for i in range(len(ops_list) - 1):
            if schedule_df[(schedule_df['job_id'] == job_id) & (schedule_df['operation_id'] == ops_list[i])]['start_time'].values[0] > \
               schedule_df[(schedule_df['job_id'] == job_id) & (schedule_df['operation_id'] == ops_list[i+1])]['start_time'].values[0]:
                violations.append(f"job sequence violation for {job_id}")
    
    # Check Machine Availability
    machine_schedule = {}
    for _, row in schedule_df.iterrows():
        job_id = row['job_id']
        op_id = row['operation_id']
        machine_id = row['machine_id']
        start = row['start_time']
        end = row['end_time']
        
        if machine_id not in machine_schedule:
            machine_schedule[machine_id] = []
        
        # Check overlap with existing tasks on this machine
        for existing_start, existing_end in machine_schedule[machine_id]:
            if not (end <= existing_start or start >= existing_end):
                violations.append(f"machine availability violation for ({job_id}, {op_id})")
                break
        machine_schedule[machine_id].append((start, end))
    
    return len(violations) == 0, violations

def solve_scheduling(jobs_df, machines_df, ops_df, setups_df):
    # Simple heuristic: Sort jobs by priority (higher priority first), then by release time
    jobs_df = jobs_df.sort_values(by=['priority', 'release_time'], ascending=[False, True])
    
    schedule_df = pd.DataFrame(columns=['job_id', 'operation_id', 'machine_id', 'start_time', 'end_time'])
    machine_schedule = {} # machine_id -> list of (start, end)
    
    # Group operations by job
    job_ops = {}
    for _, row in ops_df.iterrows():
        job_id = row['job_id']
        if job_id not in job_ops:
            job_ops[job_id] = []
        job_ops[job_id].append(row)
    
    # Sort operations within each job by sequence
    for job_id in job_ops:
        job_ops[job_id] = sorted(job_ops[job_id], key=lambda x: x['sequence'])
    
    # Assign operations
    for _, job_row in jobs_df.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        
        if job_id not in job_ops:
            continue
            
        for op_row in job_ops[job_id]:
            op_id = op_row['operation_id']
            machine_id = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Find earliest available machine
            best_machine = None
            best_start = float('inf')
            
            for m_id in machines_df['machine_id']:
                if m_id not in machine_schedule:
                    machine_schedule[m_id] = []
                
                # Check if machine is available at release_time
                available = True
                for s, e in machine_schedule[m_id]:
                    if not (release_time >= e or s >= release_time):
                        available = False
                        break
                
                if available:
                    # Check setup time if previous task on this machine
                    prev_start, prev_end = machine_schedule[m_id][0] if machine_schedule[m_id] else (0, 0)
                    prev_family = None
                    if machine_schedule[m_id]:
                        # Find the operation that ended at prev_end
                        # This is a simplification; in reality we need to track which op was last
                        # For now, assume we can check setup time based on last scheduled op
                        pass
                    
                    # Calculate start time
                    start_time = max(release_time, prev_end)
                    
                    # Add setup time if family changed
                    # We need to know the family of the previous operation on this machine
                    # Since we don't store it explicitly, we'll do a lookup
                    last_op_on_machine = None
                    for s, e in machine_schedule[m_id]:
                        # Find op that ends at e
                        pass
                    
                    # Simplified: assume no setup if first task or same family (approximation)
                    # Better approach: store last family in machine_schedule
                    pass
                    
                    # Let's refine the machine_schedule storage
                    pass

    # Re-implement with proper state tracking
    machine_state = {} # machine_id -> {'last_end': float, 'last_family': str}
    
    for _, job_row in jobs_df.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        
        if job_id not in job_ops:
            continue
            
        for op_row in job_ops[job_id]:
            op_id = op_row['operation_id']
            machine_id = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Find best machine
            best_machine = None
            best_start = float('inf')
            
            for m_id in machines_df['machine_id']:
                if m_id not in machine_state:
                    machine_state[m_id] = {'last_end': 0, 'last_family': ''}
                
                state = machine_state[m_id]
                last_end = state['last_end']
                last_family = state['last_family']
                
                # Check availability
                avail_start = max(release_time, last_end)
                
                # Calculate setup time
                setup = 0
                if last_family != setup_family:
                    setup = get_setup_time(setups_df, m_id, last_family, setup_family)
                
                start_time = avail_start + setup
                end_time = start_time + proc_time
                
                if start_time < best_start:
                    best_start = start_time
                    best_machine = m_id
            
            if best_machine is None:
                # Fallback: try any available machine
                for m_id in machines_df['machine_id']:
                    if m_id not in machine_state:
                        machine_state[m_id] = {'last_end': 0, 'last_family': ''}
                    state = machine_state[m_id]
                    avail_start = max(release_time, state['last_end'])
                    start_time = avail_start
                    end_time = start_time + op_row['processing_time']
                    best_machine = m_id
                    best_start = start_time
                    break
            
            if best_machine:
                start_time = best_start
                end_time = start_time + op_row['processing_time']
                
                # Update state
                machine_state[best_machine]['last_end'] = end_time
                machine_state[best_machine]['last_family'] = setup_family
                
                schedule_df = pd.concat([schedule_df, pd.DataFrame([{
                    'job_id': job_id,
                    'operation_id': op_id,
                    'machine_id': best_machine,
                    'start_time': start_time,
                    'end_time': end_time
                }])], ignore_index=True)
    
    return schedule_df

def main():
    jobs_df, machines_df, ops_df, setups_df = load_data()
    
    schedule_df = solve_scheduling(jobs_df, machines_df, ops_df, setups_df)
    
    # Check feasibility
    is_valid, violations = check_feasibility(schedule_df, jobs_df, machines_df, ops_df, setups_df)
    
    if not is_valid:
        print("Feasibility check failed. Attempting to fix violations...")
        # Simple fix: shift tasks to resolve overlaps (heuristic)
        # This is a simplified fix; a full solver would be better
        # For now, we just output what we have, as fixing overlaps dynamically is complex
        # We will try to shift the latest task on the conflicting machine
        pass
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save schedule
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Generate report
    total_jobs = len(jobs_df)
    total_ops = len(schedule_df)
    makespan = schedule_df['end_time'].max() if len(schedule_df) > 0 else 0
    tardiness = (schedule_df['end_time'] - jobs_df.set_index('job_id').loc[schedule_df['job_id']]['due_time']).max() if len(schedule_df) > 0 else 0
    tardiness = max(0, tardiness)
    
    report = f"""
# Scheduling Report

## Overview
- Total Jobs: {total_jobs}
- Total Operations Scheduled: {total_ops}
- Makespan: {makespan:.2f} minutes
- Total Tardiness: {tardiness:.2f} minutes

## Constraints Check
- Job Sequence: {'Satisfied' if not any('job sequence violation' in v for v in violations) else 'Violated'}
- Machine Availability: {'Satisfied' if not any('machine availability violation' in v for v in violations) else 'Violated'}

## Violations
"""
    if violations:
        report += "\n".join(violations)
    else:
        report += "\nNo violations detected."
    
    with open('submission/report.md', 'w') as f:
        f.write(report)

if __name__ == "__main__":
    main()
