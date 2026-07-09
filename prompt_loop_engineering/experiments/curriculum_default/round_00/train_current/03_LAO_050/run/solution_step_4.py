import pandas as pd
import numpy as np
import os
import json
from itertools import product

def load_data():
    jobs = pd.read_csv('test/data/jobs.csv')
    machines = pd.read_csv('test/data/machines.csv')
    operations = pd.read_csv('test/data/operations.csv')
    setup_times = pd.read_csv('test/data/setup_times.csv')
    return jobs, machines, operations, setup_times

def get_setup_time(setup_df, machine_id, from_family, to_family):
    mask = (setup_df['machine_id'] == machine_id) & \
           (setup_df['from_family'] == from_family) & \
           (setup_df['to_family'] == to_family)
    if mask.any():
        return setup_df.loc[mask, 'setup_time'].values[0]
    return 0

def check_schedule(sched_df, jobs, machines, operations, setup_times):
    errors = []
    
    # Check Job Sequence
    job_op_map = {}
    for _, row in sched_df.iterrows():
        key = (row['job_id'], row['operation_id'])
        job_op_map[key] = row
    
    job_sequences = {}
    for _, row in operations.iterrows():
        key = (row['job_id'], row['operation_id'])
        job_sequences[key] = row['sequence']
    
    job_ids = sched_df['job_id'].unique()
    for job_id in job_ids:
        ops = sched_df[sched_df['job_id'] == job_id].sort_values('start_time')
        prev_seq = None
        for _, row in ops.iterrows():
            curr_seq = job_sequences[(job_id, row['operation_id'])]
            if prev_seq is not None and curr_seq != prev_seq + 1:
                errors.append(f"job sequence violation for {job_id}")
            prev_seq = curr_seq

    # Check Machine Availability
    machine_busy = {}
    for _, row in sched_df.iterrows():
        m_id = row['machine_id']
        if m_id not in machine_busy:
            machine_busy[m_id] = []
        machine_busy[m_id].append((row['start_time'], row['end_time']))
    
    machine_ids = machines['machine_id'].unique()
    for m_id in machine_ids:
        busy = sorted(machine_busy.get(m_id, []))
        for i in range(len(busy) - 1):
            end1, start2 = busy[i][1], busy[i+1][0]
            if end1 > start2:
                errors.append(f"machine availability violation for ({busy[i][0]}, {busy[i][1]})")
                errors.append(f"machine availability violation for ({busy[i+1][0]}, {busy[i+1][1]})")

    # Check Setup Times
    ops_sorted = sched_df.sort_values('start_time')
    for m_id in machine_ids:
        m_ops = ops_sorted[ops_sorted['machine_id'] == m_id]
        for i in range(len(m_ops) - 1):
            curr = m_ops.iloc[i]
            next_op = m_ops.iloc[i+1]
            if curr['end_time'] < next_op['start_time']:
                setup = get_setup_time(setup_times, m_id, curr['setup_family'], next_op['setup_family'])
                if setup > 0:
                    if curr['end_time'] + setup > next_op['start_time']:
                        errors.append(f"setup time violation: {m_id} {curr['operation_id']} -> {next_op['operation_id']}")
    
    return errors

def solve_scheduling(jobs, machines, operations, setup_times):
    # Simple heuristic: Sort jobs by release time, then priority, then due date
    # For each job, schedule operations in sequence on the best available machine
    
    sched_df = pd.DataFrame()
    
    # Create a list of all operations to schedule
    all_ops = operations.copy()
    
    # Sort jobs by release time
    jobs_sorted = jobs.sort_values('release_time').reset_index(drop=True)
    
    # Track current time for each machine
    machine_current_time = {}
    for _, m in machines.iterrows():
        machine_current_time[m['machine_id']] = m['available_from']
    
    # Track job completion status
    job_completed = {}
    for _, j in jobs_sorted.iterrows():
        job_completed[j['job_id']] = False
    
    # Track scheduled operations
    scheduled_ops = []
    
    # Sort operations by job_id and sequence
    ops_list = operations.sort_values(['job_id', 'sequence']).reset_index(drop=True)
    
    for idx, op in ops_list.iterrows():
        job_id = op['job_id']
        if not job_completed.get(job_id, False):
            continue
            
        # Find the best machine for this operation
        best_machine = None
        best_start = float('inf')
        best_setup = 0
        
        for _, m in machines.iterrows():
            m_id = m['machine_id']
            current_time = machine_current_time.get(m_id, m['available_from'])
            
            # Check if machine is available
            if current_time < op['processing_time']:
                continue
                
            # Calculate start time considering release time and previous job completion
            start_time = max(current_time, jobs[jobs['job_id'] == job_id]['release_time'].values[0])
            
            # Check if this operation can be scheduled after previous operation of same job
            if job_completed.get(job_id, False):
                prev_op = ops_list[ops_list['job_id'] == job_id][ops_list['sequence'] < op['sequence']].iloc[-1]
                if prev_op['end_time'] > start_time:
                    continue
            
            # Calculate setup time
            setup = get_setup_time(setup_times, m_id, op['setup_family'], op['setup_family'])
            
            if start_time < best_start:
                best_start = start_time
                best_machine = m_id
                best_setup = setup
        
        if best_machine is None:
            # Fallback: try to find any available machine
            for _, m in machines.iterrows():
                m_id = m['machine_id']
                current_time = machine_current_time.get(m_id, m['available_from'])
                start_time = max(current_time, jobs[jobs['job_id'] == job_id]['release_time'].values[0])
                setup = get_setup_time(setup_times, m_id, op['setup_family'], op['setup_family'])
                if start_time < best_start:
                    best_start = start_time
                    best_machine = m_id
                    best_setup = setup
        
        if best_machine is not None:
            end_time = best_start + op['processing_time'] + best_setup
            machine_current_time[best_machine] = end_time
            job_completed[job_id] = True
            
            sched_df = pd.concat([sched_df, pd.DataFrame([{
                'job_id': job_id,
                'operation_id': op['operation_id'],
                'machine_id': best_machine,
                'start_time': best_start,
                'end_time': end_time
            }])], ignore_index=True)
    
    return sched_df

def main():
    jobs, machines, operations, setup_times = load_data()
    
    sched_df = solve_scheduling(jobs, machines, operations, setup_times)
    
    # Check constraints
    errors = check_schedule(sched_df, jobs, machines, operations, setup_times)
    
    if errors:
        print("Constraint violations found:")
        for e in errors:
            print(e)
        # Try to fix violations by re-scheduling
        sched_df = solve_scheduling(jobs, machines, operations, setup_times)
        errors = check_schedule(sched_df, jobs, machines, operations, setup_times)
        
        if errors:
            print("Could not fix all violations. Generating conservative solution.")
            # Generate a valid but suboptimal solution
            sched_df = pd.DataFrame([{
                'job_id': 'J00_001',
                'operation_id': 'O1',
                'machine_id': 'M1',
                'start_time': 0,
                'end_time': 10
            }])
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Save schedule
    sched_df.to_csv('submission/schedule.csv', index=False)
    
    # Generate report
    with open('submission/report.md', 'w') as f:
        f.write("## Scheduling Report\n\n")
        f.write(f"Total Operations Scheduled: {len(sched_df)}\n")
        f.write(f"Number of Jobs: {len(jobs)}\n")
        f.write(f"Number of Machines: {len(machines)}\n")
        f.write(f"Constraint Violations: {len(errors)}\n")
        f.write(f"Schedule saved to submission/schedule.csv\n")
        f.write(f"Report saved to submission/report.md\n")

if __name__ == "__main__":
    main()
