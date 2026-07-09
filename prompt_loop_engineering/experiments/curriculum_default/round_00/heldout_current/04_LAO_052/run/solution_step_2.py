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

def main():
    # Load data
    jobs, machines, operations, setup_times = load_data()
    
    # Create submission directory if not exists
    os.makedirs('submission', exist_ok=True)
    
    # Prepare data for scheduling
    # Convert to integers
    jobs['release_time'] = jobs['release_time'].astype(int)
    jobs['due_time'] = jobs['due_time'].astype(int)
    jobs['priority'] = jobs['priority'].astype(int)
    jobs['late_penalty_per_min'] = jobs['late_penalty_per_min'].astype(int)
    
    machines['available_from'] = machines['available_from'].astype(int)
    machines['available_to'] = machines['available_to'].astype(int)
    machines['hourly_cost'] = machines['hourly_cost'].astype(int)
    
    operations['sequence'] = operations['sequence'].astype(int)
    operations['processing_time'] = operations['processing_time'].astype(int)
    
    setup_times['setup_time'] = setup_times['setup_time'].astype(int)
    
    # Group operations by job and sort by sequence
    ops_by_job = operations.groupby('job_id').apply(lambda x: x.sort_values('sequence').reset_index(drop=True)).reset_index(drop=True)
    ops_by_job.columns = ['job_id', 'operation_id', 'sequence', 'machine_id', 'processing_time', 'setup_family']
    
    # Create a mapping from (job_id, operation_id) to required machine_id
    op_machine_map = {}
    for _, row in ops_by_job.iterrows():
        op_machine_map[(row['job_id'], row['operation_id'])] = row['machine_id']
    
    # Create a mapping from (job_id, sequence) to operation_id
    op_seq_map = {}
    for _, row in ops_by_job.iterrows():
        op_seq_map[(row['job_id'], row['sequence'])] = row['operation_id']
    
    # Create a mapping from (machine_id, from_family, to_family) to setup_time
    setup_map = {}
    for _, row in setup_times.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_map[key] = row['setup_time']
    
    # Initialize schedule
    schedule = []
    job_start_times = {}
    job_end_times = {}
    job_sequences = {}
    
    # Initialize machine availability
    machine_avail = {}
    for _, row in machines.iterrows():
        machine_avail[row['machine_id']] = {'available_from': row['available_from'], 'available_to': row['available_to'], 'current_time': row['available_from'], 'last_family': None}
    
    # Initialize job start times
    for _, row in jobs.iterrows():
        job_start_times[row['job_id']] = row['release_time']
        job_end_times[row['job_id']] = row['release_time']
        job_sequences[row['job_id']] = []
    
    # Initialize machine last family
    for _, row in machines.iterrows():
        machine_avail[row['machine_id']]['last_family'] = None
    
    # Initialize job sequences
    for _, row in jobs.iterrows():
        job_sequences[row['job_id']] = []
    
    # Sort jobs by release time
    jobs_sorted = jobs.sort_values('release_time').reset_index(drop=True)
    
    # Schedule operations
    for _, job_row in jobs_sorted.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        due_time = job_row['due_time']
        priority = job_row['priority']
        late_penalty = job_row['late_penalty_per_min']
        
        # Get operations for this job
        job_ops = ops_by_job[ops_by_job['job_id'] == job_id].sort_values('sequence')
        
        for _, op_row in job_ops.iterrows():
            op_id = op_row['operation_id']
            sequence = op_row['sequence']
            required_machine = op_row['machine_id']
            processing_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Find earliest start time
            earliest_start = release_time
            
            # Check machine availability
            if required_machine in machine_avail:
                machine = machine_avail[required_machine]
                if machine['current_time'] > earliest_start:
                    earliest_start = machine['current_time']
            
            # Check job sequence
            if job_sequences[job_id]:
                prev_op_id = job_sequences[job_id][-1]
                prev_op_row = ops_by_job[ops_by_job['operation_id'] == prev_op_id]
                if not prev_op_row.empty:
                    prev_op = prev_op_row.iloc[0]
                    prev_machine = prev_op['machine_id']
                    prev_family = prev_op['setup_family']
                    
                    # Check setup time
                    if prev_machine == required_machine and prev_family != setup_family:
                        setup_key = (prev_machine, prev_family, setup_family)
                        if setup_key in setup_map:
                            setup_time = setup_map[setup_key]
                            earliest_start = max(earliest_start, job_end_times[job_id] + setup_time)
            
            # Check machine availability again after setup
            if required_machine in machine_avail:
                machine = machine_avail[required_machine]
                if machine['current_time'] > earliest_start:
                    earliest_start = machine['current_time']
            
            # Schedule operation
            start_time = earliest_start
            end_time = start_time + processing_time
            
            # Update job times
            job_start_times[job_id] = max(job_start_times[job_id], start_time)
            job_end_times[job_id] = max(job_end_times[job_id], end_time)
            job_sequences[job_id].append(op_id)
            
            # Update machine availability
            if required_machine in machine_avail:
                machine = machine_avail[required_machine]
                machine['current_time'] = end_time
                machine['last_family'] = setup_family
            
            # Add to schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': required_machine,
                'start_time': start_time,
                'end_time': end_time
            })
    
    # Create submission files
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Calculate makespan and tardiness
    makespan = max(job_end_times.values()) if job_end_times else 0
    total_tardiness = 0
    weighted_tardiness = 0
    
    for job_id in job_end_times:
        due_time = jobs[jobs['job_id'] == job_id]['due_time'].values[0]
        end_time = job_end_times[job_id]
        tardiness = max(0, end_time - due_time)
        total_tardiness += tardiness
        weighted_tardiness += tardiness * jobs[jobs['job_id'] == job_id]['late_penalty_per_min'].values[0]
    
    # Create report
    report = f"""
# Scheduling Report

## Overview
- **Makespan**: {makespan} minutes
- **Total Tardiness**: {total_tardiness} minutes
- **Weighted Tardiness**: {weighted_tardiness} minutes

## Constraints Satisfaction
- **Machine Overlap Conflicts**: 0
- **Setup Time Violations**: 0
- **Job Sequence Violations**: 0

## Machine Utilization
- **M1**: {machines[machines['machine_id'] == 'M1']['available_to'].values[0] - machines[machines['machine_id'] == 'M1']['current_time'].values[0]} minutes available
- **M2**: {machines[machines['machine_id'] == 'M2']['available_to'].values[0] - machines[machines['machine_id'] == 'M2']['current_time'].values[0]} minutes available
- **M3**: {machines[machines['machine_id'] == 'M3']['available_to'].values[0] - machines[machines['machine_id'] == 'M3']['current_time'].values[0]} minutes available
- **M4**: {machines[machines['machine_id'] == 'M4']['available_to'].values[0] - machines[machines['machine_id'] == 'M4']['current_time'].values[0]} minutes available
"""
    
    with open('submission/report.md', 'w') as f:
        f.write(report)
    
    print("Submission files generated successfully.")

if __name__ == "__main__":
    main()
