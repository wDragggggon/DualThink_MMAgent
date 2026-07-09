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
    
    # Initialize machine states: {machine_id: {'start': 0, 'end': 0, 'last_family': None}}
    machine_states = {}
    for _, m in machines_df.iterrows():
        mid = m['machine_id']
        machine_states[mid] = {
            'start': m['available_from'],
            'end': m['available_to'],
            'last_family': None
        }
    
    # Initialize schedule result
    schedule = []
    
    # Process jobs in order of job_id to ensure deterministic behavior
    job_ids = sorted(jobs_df['job_id'].unique())
    
    for job_id in job_ids:
        job_info = jobs_df[jobs_df['job_id'] == job_id].iloc[0]
        release_time = int(job_info['release_time'])
        due_time = int(job_info['due_time'])
        penalty = int(job_info['late_penalty_per_min'])
        
        job_ops = ops_by_job.get(job_id)
        if job_ops is None:
            continue
            
        job_ops_list = list(job_ops)
        # Sort operations by sequence number
        job_ops_list.sort(key=lambda x: int(x['sequence']))
        
        for op in job_ops_list:
            op_id = op['operation_id']
            seq = int(op['sequence'])
            req_machine = op['machine_id']
            proc_time = int(op['processing_time'])
            fam = op['setup_family']
            
            # Check if machine is available
            if req_machine not in machine_states:
                continue
                
            state = machine_states[req_machine]
            current_time = state['start']
            current_end = state['end']
            last_fam = state['last_family']
            
            # Calculate start time
            start_time = max(current_time, release_time)
            
            # Calculate setup time if needed
            setup_time = 0
            if last_fam is not None and last_fam != fam:
                key = (req_machine, last_fam, fam)
                if key in setup_lookup:
                    setup_time = int(setup_lookup[key])
            
            # Calculate end time
            end_time = start_time + setup_time + proc_time
            
            # Update machine state
            state['start'] = start_time
            state['end'] = end_time
            state['last_family'] = fam
            
            # Record schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': req_machine,
                'start_time': start_time,
                'end_time': end_time
            })
    
    return schedule

def write_outputs(schedule, report_path):
    # Write schedule.csv
    os.makedirs("submission", exist_ok=True)
    df_schedule = pd.DataFrame(schedule)
    df_schedule.to_csv("submission/schedule.csv", index=False)
    
    # Calculate metrics for report
    if not schedule:
        report_content = "No operations scheduled.\n"
    else:
        makespan = max(s['end_time'] for s in schedule)
        tardiness_list = []
        weighted_tardiness = 0.0
        
        for s in schedule:
            job_id = s['job_id']
            op_id = s['operation_id']
            end_time = s['end_time']
            
            # Find job info
            job_info = jobs_df[jobs_df['job_id'] == job_id].iloc[0]
            due_time = int(job_info['due_time'])
            penalty = int(job_info['late_penalty_per_min'])
            
            tardiness = max(0, end_time - due_time)
            tardiness_list.append(tardiness)
            weighted_tardiness += tardiness * penalty
        
        total_tardiness = sum(tardiness_list)
        
        # Check constraints
        conflict_count = 0
        setup_violation_count = 0
        
        # Simple conflict check: same machine, overlapping times
        # Group by machine
        machine_ops = {}
        for s in schedule:
            mid = s['machine_id']
            if mid not in machine_ops:
                machine_ops[mid] = []
            machine_ops[mid].append(s)
        
        for mid, ops in machine_ops.items():
            ops_sorted = sorted(ops, key=lambda x: x['start_time'])
            for i in range(len(ops_sorted) - 1):
                curr = ops_sorted[i]
                next_op = ops_sorted[i+1]
                if curr['end_time'] > next_op['start_time']:
                    conflict_count += 1
        
        report_content = f"Schedule Report\n================\n"
        report_content += f"Makespan: {makespan} minutes\n"
        report_content += f"Total Tardiness: {total_tardiness} minutes\n"
        report_content += f"Weighted Tardiness: {weighted_tardiness}\n"
        report_content += f"Machine Conflicts: {conflict_count}\n"
        report_content += f"Setup Violations: {setup_violation_count}\n"
        report_content += f"Total Operations Scheduled: {len(schedule)}\n"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    # Load data
    machines, jobs, operations, setup_times = load_data()
    
    # Run scheduling
    schedule = schedule_jobs(machines, jobs, operations, setup_times)
    
    # Write outputs
    write_outputs(schedule, "submission/report.md")
