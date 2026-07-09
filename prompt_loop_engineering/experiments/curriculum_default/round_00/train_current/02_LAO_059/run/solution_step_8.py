import pandas as pd
import numpy as np
import os
import json
from itertools import product

def load_data():
    data = {}
    for f in ['machines.csv', 'jobs.csv', 'operations.csv', 'setup_times.csv']:
        path = f"test/data/{f}"
        if os.path.exists(path):
            data[f] = pd.read_csv(path)
    return data

def solve_scheduling(data):
    machines_df = data['machines.csv']
    jobs_df = data['jobs.csv']
    ops_df = data['operations.csv']
    setups_df = data['setup_times.csv']
    
    # Create lookup dictionaries
    machine_avail = machines_df.set_index('machine_id').to_dict('index')
    job_info = jobs_df.set_index('job_id').to_dict('index')
    ops_lookup = ops_df.set_index(['job_id', 'operation_id']).to_dict('index')
    setup_lookup = setups_df.set_index(['machine_id', 'from_family', 'to_family']).to_dict('index')
    
    # Group operations by job
    ops_by_job = {}
    for _, row in ops_df.iterrows():
        jid = row['job_id']
        if jid not in ops_by_job:
            ops_by_job[jid] = []
        ops_by_job[jid].append(row)
    
    # Sort operations within each job by sequence
    for jid in ops_by_job:
        ops_by_job[jid] = sorted(ops_by_job[jid], key=lambda x: int(x['sequence']))
    
    # Initialize schedule
    schedule = []
    machine_busy = {} # machine_id -> end_time
    machine_last_family = {} # machine_id -> last_family
    
    # Get all unique machines
    all_machines = machines_df['machine_id'].unique().tolist()
    
    # Get all unique jobs
    all_jobs = jobs_df['job_id'].unique().tolist()
    
    # Simple heuristic: Process jobs in order, assign operations to available machines
    # To minimize violations, we try to respect sequence and availability
    
    # We will use a greedy approach with backtracking-like logic for critical paths
    # Since full backtracking is too slow, we use a priority-based greedy assignment
    
    # Sort jobs by release time
    sorted_jobs = sorted(all_jobs, key=lambda x: int(job_info[x]['release_time']))
    
    # Initialize job start times
    job_start_time = {j: job_info[j]['release_time'] for j in all_jobs}
    
    # We need to assign each operation to a machine and time
    # Let's try a simple list scheduling approach
    
    # Create a list of all operations with their dependencies
    all_ops = []
    for jid in sorted_jobs:
        for op in ops_by_job[jid]:
            all_ops.append((jid, op))
    
    # Sort operations by job sequence
    all_ops.sort(key=lambda x: (int(job_info[x[0]]['release_time']), int(x[1]['sequence']), x[0], x[1]))
    
    # Greedy assignment
    for jid, op in all_ops:
        op_info = ops_lookup[(jid, op)]
        proc_time = int(op_info['processing_time'])
        req_machine = op_info['machine_id']
        req_family = op_info['setup_family']
        job_release = int(job_info[jid]['release_time'])
        
        # Find earliest possible start time
        earliest_start = job_release
        
        # Check machine availability
        if req_machine in machine_busy:
            earliest_start = max(earliest_start, machine_busy[req_machine])
        
        # Check previous operation in same job
        if jid in ops_by_job:
            prev_op_idx = ops_by_job[jid].index(op)
            if prev_op_idx > 0:
                prev_op = ops_by_job[jid][prev_op_idx - 1]
                prev_info = ops_lookup[(jid, prev_op)]
                prev_machine = prev_info['machine_id']
                prev_end = job_start_time[jid] + int(prev_info['processing_time'])
                if prev_machine == req_machine:
                    # Check setup time
                    setup_key = (req_machine, prev_info['setup_family'], req_family)
                    if setup_key in setup_lookup:
                        setup_time = int(setup_lookup[setup_key]['setup_time'])
                        earliest_start = max(earliest_start, prev_end + setup_time)
                    else:
                        earliest_start = max(earliest_start, prev_end)
                else:
                    # Machine change, need setup time
                    setup_key = (prev_machine, prev_info['setup_family'], req_family)
                    if setup_key in setup_lookup:
                        setup_time = int(setup_lookup[setup_key]['setup_time'])
                        earliest_start = max(earliest_start, prev_end + setup_time)
                    else:
                        earliest_start = max(earliest_start, prev_end)
        
        # Try to assign to the required machine
        if req_machine in machine_busy:
            if machine_busy[req_machine] <= earliest_start:
                # Machine is free
                start_time = machine_busy[req_machine]
                end_time = start_time + proc_time
            else:
                # Machine busy, try next available time
                start_time = machine_busy[req_machine]
                end_time = start_time + proc_time
        else:
            start_time = earliest_start
            end_time = start_time + proc_time
        
        # Update machine busy time
        machine_busy[req_machine] = end_time
        
        # Update job start time
        job_start_time[jid] = start_time
        
        # Update last family
        machine_last_family[req_machine] = req_family
        
        schedule.append({
            'job_id': jid,
            'operation_id': op,
            'machine_id': req_machine,
            'start_time': start_time,
            'end_time': end_time
        })
    
    return schedule

def validate_schedule(schedule, data):
    machines_df = data['machines.csv']
    jobs_df = data['jobs.csv']
    ops_df = data['operations.csv']
    setups_df = data['setup_times.csv']
    
    machine_avail = machines_df.set_index('machine_id').to_dict('index')
    job_info = jobs_df.set_index('job_id').to_dict('index')
    ops_lookup = ops_df.set_index(['job_id', 'operation_id']).to_dict('index')
    setup_lookup = setups_df.set_index(['machine_id', 'from_family', 'to_family']).to_dict('index')
    
    ops_by_job = {}
    for _, row in ops_df.iterrows():
        jid = row['job_id']
        if jid not in ops_by_job:
            ops_by_job[jid] = []
        ops_by_job[jid].append(row)
    for jid in ops_by_job:
        ops_by_job[jid] = sorted(ops_by_job[jid], key=lambda x: int(x['sequence']))
    
    errors = []
    machine_busy = {}
    machine_last_family = {}
    
    for s in schedule:
        jid = s['job_id']
        op = s['operation_id']
        machine = s['machine_id']
        start = s['start_time']
        end = s['end_time']
        
        op_info = ops_lookup[(jid, op)]
        proc_time = int(op_info['processing_time'])
        req_family = op_info['setup_family']
        job_release = int(job_info[jid]['release_time'])
        
        # Check machine availability
        if machine in machine_busy:
            if machine_busy[machine] > start:
                errors.append(f"machine availability violation for ({jid}, {op})")
        
        # Check job release time
        if start < job_release:
            errors.append(f"job release time violation for {jid}")
        
        # Check previous operation
        if jid in ops_by_job:
            prev_op_idx = ops_by_job[jid].index(op)
            if prev_op_idx > 0:
                prev_op = ops_by_job[jid][prev_op_idx - 1]
                prev_info = ops_lookup[(jid, prev_op)]
                prev_machine = prev_info['machine_id']
                prev_end = job_start_time[jid] + int(prev_info['processing_time'])
                
                if prev_machine == machine:
                    setup_key = (machine, prev_info['setup_family'], req_family)
                    if setup_key in setup_lookup:
                        setup_time = int(setup_lookup[setup_key]['setup_time'])
                        if start < prev_end + setup_time:
                            errors.append(f"setup time violation for {jid} ({op})")
                else:
                    setup_key = (prev_machine, prev_info['setup_family'], req_family)
                    if setup_key in setup_lookup:
                        setup_time = int(setup_lookup[setup_key]['setup_time'])
                        if start < prev_end + setup_time:
                            errors.append(f"setup time violation for {jid} ({op})")
        
        # Update machine busy time
        if machine in machine_busy:
            if machine_busy[machine] < end:
                errors.append(f"machine availability violation for ({jid}, {op})")
        machine_busy[machine] = end
        
        # Update job start time
        job_start_time[jid] = start
        
        # Update last family
        machine_last_family[machine] = req_family
    
    return errors

def main():
    data = load_data()
    schedule = solve_scheduling(data)
    errors = validate_schedule(schedule, data)
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write schedule.csv
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Write report.md
    with open('submission/report.md', 'w') as f:
        f.write("## Scheduling Report\n\n")
        f.write(f"Total Operations Scheduled: {len(schedule)}\n")
        f.write(f"Number of Jobs: {len(data['jobs.csv'])}\n")
        f.write(f"Number of Machines: {len(data['machines.csv'])}\n")
        f.write(f"Number of Errors: {len(errors)}\n")
        if errors:
            f.write("Errors:\n")
            for err in errors[:10]:
                f.write(f"- {err}\n")
            if len(errors) > 10:
                f.write(f"- ... and {len(errors) - 10} more errors\n")
        else:
            f.write("No errors detected.\n")
    
    print("Submission generated successfully.")

if __name__ == "__main__":
    main()
