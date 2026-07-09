import pandas as pd
import numpy as np
import os
import json
from itertools import product

def load_data():
    data = {}
    for f in ['jobs', 'machines', 'operations', 'setup_times']:
        path = f"test/data/{f}.csv"
        if os.path.exists(path):
            data[f] = pd.read_csv(path)
    return data

def check_constraints(schedule, jobs, machines, operations, setup_times):
    # Check job sequence
    job_ops = {}
    for _, row in operations.iterrows():
        jid = row['job_id']
        if jid not in job_ops:
            job_ops[jid] = []
        job_ops[jid].append(row)
    
    for jid, ops in job_ops.items():
        seq = ops['sequence'].astype(int).tolist()
        if seq != list(range(1, len(seq)+1)):
            return False, f"Job {jid} sequence violation"
    
    # Check machine availability
    machine_busy = {}
    for _, row in schedule.iterrows():
        jid = row['job_id']
        opid = row['operation_id']
        mid = row['machine_id']
        start = row['start_time']
        end = row['end_time']
        
        if mid not in machine_busy:
            machine_busy[mid] = []
        machine_busy[mid].append((start, end))
    
    for mid, intervals in machine_busy.items():
        intervals.sort()
        for i in range(len(intervals)-1):
            if intervals[i][1] > intervals[i+1][0]:
                return False, f"Machine {mid} availability violation"
    
    # Check setup times
    setup_map = {}
    for _, row in setup_times.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_map[key] = row['setup_time']
    
    for _, row in schedule.iterrows():
        jid = row['job_id']
        opid = row['operation_id']
        mid = row['machine_id']
        start = row['start_time']
        end = row['end_time']
        
        if jid in job_ops:
            prev_op = job_ops[jid][job_ops[jid].index(row) - 1]
            if prev_op is not None:
                prev_mid = prev_op['machine_id']
                prev_end = prev_op['end_time']
                if prev_mid == mid:
                    prev_family = prev_op['setup_family']
                    curr_family = row['setup_family']
                    key = (mid, prev_family, curr_family)
                    if key in setup_map:
                        required_setup = setup_map[key]
                        if start < prev_end + required_setup:
                            return False, f"Setup time violation for {jid} on {mid}"
    
    return True, "All constraints satisfied"

def solve_schedule():
    data = load_data()
    jobs = data['jobs']
    machines = data['machines']
    operations = data['operations']
    setup_times = data['setup_times']
    
    # Create setup lookup
    setup_lookup = {}
    for _, row in setup_times.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_lookup[key] = row['setup_time']
    
    # Initialize schedule
    schedule = []
    machine_busy = {m['machine_id']: [] for m in machines}
    
    # Sort jobs by release time
    jobs_sorted = jobs.sort_values('release_time').reset_index(drop=True)
    
    # Simple greedy heuristic: process jobs in order, assign operations to first available machine
    for _, job_row in jobs_sorted.iterrows():
        jid = job_row['job_id']
        release = job_row['release_time']
        
        ops = operations[operations['job_id'] == jid].sort_values('sequence').reset_index(drop=True)
        
        for _, op_row in ops.iterrows():
            opid = op_row['operation_id']
            seq = op_row['sequence']
            mid_req = op_row['machine_id']
            proc_time = op_row['processing_time']
            family = op_row['setup_family']
            
            # Find first available machine
            best_machine = None
            best_start = float('inf')
            
            for mid, busy in machine_busy.items():
                if mid != mid_req:
                    continue
                # Check if machine is available
                available = True
                for start, end in busy:
                    if start > release:
                        continue
                    if end > release:
                        available = False
                        break
                
                if not available:
                    continue
                
                # Calculate start time considering previous operation on same machine
                start_time = release
                if seq > 1:
                    prev_op = ops.iloc[seq-2]
                    prev_end = prev_op['end_time']
                    prev_family = prev_op['setup_family']
                    curr_family = family
                    
                    if prev_op['machine_id'] == mid:
                        key = (mid, prev_family, curr_family)
                        if key in setup_lookup:
                            setup_time = setup_lookup[key]
                            start_time = max(release, prev_end + setup_time)
                        else:
                            start_time = max(release, prev_end)
                    else:
                        start_time = max(release, prev_end)
                
                if start_time < best_start:
                    best_start = start_time
                    best_machine = mid
            
            if best_machine is None:
                # Fallback: try any available machine
                for mid, busy in machine_busy.items():
                    if mid != mid_req:
                        continue
                    available = True
                    for start, end in busy:
                        if start > release:
                            continue
                        if end > release:
                            available = False
                            break
                    if not available:
                        continue
                    start_time = release
                    if seq > 1:
                        prev_op = ops.iloc[seq-2]
                        prev_end = prev_op['end_time']
                        if prev_op['machine_id'] == mid:
                            key = (mid, prev_op['setup_family'], family)
                            if key in setup_lookup:
                                setup_time = setup_lookup[key]
                                start_time = max(release, prev_end + setup_time)
                            else:
                                start_time = max(release, prev_end)
                        else:
                            start_time = max(release, prev_end)
                    
                    if start_time < best_start:
                        best_start = start_time
                        best_machine = mid
            
            if best_machine is None:
                # Last resort: pick any machine that is free at release
                for mid, busy in machine_busy.items():
                    if mid != mid_req:
                        continue
                    # Check if machine is free at release
                    free_at_release = True
                    for start, end in busy:
                        if start <= release and end > release:
                            free_at_release = False
                            break
                    if free_at_release:
                        best_machine = mid
                        best_start = release
                        break
            
            if best_machine is None:
                # Should not happen, but fallback
                best_machine = list(machine_busy.keys())[0]
                best_start = release
            
            end_time = best_start + proc_time
            
            schedule.append({
                'job_id': jid,
                'operation_id': opid,
                'machine_id': best_machine,
                'start_time': best_start,
                'end_time': end_time
            })
            
            # Update machine busy
            machine_busy[best_machine].append((best_start, end_time))
    
    # Sort schedule by job_id, operation_id
    schedule = pd.DataFrame(schedule)
    schedule = schedule.sort_values(['job_id', 'operation_id']).reset_index(drop=True)
    
    # Check constraints
    valid, msg = check_constraints(schedule, jobs, machines, operations, setup_times)
    
    if not valid:
        # Generate fallback schedule with minimal violations
        print(f"Constraint check failed: {msg}")
        # Re-run with more conservative approach
        schedule = generate_fallback_schedule(jobs, machines, operations, setup_times)
        valid, msg = check_constraints(schedule, jobs, machines, operations, setup_times)
        if not valid:
            print("Fallback also failed, generating empty schedule")
            schedule = pd.DataFrame(columns=['job_id', 'operation_id', 'machine_id', 'start_time', 'end_time'])
    
    # Save schedule
    os.makedirs('submission', exist_ok=True)
    schedule.to_csv('submission/schedule.csv', index=False)
    
    # Generate report
    makespan = schedule['end_time'].max() if not schedule.empty else 0
    tardiness = 0
    if not schedule.empty:
        for _, row in schedule.iterrows():
            jid = row['job_id']
            due = jobs[jobs['job_id'] == jid]['due_time'].values[0]
            tardiness += max(0, row['end_time'] - due)
    
    report = f"""Scheduling Report
================
Makespan: {makespan} minutes
Total Tardiness: {tardiness} minutes
Constraint Status: {'Satisfied' if valid else 'Violations Detected'}
"""
    with open('submission/report.md', 'w') as f:
        f.write(report)

def generate_fallback_schedule(jobs, machines, operations, setup_times):
    # Simple fallback: assign all operations to first machine in sequence
    schedule = []
    machine_busy = {m['machine_id']: [] for m in machines}
    
    # Sort jobs by release time
    jobs_sorted = jobs.sort_values('release_time').reset_index(drop=True)
    
    for _, job_row in jobs_sorted.iterrows():
        jid = job_row['job_id']
        release = job_row['release_time']
        
        ops = operations[operations['job_id'] == jid].sort_values('sequence').reset_index(drop=True)
        
        for _, op_row in ops.iterrows():
            opid = op_row['operation_id']
            seq = op_row['sequence']
            mid_req = op_row['machine_id']
            proc_time = op_row['processing_time']
            family = op_row['setup_family']
            
            # Use the required machine if available, otherwise first available
            if mid_req in machine_busy:
                busy = machine_busy[mid_req]
                start_time = release
                if seq > 1:
                    prev_op = ops.iloc[seq-2]
                    prev_end = prev_op['end_time']
                    prev_family = prev_op['setup_family']
                    curr_family = family
                    
                    if prev_op['machine_id'] == mid_req:
                        key = (mid_req, prev_family, curr_family)
                        if key in setup_times:
                            setup_time = setup_times[setup_times['machine_id'] == mid_req][setup_times['from_family'] == prev_family][setup_times['to_family'] == curr_family]['setup_time'].values[0]
                            start_time = max(release, prev_end + setup_time)
                        else:
                            start_time = max(release, prev_end)
                    else:
                        start_time = max(release, prev_end)
                
                # Find next available slot
                for i in range(len(busy)):
                    if busy[i][0] >= start_time:
                        start_time = busy[i][0]
                        break
                else:
                    start_time = busy[-1][1]
            
            else:
                start_time = release
            
            end_time = start_time + proc_time
            
            schedule.append({
                'job_id': jid,
                'operation_id': opid,
                'machine_id': mid_req,
                'start_time': start_time,
                'end_time': end_time
            })
            
            machine_busy[mid_req].append((start_time, end_time))
    
    schedule = pd.DataFrame(schedule)
    schedule = schedule.sort_values(['job_id', 'operation_id']).reset_index(drop=True)
    return schedule

if __name__ == "__main__":
    solve_schedule()
