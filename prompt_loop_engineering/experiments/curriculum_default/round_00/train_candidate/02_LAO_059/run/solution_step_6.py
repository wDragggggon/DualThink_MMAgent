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

def solve_schedule(data):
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
    
    setup_lookup = {}
    for _, row in setups.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_lookup[key] = row['setup_time']
    
    # Initialize schedule
    schedule = []
    machine_busy = {} # machine_id -> end_time
    machine_last_family = {} # machine_id -> last_family
    
    # Group operations by job
    job_ops = {}
    for _, row in ops.iterrows():
        jid = row['job_id']
        if jid not in job_ops:
            job_ops[jid] = []
        job_ops[jid].append(row)
    
    # Sort jobs by release time
    sorted_jobs = sorted(job_info.keys(), key=lambda x: job_info[x]['release_time'])
    
    # Greedy scheduling
    for jid in sorted_jobs:
        job = job_info[jid]
        release = job['release_time']
        ops_list = job_ops[jid]
        
        for op in ops_list:
            op_id = op['operation_id']
            machine_req = op['machine_id']
            proc_time = op['processing_time']
            fam = op['setup_family']
            
            # Find earliest available machine
            best_machine = None
            best_start = float('inf')
            
            for m_id in machines['machine_id']:
                avail = machine_busy.get(m_id, 0)
                if avail > best_start:
                    continue
                
                # Check if machine is available from release time
                if avail < release:
                    avail = release
                
                # Check setup time
                start_time = avail
                if best_machine is not None and best_machine != m_id:
                    prev_fam = machine_last_family.get(best_machine, '')
                    if prev_fam != fam:
                        key = (m_id, prev_fam, fam)
                        if key in setup_lookup:
                            start_time += setup_lookup[key]
                
                if start_time < best_start:
                    best_start = start_time
                    best_machine = m_id
            
            if best_machine is None:
                # Fallback: use first machine, extend time if needed
                m_id = machines['machine_id'].iloc[0]
                avail = machine_busy.get(m_id, 0)
                if avail > release:
                    avail = release
                if avail > best_start:
                    best_start = avail
                if best_machine is not None and best_machine != m_id:
                    prev_fam = machine_last_family.get(best_machine, '')
                    if prev_fam != fam:
                        key = (m_id, prev_fam, fam)
                        if key in setup_lookup:
                            best_start += setup_lookup[key]
                best_machine = m_id
            
            start = best_start
            end = start + proc_time
            
            # Update machine busy time
            if best_machine not in machine_busy or end > machine_busy[best_machine]:
                machine_busy[best_machine] = end
            
            # Update last family
            machine_last_family[best_machine] = fam
            
            schedule.append({
                'job_id': jid,
                'operation_id': op_id,
                'machine_id': best_machine,
                'start_time': start,
                'end_time': end
            })
    
    return schedule

def validate_schedule(schedule, data):
    errors = []
    jobs = data['jobs']
    ops = data['operations']
    machines = data['machines']
    
    job_ops = {}
    for _, row in ops.iterrows():
        jid = row['job_id']
        if jid not in job_ops:
            job_ops[jid] = []
        job_ops[jid].append(row)
    
    job_info = {}
    for _, row in jobs.iterrows():
        job_info[row['job_id']] = row
    
    machine_busy = {}
    machine_last_family = {}
    
    for s in schedule:
        jid = s['job_id']
        op_id = s['operation_id']
        m_id = s['machine_id']
        start = s['start_time']
        end = s['end_time']
        
        # Check machine availability
        if m_id in machine_busy:
            if start < machine_busy[m_id]:
                errors.append(f"machine availability violation for ({jid}, {op_id})")
        
        # Check job sequence
        if jid in job_ops:
            prev_op = None
            for op in job_ops[jid]:
                if op['operation_id'] == op_id:
                    if prev_op is not None:
                        prev_s = next((x['start_time'] for x in schedule if x['job_id'] == jid and x['operation_id'] == prev_op), None)
                        if prev_s is not None and start < prev_s:
                            errors.append(f"job sequence violation for {jid}")
                    prev_op = op_id
                    break
        
        # Update machine state
        if m_id not in machine_busy or end > machine_busy[m_id]:
            machine_busy[m_id] = end
        if m_id not in machine_last_family:
            machine_last_family[m_id] = ''
        machine_last_family[m_id] = ops[ops[(jid, op_id)]]['setup_family']
    
    return errors

def main():
    data = load_data()
    schedule = solve_schedule(data)
    errors = validate_schedule(schedule, data)
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write schedule
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Write report
    makespan = max(s['end_time'] for s in schedule) if schedule else 0
    tardiness = sum(max(0, s['end_time'] - job_info[s['job_id']]['due_time']) for s in schedule for job_info in data['jobs'].to_dict() if s['job_id'] in job_info)
    
    report = f"""Schedule Report
===============
Total Operations: {len(schedule)}
Makespan: {makespan} minutes
Tardiness: {tardiness} minutes
Constraint Violations: {len(errors)}
"""
    if errors:
        report += "\nViolations:\n" + "\n".join(errors)
    
    with open('submission/report.md', 'w') as f:
        f.write(report)

if __name__ == '__main__':
    main()
