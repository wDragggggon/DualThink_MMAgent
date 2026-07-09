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
                if m_id == machine_req:
                    avail = machine_busy.get(m_id, 0)
                    if avail < best_start:
                        best_start = avail
                        best_machine = m_id
            
            if best_machine is None:
                # Fallback: use any available machine if required one is busy
                for m_id in machines['machine_id']:
                    avail = machine_busy.get(m_id, 0)
                    if avail < best_start:
                        best_start = avail
                        best_machine = m_id
            
            if best_machine is None:
                best_machine = machines['machine_id'][0]
                best_start = machine_busy.get(best_machine, 0)
            
            # Calculate start time
            start_time = max(release, best_start)
            
            # Calculate setup time
            setup_time = 0
            if machine_busy.get(best_machine, 0) > 0:
                prev_end = machine_busy[best_machine]
                prev_fam = machine_last_family.get(best_machine, '')
                if prev_fam != fam:
                    key = (best_machine, prev_fam, fam)
                    if key in setup_lookup:
                        setup_time = setup_lookup[key]
            
            end_time = start_time + setup_time + proc_time
            
            # Update state
            machine_busy[best_machine] = end_time
            machine_last_family[best_machine] = fam
            
            schedule.append({
                'job_id': jid,
                'operation_id': op_id,
                'machine_id': best_machine,
                'start_time': start_time,
                'end_time': end_time
            })
    
    return schedule

def validate_schedule(schedule, data):
    errors = []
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
    
    setup_lookup = {}
    for _, row in setups.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_lookup[key] = row
    
    machine_busy = {}
    machine_last_family = {}
    
    # Sort schedule by job_id then operation_id to check sequence
    schedule_sorted = sorted(schedule, key=lambda x: (x['job_id'], x['operation_id']))
    
    for s in schedule_sorted:
        jid = s['job_id']
        op_id = s['operation_id']
        machine_id = s['machine_id']
        start = s['start_time']
        end = s['end_time']
        
        # Check machine availability
        if machine_busy.get(machine_id, 0) > start:
            errors.append(f"machine availability violation for ({jid}, {op_id})")
        
        # Check job sequence
        prev_op = None
        for s_prev in schedule_sorted:
            if s_prev['job_id'] == jid and s_prev['operation_id'] == op_id:
                prev_op = s_prev
                break
        
        if prev_op:
            if prev_op['machine_id'] != machine_id:
                errors.append(f"job sequence violation for {jid}")
            else:
                prev_end = prev_op['end_time']
                if prev_end > start:
                    errors.append(f"job sequence violation for {jid}")
                else:
                    prev_fam = machine_last_family.get(machine_id, '')
                    current_fam = op_info[(jid, op_id)]['setup_family']
                    if prev_fam != current_fam:
                        key = (machine_id, prev_fam, current_fam)
                        if key in setup_lookup:
                            expected_setup = setup_lookup[key]
                            expected_end = prev_end + expected_setup + op_info[(jid, op_id)]['processing_time']
                            if expected_end != end:
                                errors.append(f"setup time violation for ({jid}, {op_id})")
                                errors.append(f"setup time violations: {len(errors)}")
            
            machine_busy[machine_id] = end
            machine_last_family[machine_id] = current_fam
    
    return errors

def main():
    data = load_data()
    schedule = solve_schedule(data)
    
    # Validate
    errors = validate_schedule(schedule, data)
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write schedule.csv
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Write report.md
    with open('submission/report.md', 'w') as f:
        f.write("## 排程报告\n")
        f.write(f"总完工时间 (Makespan): {max(s['end_time'] for s in schedule)} 分钟\n")
        f.write(f"约束违反情况：{len(errors)} 条\n")
        if errors:
            f.write("详细错误：\n")
            for e in errors[:10]:
                f.write(f"- {e}\n")
            if len(errors) > 10:
                f.write(f"- ... 共 {len(errors)} 条错误\n")
        else:
            f.write("所有约束均满足。\n")

if __name__ == "__main__":
    main()
