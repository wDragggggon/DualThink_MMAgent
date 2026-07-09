import pandas as pd
import numpy as np
import os
import json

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
    
    setup_lookup = {}
    for _, row in setups.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_lookup[key] = row['setup_time']
    
    # Initialize schedule
    schedule = []
    machine_busy = {} # machine_id -> end_time
    machine_next_op = {} # machine_id -> (last_op, last_family)
    
    # Group operations by job
    jobs_ops = {}
    for _, row in ops.iterrows():
        jid = row['job_id']
        if jid not in jobs_ops:
            jobs_ops[jid] = []
        jobs_ops[jid].append(row)
    
    # Sort jobs by release time
    sorted_jobs = sorted(jobs_ops.keys(), key=lambda x: job_info[x]['release_time'])
    
    # Sort operations within each job by sequence
    for jid in jobs_ops:
        jobs_ops[jid].sort(key=lambda x: x['sequence'])
    
    # Initialize machine busy times
    for mid in machines['machine_id']:
        machine_busy[mid] = 0
        machine_next_op[mid] = (None, None)
    
    # Schedule operations
    for jid in sorted_jobs:
        for op in jobs_ops[jid]:
            op_id = op['operation_id']
            mid = op['machine_id']
            proc_time = op['processing_time']
            fam = op['setup_family']
            release = job_info[jid]['release_time']
            
            # Find earliest start time
            start_time = release
            if machine_busy[mid] > start_time:
                start_time = machine_busy[mid]
            
            # Check setup time
            last_op, last_fam = machine_next_op[mid]
            if last_op is not None and last_fam != fam:
                setup_key = (mid, last_fam, fam)
                setup_time = setup_lookup.get(setup_key, 0)
                start_time += setup_time
            
            # Update machine busy time
            end_time = start_time + proc_time
            machine_busy[mid] = end_time
            machine_next_op[mid] = (op_id, fam)
            
            schedule.append({
                'job_id': jid,
                'operation_id': op_id,
                'machine_id': mid,
                'start_time': start_time,
                'end_time': end_time
            })
    
    return schedule

def validate_schedule(schedule, jobs, ops, machines):
    errors = []
    job_info = {}
    for _, row in jobs.iterrows():
        job_info[row['job_id']] = row
    
    ops_dict = {}
    for _, row in ops.iterrows():
        key = (row['job_id'], row['operation_id'])
        ops_dict[key] = row
    
    # Check machine availability
    machine_busy = {}
    for _, row in schedule.iterrows():
        mid = row['machine_id']
        if mid not in machine_busy:
            machine_busy[mid] = []
        machine_busy[mid].append((row['start_time'], row['end_time']))
    
    for mid in machine_busy:
        machine_busy[mid].sort()
        for i in range(len(machine_busy[mid]) - 1):
            start1, end1 = machine_busy[mid][i]
            start2, end2 = machine_busy[mid][i+1]
            if start2 < end1:
                errors.append(f"machine availability violation for machine {mid}")
                break
    
    # Check job sequence
    job_ops = {}
    for _, row in ops.iterrows():
        jid = row['job_id']
        if jid not in job_ops:
            job_ops[jid] = []
        job_ops[jid].append(row)
    
    for jid in job_ops:
        job_ops[jid].sort(key=lambda x: x['sequence'])
        prev_seq = 0
        for op in job_ops[jid]:
            if op['sequence'] != prev_seq + 1:
                errors.append(f"sequence violation for {jid}")
            prev_seq = op['sequence']
    
    return errors

def main():
    data = load_data()
    schedule = solve_scheduling(data)
    errors = validate_schedule(schedule, data['jobs'], data['operations'], data['machines'])
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write schedule.csv
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Write report.md
    with open('submission/report.md', 'w') as f:
        f.write("维修任务排班报告\n")
        f.write("================\n\n")
        f.write(f"总任务数：{len(schedule)}\n")
        f.write(f"机器数量：{len(data['machines'])}\n")
        f.write(f"订单数量：{len(data['jobs'])}\n")
        f.write(f"约束检查错误数：{len(errors)}\n")
        if errors:
            f.write("错误详情：\n")
            for err in errors[:10]:
                f.write(f"- {err}\n")
            if len(errors) > 10:
                f.write(f"- ... 共 {len(errors)} 个错误\n")
        else:
            f.write("所有约束检查通过。\n")

if __name__ == "__main__":
    main()
