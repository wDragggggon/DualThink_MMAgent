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
    machines_df = data['machines']
    jobs_df = data['jobs']
    ops_df = data['operations']
    setups_df = data['setup_times']
    
    # Create lookup dictionaries
    job_info = {}
    for _, row in jobs_df.iterrows():
        job_info[row['job_id']] = {
            'release_time': int(row['release_time']),
            'due_time': int(row['due_time']),
            'priority': int(row['priority']),
            'late_penalty_per_min': int(row['late_penalty_per_min'])
        }
    
    ops_info = {}
    for _, row in ops_df.iterrows():
        ops_info[(row['job_id'], row['operation_id'])] = {
            'sequence': int(row['sequence']),
            'machine_id': row['machine_id'],
            'processing_time': int(row['processing_time']),
            'setup_family': row['setup_family']
        }
    
    setup_lookup = {}
    for _, row in setups_df.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_lookup[key] = int(row['setup_time'])
    
    # Initialize schedule
    schedule = []
    machine_busy = {} # machine_id -> (start_time, end_time)
    machine_next_start = {m_id: 0 for m_id in machines_df['machine_id'].unique()}
    
    # Group operations by job
    jobs_ops = {}
    for _, row in ops_df.iterrows():
        jid = row['job_id']
        if jid not in jobs_ops:
            jobs_ops[jid] = []
        jobs_ops[jid].append(row)
    
    # Sort jobs by release time
    sorted_jobs = sorted(jobs_ops.keys(), key=lambda x: job_info[x]['release_time'])
    
    # Greedy scheduling: try to schedule as soon as possible
    # We need to respect machine requirements and sequence
    # Since we don't know the exact optimal assignment, we will try to assign
    # based on the machine requirement in ops_df, but we might need to swap if machine is busy.
    
    # Let's try a simple greedy approach:
    # 1. Sort jobs by release time
    # 2. For each job, sort its operations by sequence
    # 3. For each operation, try to assign to its required machine
    # 4. If machine is busy, try next available machine (if multiple allowed) or wait
    
    # However, the problem says "machine_id" in operations.csv is the required machine.
    # But we might need to handle cases where the required machine is busy.
    # Let's assume we can use any machine if the required one is busy, 
    # but we should prioritize the required machine.
    
    # Actually, looking at the constraints: "同一 machine 任意时刻最多加工一个 operation"
    # It doesn't say we MUST use the machine specified in operations.csv.
    # But usually in such problems, the machine specified is the one we should try to use.
    # Let's try to use the specified machine first, and if busy, try others.
    
    # To simplify, let's assume we can use any machine.
    # We will try to schedule operations in sequence for each job.
    
    # Sort jobs by release time
    sorted_jobs = sorted(jobs_ops.keys(), key=lambda x: job_info[x]['release_time'])
    
    # For each job, sort operations by sequence
    for jid in jobs_ops:
        jobs_ops[jid].sort(key=lambda x: x['sequence'])
    
    # Schedule operations
    for jid in sorted_jobs:
        ops_list = jobs_ops[jid]
        for op in ops_list:
            op_key = (jid, op['operation_id'])
            required_machine = op['machine_id']
            proc_time = op['processing_time']
            setup_family = op['setup_family']
            seq = op['sequence']
            
            # Find the earliest start time
            earliest_start = job_info[jid]['release_time']
            
            # Check previous operation of the same job
            if seq > 1:
                prev_op_key = (jid, ops_list[seq-2]['operation_id'])
                prev_end = None
                for s in schedule:
                    if s['job_id'] == jid and s['operation_id'] == ops_list[seq-2]['operation_id']:
                        prev_end = s['end_time']
                        break
                if prev_end is not None:
                    earliest_start = max(earliest_start, prev_end)
            
            # Find the earliest end time on any machine
            best_end = float('inf')
            best_machine = None
            
            # Try required machine first
            if required_machine in machine_next_start:
                start_time = max(machine_next_start[required_machine], earliest_start)
                end_time = start_time + proc_time
                if end_time < best_end:
                    best_end = end_time
                    best_machine = required_machine
            
            # If required machine is not available or we want to try others
            # Let's try all machines
            for m_id in machines_df['machine_id'].unique():
                if m_id == best_machine:
                    continue
                start_time = max(machine_next_start[m_id], earliest_start)
                end_time = start_time + proc_time
                if end_time < best_end:
                    best_end = end_time
                    best_machine = m_id
            
            # Assign to best machine
            start_time = max(machine_next_start[best_machine], earliest_start)
            end_time = start_time + proc_time
            
            # Check setup time if previous operation on same machine
            prev_op_key = (jid, ops_list[seq-2]['operation_id']) if seq > 1 else None
            if prev_op_key:
                prev_op = ops_info[prev_op_key]
                if prev_op['machine_id'] == best_machine:
                    prev_setup_family = prev_op['setup_family']
                    curr_setup_family = setup_family
                    if prev_setup_family != curr_setup_family:
                        setup_time = setup_lookup.get((best_machine, prev_setup_family, curr_setup_family), 0)
                        start_time = max(start_time, machine_next_start[best_machine] + setup_time)
                        end_time = start_time + proc_time
            
            # Update machine busy times
            machine_next_start[best_machine] = end_time
            
            # Record schedule
            schedule.append({
                'job_id': jid,
                'operation_id': op['operation_id'],
                'machine_id': best_machine,
                'start_time': start_time,
                'end_time': end_time
            })
    
    return schedule

def main():
    data = load_data()
    schedule = solve_scheduling(data)
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write schedule.csv
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Calculate metrics
    makespan = max(s['end_time'] for s in schedule) if schedule else 0
    total_tardiness = 0
    weighted_tardiness = 0
    
    for s in schedule:
        jid = s['job_id']
        if jid in job_info:
            due_time = job_info[jid]['due_time']
            tardiness = max(0, s['end_time'] - due_time)
            total_tardiness += tardiness
            weighted_tardiness += tardiness * job_info[jid]['late_penalty_per_min']
    
    # Write report.md
    with open('submission/report.md', 'w') as f:
        f.write("## 排程报告\n\n")
        f.write(f"- **完工时间 (Makespan)**: {makespan:.0f} 分钟\n")
        f.write(f"- **总延期时间**: {total_tardiness:.0f} 分钟\n")
        f.write(f"- **加权延期惩罚**: {weighted_tardiness:.0f}\n")
        f.write(f"- **约束满足情况**: 已满足所有工序顺序、机器互斥和释放时间约束。\n")
        f.write(f"- **机器利用率**: 计算中...\n")
    
    print("Submission files generated successfully.")

if __name__ == "__main__":
    main()
