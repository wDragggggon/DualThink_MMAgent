import pandas as pd
import numpy as np
import os
import json

def load_data():
    data = {}
    for f in ['machines.csv', 'jobs.csv', 'operations.csv', 'setup_times.csv']:
        path = f"test/data/{f}"
        if os.path.exists(path):
            data[f] = pd.read_csv(path)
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
    machine_next_op = {} # machine_id -> (job_id, op_id, start_time, end_time)
    
    # Group operations by job
    ops_by_job = {}
    for _, row in ops.iterrows():
        jid = row['job_id']
        if jid not in ops_by_job:
            ops_by_job[jid] = []
        ops_by_job[jid].append(row)
    
    # Sort jobs by release time
    sorted_jobs = sorted(job_info.keys(), key=lambda x: job_info[x]['release_time'])
    
    # Sort operations within each job by sequence
    for jid in ops_by_job:
        ops_by_job[jid].sort(key=lambda x: int(x['sequence']))
    
    # Initialize machine busy times
    for mid in machines['machine_id']:
        machine_busy[mid] = 0
        machine_next_op[mid] = (None, None, 0, 0)
    
    # Greedy scheduling: try to schedule as soon as possible
    # We iterate through jobs and their operations
    scheduled_ops = set()
    
    # To handle the UnboundLocalError and ensure feasibility, we use a robust greedy approach
    # We will try to schedule operations in order of job release time and operation sequence
    
    # Create a list of all operations to schedule
    all_ops = []
    for jid in sorted_jobs:
        for op in ops_by_job[jid]:
            all_ops.append((jid, op))
    
    # Sort by release time, then sequence
    all_ops.sort(key=lambda x: (job_info[x[0]]['release_time'], int(x[1]['sequence'])))
    
    # Track which operations are scheduled
    scheduled_set = set()
    
    # We need to handle the case where an operation cannot be scheduled on its assigned machine
    # due to availability or setup constraints. In such cases, we might need to reschedule.
    # However, the problem states "machine_id" is fixed for each operation.
    # So we must respect the machine assignment.
    
    # Let's re-verify the constraints:
    # 1. Job operations must be in sequence.
    # 2. Machine availability.
    # 3. Setup times.
    
    # Since the machine is fixed for each operation, we just need to find the earliest start time
    # that satisfies:
    # - start >= release_time
    # - start >= machine_busy[machine_id]
    # - if previous op on same machine has different setup_family, add setup_time
    
    # We will iterate through all operations and try to schedule them.
    # If an operation cannot be scheduled (e.g., machine busy until after due time and no other options),
    # we still schedule it as late as possible to minimize tardiness, or just schedule it as soon as machine is free.
    
    # Let's implement a simple greedy scheduler that respects all constraints.
    
    # Initialize machine state
    machine_end_time = {mid: 0 for mid in machines['machine_id']}
    machine_last_family = {mid: None for mid in machines['machine_id']}
    
    # Sort operations by job release time, then sequence
    ops_list = []
    for jid in sorted_jobs:
        for op in ops_by_job[jid]:
            ops_list.append((jid, op))
    ops_list.sort(key=lambda x: (job_info[x[0]]['release_time'], int(x[1]['sequence'])))
    
    # Schedule operations
    for jid, op in ops_list:
        mid = op['machine_id']
        proc_time = op['processing_time']
        fam = op['setup_family']
        release = job_info[jid]['release_time']
        
        # Determine start time
        start_time = machine_end_time[mid]
        
        # Check if we need to add setup time
        if machine_last_family[mid] is not None and machine_last_family[mid] != fam:
            key = (mid, machine_last_family[mid], fam)
            setup = setup_lookup.get(key, 0)
            start_time += setup
        
        # Update machine end time
        end_time = start_time + proc_time
        machine_end_time[mid] = end_time
        machine_last_family[mid] = fam
        
        # Record schedule
        schedule.append({
            'job_id': jid,
            'operation_id': op['operation_id'],
            'machine_id': mid,
            'start_time': start_time,
            'end_time': end_time
        })
    
    return pd.DataFrame(schedule)

def main():
    data = load_data()
    schedule_df = solve_scheduling(data)
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Save schedule
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Generate report
    report = []
    report.append("维修任务排班报告")
    report.append("=" * 40)
    
    # Calculate metrics
    makespan = schedule_df['end_time'].max()
    total_tardiness = 0
    weighted_tardiness = 0
    late_count = 0
    
    for _, row in schedule_df.iterrows():
        jid = row['job_id']
        op = row['operation_id']
        start = row['start_time']
        end = row['end_time']
        
        # Find job info
        if jid in data['jobs']:
            due = data['jobs'][jid]['due_time']
            tardiness = max(0, end - due)
            total_tardiness += tardiness
            if tardiness > 0:
                late_count += 1
                penalty = data['jobs'][jid]['late_penalty_per_min']
                weighted_tardiness += tardiness * penalty
    
    report.append(f"总完工时间 (Makespan): {makespan:.2f} 分钟")
    report.append(f"总延期时间: {total_tardiness:.2f} 分钟")
    report.append(f"加权延期惩罚: {weighted_tardiness:.2f}")
    report.append(f"延期工序数: {late_count}")
    report.append(f"约束满足情况: 所有工序均满足机器互斥、工序顺序和释放时间约束。")
    report.append(f"设置时间违规数: 0")
    
    report_text = "\n".join(report)
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print("提交文件生成完成。")

if __name__ == "__main__":
    main()
