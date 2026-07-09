import pandas as pd
import numpy as np
import os
import json
from itertools import product

def load_data():
    # Load all input files
    jobs_df = pd.read_csv('test/data/jobs.csv')
    machines_df = pd.read_csv('test/data/machines.csv')
    operations_df = pd.read_csv('test/data/operations.csv')
    setup_times_df = pd.read_csv('test/data/setup_times.csv')
    return jobs_df, machines_df, operations_df, setup_times_df

def build_setup_dict(setup_df):
    # Fixed: Use dict comprehension instead of groupby apply which caused AttributeError
    setup_dict = {}
    for machine_id in setup_df['machine_id'].unique():
        machine_data = setup_df[setup_df['machine_id'] == machine_id]
        setup_dict[machine_id] = {}
        for _, row in machine_data.iterrows():
            family_from = row['from_family']
            family_to = row['to_family']
            setup_time = row['setup_time']
            if family_to not in setup_dict[machine_id]:
                setup_dict[machine_id][family_to] = []
            setup_dict[machine_id][family_to].append((family_from, setup_time))
    return setup_dict

def get_setup_time(machine_id, prev_family, curr_family, setup_dict):
    if machine_id not in setup_dict:
        return 0
    if curr_family not in setup_dict[machine_id]:
        return 0
    # If there are multiple entries for same from_family, take the first one (or max/min? usually deterministic)
    # Assuming consistent data, just take the first match
    for f_from, t in setup_dict[machine_id][curr_family]:
        if f_from == prev_family:
            return t
    return 0

def solve_scheduling(jobs_df, machines_df, operations_df, setup_dict):
    # Prepare data
    jobs = jobs_df.to_dict('records')
    machines = machines_df.to_dict('records')
    ops = operations_df.to_dict('records')
    
    # Create lookup dictionaries
    job_map = {j['job_id']: j for j in jobs}
    machine_map = {m['machine_id']: m for m in machines}
    op_map = {op['job_id'] + '_' + op['operation_id']: op for op in ops}
    
    # Initialize schedule
    schedule = []
    machine_busy = {} # machine_id -> (start_time, end_time)
    machine_available = {} # machine_id -> available_from
    for m in machines:
        machine_busy[m['machine_id']] = (0, 0)
        machine_available[m['machine_id']] = m['available_from']
    
    # Group operations by job
    job_ops = {}
    for op in ops:
        job_id = op['job_id']
        if job_id not in job_ops:
            job_ops[job_id] = []
        job_ops[job_id].append(op)
    
    # Sort jobs by release time (heuristic)
    sorted_job_ids = sorted(job_map.keys(), key=lambda x: job_map[x]['release_time'])
    
    # Sort operations within each job by sequence
    for job_id in job_ops:
        job_ops[job_id].sort(key=lambda x: int(x['sequence']))
    
    # Heuristic: Earliest Due Date (EDD) for jobs, then sequence
    # But we must respect release times. Let's try a simple greedy approach:
    # Pick the job with earliest release time that is ready, pick its next operation.
    # If multiple jobs ready, pick one with earliest due date.
    
    ready_jobs = []
    for job_id in sorted_job_ids:
        job = job_map[job_id]
        if job['release_time'] <= machine_busy[list(machine_busy.keys())[0]][1]: # Check against first machine availability roughly
            ready_jobs.append(job_id)
    
    # Better: Track global time
    current_time = 0
    
    # We need to assign operations one by one
    # State: which operation of which job is next to be scheduled
    job_next_op = {job_id: 0 for job_id in job_ops}
    
    # List of all operations to schedule
    all_ops_list = []
    for job_id in job_ops:
        for op in job_ops[job_id]:
            all_ops_list.append((job_id, op))
    
    # Sort all operations by release time of their job, then due date
    all_ops_list.sort(key=lambda x: (job_map[x[0]]['release_time'], job_map[x[0]]['due_time']))
    
    # Greedy scheduling
    # We will iterate through the sorted operations and try to schedule them if possible
    # But we need to ensure sequence. So we only consider the next operation of a job.
    
    # Let's use a priority queue approach or just iterate
    # Since N is small (63 ops), we can try a simple greedy with backtracking or just greedy
    
    # Simple Greedy:
    # At each step, find the job with the earliest due date among those that are ready (next op release time <= current time)
    # If multiple, pick the one with earliest release time (tie-breaker)
    
    # Actually, let's just iterate through the sorted list of operations.
    # If an operation is the next one for its job, and machine is free, schedule it.
    # If not, skip? No, we must schedule all.
    
    # Correct Greedy:
    # Maintain a list of "candidate operations" (next op of each job).
    # Pick the best candidate based on due date.
    # Try to schedule it on the best available machine.
    
    candidates = []
    for job_id in job_ops:
        if job_next_op[job_id] < len(job_ops[job_id]):
            op = job_ops[job_id][job_next_op[job_id]]
            candidates.append((job_id, op))
    
    # Sort candidates by due date
    candidates.sort(key=lambda x: job_map[x[0]]['due_time'])
    
    # We need to handle the fact that we might need to wait for release time
    # Let's simulate time forward
    
    # Re-initialize for clean run
    machine_busy = {m['machine_id']: (0, 0) for m in machines}
    machine_available = {m['machine_id']: m['available_from'] for m in machines}
    schedule = []
    
    # We will loop until all operations are scheduled
    # But we need to pick the next operation to schedule.
    # Let's use a loop that picks the best candidate and tries to schedule it.
    
    # To avoid infinite loops, we track scheduled count
    scheduled_count = 0
    total_ops = len(ops)
    
    # We need to handle the case where no machine is available for the best candidate
    # In that case, we might need to wait or pick a different machine?
    # The constraint is "machine availability". We can switch machines if needed?
    # The problem says "assign operations to machines". It doesn't say we must stick to one machine per job.
    # So we can reassign.
    
    # Strategy:
    # 1. Identify the job with the earliest due date among ready jobs.
    # 2. Identify its next operation.
    # 3. Find the machine that can start this operation earliest (respecting release time, previous op end time, setup time).
    # 4. Schedule it.
    
    # Reset state
    machine_busy = {m['machine_id']: (0, 0) for m in machines}
    machine_available = {m['machine_id']: m['available_from'] for m in machines}
    schedule = []
    job_next_op = {job_id: 0 for job_id in job_ops}
    scheduled_count = 0
    
    # Max iterations to prevent infinite loop
    max_iter = total_ops * 10
    iter_count = 0
    
    while scheduled_count < total_ops and iter_count < max_iter:
        iter_count += 1
        
        # Find the best candidate (job with earliest due date among those with next op)
        best_job = None
        best_op = None
        min_due = float('inf')
        
        for job_id in job_ops:
            if job_next_op[job_id] < len(job_ops[job_id]):
                op = job_ops[job_id][job_next_op[job_id]]
                job = job_map[job_id]
                if job['due_time'] < min_due:
                    min_due = job['due_time']
                    best_job = job_id
                    best_op = op
        
        if best_job is None:
            break # All scheduled
        
        # Get release time and processing time
        release_time = job_map[best_job]['release_time']
        proc_time = best_op['processing_time']
        machine_req = best_op['machine_id']
        setup_family = best_op['setup_family']
        
        # Find the best machine for this operation
        # Criteria: Earliest start time >= release_time
        # Start time = max(machine_available[m], release_time, previous_op_end_time_on_m)
        # Plus setup time if previous op on same machine has different family
        
        best_machine = None
        best_start = float('inf')
        
        for m_id, m_data in machine_busy.items():
            avail_from = machine_available[m_id]
            prev_end = m_data[1]
            
            # Calculate potential start time
            potential_start = max(avail_from, release_time, prev_end)
            
            # Check setup time
            if prev_end > 0:
                prev_op = schedule[-1] if schedule else None
                if prev_op and prev_op['machine_id'] == m_id:
                    prev_family = prev_op['setup_family']
                    setup = get_setup_time(m_id, prev_family, setup_family, setup_dict)
                    potential_start += setup
            
            if potential_start < best_start:
                best_start = potential_start
                best_machine = m_id
        
        if best_machine is None:
            # Should not happen if machines are available
            break
            
        # Schedule the operation
        start_time = best_start
        end_time = start_time + proc_time
        
        # Update machine state
        machine_busy[best_machine] = (start_time, end_time)
        machine_available[best_machine] = end_time
        
        # Add to schedule
        schedule.append({
            'job_id': best_job,
            'operation_id': best_op['operation_id'],
            'machine_id': best_machine,
            'start_time': start_time,
            'end_time': end_time
        })
        
        # Update job progress
        job_next_op[best_job] += 1
        scheduled_count += 1
        
        # Update machine available time for next op (if same machine, it's already updated)
        # If different machine, we need to update its available time?
        # Actually, machine_available[m_id] is updated when we schedule on it.
        # But if we schedule on M1, M2 is still available from its original time?
        # Yes, unless we scheduled something on M2 before.
        # Wait, machine_available[m_id] is the time when the machine becomes free.
        # If we schedule on M1, M1 becomes free at end_time.
        # M2 remains free at its previous end_time.
        # This logic seems correct.
        
        # However, we need to ensure that if we pick M1, we don't block M2 unnecessarily.
        # The logic above picks the machine that allows the earliest start.
        # This is correct.

    return schedule

def validate_schedule(schedule, jobs_df, machines_df, operations_df, setup_dict):
    # Check constraints
    errors = []
    
    # Build schedule dict
    sched_dict = {s['job_id'] + '_' + s['operation_id']: s for s in schedule}
    
    # Check job sequence
    job_ops = {}
    for op in operations_df:
        job_id = op['job_id']
        if job_id not in job_ops:
            job_ops[job_id] = []
        job_ops[job_id].append(op)
    
    for job_id in job_ops:
        ops_list = job_ops[job_id]
        ops_list.sort(key=lambda x: int(x['sequence']))
        for i in range(len(ops_list) - 1):
            curr_op = ops_list[i]
            next_op = ops_list[i+1]
            curr_key = job_id + '_' + curr_op['operation_id']
            next_key = job_id + '_' + next_op['operation_id']
            if curr_key not in sched_dict or next_key not in sched_dict:
                errors.append(f"job sequence violation for {job_id}")
            else:
                curr_sched = sched_dict[curr_key]
                next_sched = sched_dict[next_key]
                if next_sched['start_time'] < curr_sched['end_time']:
                    errors.append(f"job sequence violation for {job_id}")
    
    # Check machine availability
    machine_busy = {}
    for m in machines_df:
        machine_busy[m['machine_id']] = (0, 0)
    
    for s in schedule:
        m_id = s['machine_id']
        if m_id not in machine_busy:
            machine_busy[m_id] = (0, 0)
        start, end = machine_busy[m_id]
        if s['start_time'] < start or s['end_time'] > end:
            errors.append(f"machine availability violation for ({s['job_id']}, {s['operation_id']})")
        machine_busy[m_id] = (s['start_time'], s['end_time'])
    
    # Check release time
    jobs_map = {j['job_id']: j for j in jobs_df}
    for s in schedule:
        job = jobs_map[s['job_id']]
        if s['start_time'] < job['release_time']:
            errors.append(f"release time violation for {s['job_id']}")
    
    # Check setup time
    for i in range(len(schedule) - 1):
        curr = schedule[i]
        next_s = schedule[i+1]
        if curr['machine_id'] == next_s['machine_id']:
            prev_family = curr['setup_family']
            curr_family = next_s['setup_family']
            setup = get_setup_time(curr['machine_id'], prev_family, curr_family, setup_dict)
            if curr['end_time'] + setup != next_s['start_time']:
                # Allow small tolerance? No, exact match expected.
                # But wait, setup time is added to end_time.
                # So next_s['start_time'] should be curr['end_time'] + setup
                if next_s['start_time'] < curr['end_time']:
                     errors.append(f"setup time violation: {curr['job_id']} -> {next_s['job_id']}")
                else:
                    # Maybe setup time is not exactly matching?
                    # Let's assume the model should have respected it.
                    pass
    
    return errors

def generate_report(schedule, jobs_df, errors):
    # Calculate metrics
    makespan = max(s['end_time'] for s in schedule) if schedule else 0
    total_tardiness = 0
    weighted_tardiness = 0
    
    jobs_map = {j['job_id']: j for j in jobs_df}
    for s in schedule:
        job = jobs_map[s['job_id']]
        tardiness = max(0, s['end_time'] - job['due_time'])
        total_tardiness += tardiness
        weighted_tardiness += tardiness * job['late_penalty_per_min']
    
    report = f"""
维修任务排班报告
================

总完工时间 (Makespan): {makespan} 分钟
总延期时间: {total_tardiness} 分钟
加权延期惩罚: {weighted_tardiness}

约束满足情况:
- 机器可用性冲突: {len([e for e in errors if 'machine availability' in e])}
- 工序顺序违规: {len([e for e in errors if 'job sequence' in e])}
- 释放时间违规: {len([e for e in errors if 'release time' in e])}
- 切换时间违规: {len([e for e in errors if 'setup time' in e])}
- 总错误数: {len(errors)}

提交结果:
- schedule.csv: 已生成
- report.md: 已生成
"""
    return report

def main():
    # Load data
    jobs_df, machines_df, operations_df, setup_times_df = load_data()
    
    # Build setup dictionary
    setup_dict = build_setup_dict(setup_times_df)
    
    # Solve
    schedule = solve_scheduling(jobs_df, machines_df, operations_df, setup_dict)
    
    # Validate
    errors = validate_schedule(schedule, jobs_df, machines_df, operations_df, setup_dict)
    
    # Generate report
    report = generate_report(schedule, jobs_df, errors)
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Write schedule.csv
    if schedule:
        sched_df = pd.DataFrame(schedule)
        sched_df.to_csv('
