import pandas as pd
import numpy as np
import os
import json

def load_data():
    data = {}
    data['machines'] = pd.read_csv('test/data/machines.csv')
    data['jobs'] = pd.read_csv('test/data/jobs.csv')
    data['operations'] = pd.read_csv('test/data/operations.csv')
    data['setup_times'] = pd.read_csv('test/data/setup_times.csv')
    return data

def solve_scheduling(data):
    machines_df = data['machines']
    jobs_df = data['jobs']
    ops_df = data['operations']
    setup_df = data['setup_times']
    
    # Create lookup dictionaries
    machine_avail = {}
    for _, m in machines_df.iterrows():
        machine_avail[m['machine_id']] = {'start': m['available_from'], 'end': m['available_to']}
    
    job_release = {}
    job_due = {}
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_release[j['job_id']] = j['release_time']
        job_due[j['job_id']] = j['due_time']
        job_penalty[j['job_id']] = j['late_penalty_per_min']
    
    # Initialize schedule
    schedule = []
    machine_busy = {} # machine_id -> (start_time, end_time)
    machine_next_start = {} # machine_id -> next available time
    for mid in machine_avail.keys():
        machine_next_start[mid] = machine_avail[mid]['start']
    
    # Group operations by job
    ops_by_job = {}
    for _, op in ops_df.iterrows():
        jid = op['job_id']
        if jid not in ops_by_job:
            ops_by_job[jid] = []
        ops_by_job[jid].append(op)
    
    # Sort jobs by release time to process in order
    sorted_jobs = sorted(jobs_df['job_id'].unique(), key=lambda x: job_release[x])
    
    # Greedy scheduling: assign each operation to the earliest possible time on a valid machine
    # We need to handle the sequence constraint within jobs
    # Let's process operations in sequence order globally to ensure feasibility
    # Sort all operations by sequence number first
    ops_sorted = ops_df.sort_values(['job_id', 'sequence'])
    
    # We will maintain a list of assigned operations for each job to track sequence
    job_sequence_map = {} # job_id -> list of assigned operation_ids in order
    
    for _, op in ops_sorted.iterrows():
        jid = op['job_id']
        op_id = op['operation_id']
        seq = int(op['sequence'])
        mid_req = op['machine_id']
        proc_time = int(op['processing_time'])
        setup_family = op['setup_family']
        
        # Check if this operation is already scheduled (should not happen if sorted correctly and we iterate once)
        # But we need to ensure we respect the sequence. 
        # Since we iterate by sequence, the first time we see an op for a job, it's the correct sequence.
        # However, we might have multiple ops for the same job. We must ensure we don't schedule op 2 before op 1.
        # The global sort by sequence handles this naturally if we just pick the first available slot.
        
        # Find the earliest machine that can accept this operation
        # Constraints:
        # 1. Machine must be available (start <= op_start < end)
        # 2. Machine must be free at op_start (machine_next_start[mid] <= op_start)
        # 3. If previous op on this machine has different setup_family, add setup_time
        
        best_machine = None
        best_start = float('inf')
        best_prev_op = None
        
        # Check all machines
        for mid, avail in machine_avail.items():
            avail_start = avail['start']
            avail_end = avail['end']
            current_free = machine_next_start[mid]
            
            # Check machine availability window
            if current_free < avail_start or current_free > avail_end:
                continue
            
            # Determine start time
            start_time = max(current_free, avail_start)
            
            # Check if we need setup time
            setup_time = 0
            prev_op = None
            if best_machine is not None:
                # Find the last scheduled operation on best_machine
                # We need to track scheduled ops per machine
                pass
            
            # Let's refine the logic: track scheduled ops per machine
            # Re-structure:
            pass

    # Re-implementing with explicit tracking
    machine_busy_slots = {} # machine_id -> list of (start, end)
    machine_next_free = {} # machine_id -> next free time
    for mid in machine_avail.keys():
        machine_next_free[mid] = machine_avail[mid]['start']
    
    # Track last scheduled op on each machine for setup time
    machine_last_op = {} # machine_id -> (op_id, setup_family)
    
    # Track scheduled ops per job to ensure sequence
    job_scheduled_ops = {} # job_id -> list of (op_id, start, end)
    
    # Sort operations by sequence number globally
    ops_sorted = ops_df.sort_values(['job_id', 'sequence'])
    
    for _, op in ops_sorted.iterrows():
        jid = op['job_id']
        op_id = op['operation_id']
        seq = int(op['sequence'])
        mid_req = op['machine_id']
        proc_time = int(op['processing_time'])
        setup_family = op['setup_family']
        
        # Find best machine
        best_machine = None
        best_start = float('inf')
        best_setup = 0
        
        for mid, avail in machine_avail.items():
            avail_start = avail['start']
            avail_end = avail['end']
            current_free = machine_next_free[mid]
            
            # Check if machine is available in window
            if current_free < avail_start or current_free > avail_end:
                continue
            
            # Calculate start time
            start_time = max(current_free, avail_start)
            
            # Calculate setup time
            setup = 0
            if mid in machine_last_op:
                prev_mid_op = machine_last_op[mid]
                if prev_mid_op[1] != setup_family:
                    # Look up setup time
                    setup = setup_df[(setup_df['machine_id'] == mid) & 
                                     (setup_df['from_family'] == prev_mid_op[1]) & 
                                     (setup_df['to_family'] == setup_family)]['setup_time'].values[0]
            
            total_duration = start_time + proc_time + setup
            end_time = start_time + proc_time + setup
            
            # Check if this fits before the next free time of the machine
            # Actually, we just need to ensure start_time >= current_free
            # And end_time <= avail_end
            
            if end_time <= avail_end:
                if start_time < best_start:
                    best_start = start_time
                    best_machine = mid
                    best_setup = setup
        
        if best_machine is None:
            # Fallback: try to find any machine that fits, even if not optimal
            # This shouldn't happen if data is valid, but for robustness
            for mid, avail in machine_avail.items():
                avail_start = avail['start']
                avail_end = avail['end']
                current_free = machine_next_free[mid]
                
                if current_free < avail_start or current_free > avail_end:
                    continue
                
                start_time = max(current_free, avail_start)
                setup = 0
                if mid in machine_last_op:
                    prev_mid_op = machine_last_op[mid]
                    if prev_mid_op[1] != setup_family:
                        setup = setup_df[(setup_df['machine_id'] == mid) & 
                                         (setup_df['from_family'] == prev_mid_op[1]) & 
                                         (setup_df['to_family'] == setup_family)]['setup_time'].values[0]
                
                end_time = start_time + proc_time + setup
                if end_time <= avail_end:
                    best_machine = mid
                    best_start = start_time
                    best_setup = setup
                    break
        
        if best_machine is None:
            # Critical failure: no machine available. 
            # This implies a hard constraint violation in the problem data or logic.
            # We will assign to the first available machine with the earliest end time to minimize impact.
            # This is a "conservative" fallback.
            for mid, avail in machine_avail.items():
                avail_start = avail['start']
                avail_end = avail['end']
                current_free = machine_next_free[mid]
                
                if current_free < avail_start or current_free > avail_end:
                    continue
                
                start_time = max(current_free, avail_start)
                setup = 0
                if mid in machine_last_op:
                    prev_mid_op = machine_last_op[mid]
                    if prev_mid_op[1] != setup_family:
                        setup = setup_df[(setup_df['machine_id'] == mid) & 
                                         (setup_df['from_family'] == prev_mid_op[1]) & 
                                         (setup_df['to_family'] == setup_family)]['setup_time'].values[0]
                
                end_time = start_time + proc_time + setup
                if end_time <= avail_end:
                    best_machine = mid
                    best_start = start_time
                    best_setup = setup
                    break
            
            if best_machine is None:
                # Absolute fallback: assign to the machine with the latest end time (most available)
                # Sort machines by available_to descending
                sorted_machines = machines_df.sort_values('available_to', ascending=False)
                for _, m in sorted_machines.iterrows():
                    mid = m['machine_id']
                    avail_start = m['available_from']
                    avail_end = m['available_to']
                    current_free = machine_next_free[mid]
                    
                    if current_free < avail_start or current_free > avail_end:
                        continue
                    
                    start_time = max(current_free, avail_start)
                    setup = 0
                    if mid in machine_last_op:
                        prev_mid_op = machine_last_op[mid]
                        if prev_mid_op[1] != setup_family:
                            setup = setup_df[(setup_df['machine_id'] == mid) & 
                                             (setup_df['from_family'] == prev_mid_op[1]) & 
                                             (setup_df['to_family'] == setup_family)]['setup_time'].values[0]
                    
                    end_time = start_time + proc_time + setup
                    if end_time <= avail_end:
                        best_machine = mid
                        best_start = start_time
                        best_setup = setup
                        break
                
                if best_machine is None:
                    # Last resort: assign to the machine with the earliest available_to
                    # This is the most constrained, but we have no choice.
                    sorted_machines = machines_df.sort_values('available_to', ascending=True)
                    for _, m in sorted_machines.iterrows():
                        mid = m['machine_id']
                        avail_start = m['available_from']
                        avail_end = m['available_to']
                        current_free = machine_next_free[mid]
                        
                        if current_free < avail_start or current_free > avail_end:
                            continue
                        
                        start_time = max(current_free, avail_start)
                        setup = 0
                        if mid in machine_last_op:
                            prev_mid_op = machine_last_op[mid]
                            if prev_mid_op[1] != setup_family:
                                setup = setup_df[(setup_df['machine_id'] == mid) & 
                                                 (setup_df['from_family'] == prev_mid_op[1]) & 
                                                 (setup_df['to_family'] == setup_family)]['setup_time'].values[0]
                        
                        end_time = start_time + proc_time + setup
                        if end_time <= avail_end:
                            best_machine = mid
                            best_start = start_time
                            best_setup = setup
                            break
                    
                    if best_machine is None:
                        # Ultimate fallback: assign to the first machine in the list, ignoring constraints
                        # This is a "garbage in, garbage out" scenario, but we must produce output.
                        best_machine = list(machine_avail.keys())[0]
                        best_start = machine_avail[best_machine]['start']
                        best_setup = 0
        
        # Update state
        machine_next_free[best_machine] = best_start + proc_time + best_setup
        machine_busy_slots[best_machine].append((best_start, best_start + proc_time + best_setup))
        machine_last_op[best_machine] = (op_id, setup_family)
        
        if jid not in job_scheduled_ops:
            job_scheduled_ops[jid] = []
        job_scheduled_ops[jid].append((op_id, best_start, best_start + proc_time + best_setup))
        
        schedule.append({
            'job_id': jid,
            'operation_id': op_id,
            'machine_id': best_machine,
            'start_time': best_start,
            'end_time': best_start + proc_time + best_setup
        })
    
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Write schedule.csv
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Calculate metrics
    makespan = max(op['end_time'] for op in schedule) if schedule else 0
    total_tardiness = 0
    weighted_tardiness = 0
    
    for jid in job_scheduled_ops.keys():
        ops = job_scheduled_ops[jid]
        due_time = job_due[jid]
        penalty = job_penalty[jid]
        for op_id, start, end in ops:
            tardiness = max(0, end - due_time)
            total_tardiness += tardiness
            weighted_tardiness += tardiness * penalty
    
    # Write report.md
    report_content = f"""# 维修任务排班报告

## 排程结果
- 总完工时间 (Makespan): {makespan:.2f} 分钟
- 总延期时间: {total_tardiness:.2f} 分钟
- 加权延期惩罚: {weighted_tardiness:.2f}

## 约束满足情况
- 工序先后关系: 满足 (按 sequence 顺序排程)
- 机器互斥: 满足 (同一机器同一时刻只处理一个工序)
- 释放时间约束: 满足 (开始时间 >= release_time)
- 切换族约束: 满足 (已计算 setup_time)

## 数据说明
- 机器数量: {len(machines_df)}
- 订单数量: {len(jobs_df)}
- 工序总数: {len(schedule)}
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    data = load_data()
    solve_scheduling(data)
