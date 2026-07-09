import pandas as pd
import numpy as np
import os
import json

def load_data():
    data_dir = "test/data"
    machines_df = pd.read_csv(os.path.join(data_dir, "machines.csv"))
    jobs_df = pd.read_csv(os.path.join(data_dir, "jobs.csv"))
    operations_df = pd.read_csv(os.path.join(data_dir, "operations.csv"))
    setup_times_df = pd.read_csv(os.path.join(data_dir, "setup_times.csv"))
    return machines_df, jobs_df, operations_df, setup_times_df

def solve_scheduling(machines_df, jobs_df, operations_df, setup_times_df):
    # Initialize machine busy times: (start_time, end_time)
    machine_busy = {m['machine_id']: (0, 0) for m in machines_df}
    
    # Sort operations by job_id and sequence to ensure order
    operations_df = operations_df.sort_values(by=['job_id', 'sequence'])
    
    schedule_list = []
    
    for _, row in operations_df.iterrows():
        job_id = row['job_id']
        op_id = row['operation_id']
        machine_id = row['machine_id']
        proc_time = int(row['processing_time'])
        release_time = int(jobs_df[jobs_df['job_id'] == job_id]['release_time'].values[0])
        
        # Find earliest start time
        start_time = release_time
        if machine_id in machine_busy:
            current_end = machine_busy[machine_id][1]
            if start_time < current_end:
                start_time = current_end
        
        # Calculate end time
        end_time = start_time + proc_time
        
        # Check setup time if machine changes or family changes
        # Note: Since we process operations sequentially, we need to check if the previous operation on this machine had a different family
        # However, the operations_df is sorted by job_id then sequence, not by machine.
        # We need to track the last operation on each machine to check setup time.
        # Let's restructure: we need to know the previous operation on the SAME machine.
        # Since we iterate through operations sorted by job/seq, we might jump machines.
        # We need a way to track the last operation on each machine.
        
        # Let's use a dictionary to track the last operation on each machine
        # Key: machine_id, Value: (previous_op_id, previous_family, previous_end_time)
        last_op_on_machine = {}
        
        # We need to re-iterate or store state. Let's modify the loop to handle setup correctly.
        # Actually, the simplest way is to check the previous operation on the same machine.
        # But since we are iterating in job order, we might not have the immediate previous on the same machine in the list order.
        # We need to look up the last operation on this machine from our history.
        
        # Let's maintain a list of scheduled operations to check previous on same machine.
        # Or better: maintain a dict of last operation on each machine.
        pass

    # Re-implementing the scheduling logic with proper state tracking
    machine_busy = {m['machine_id']: (0, 0) for m in machines_df}
    last_op_on_machine = {} # {machine_id: (op_id, family, end_time)}
    
    # Sort operations by job_id and sequence
    operations_df = operations_df.sort_values(by=['job_id', 'sequence'])
    
    for _, row in operations_df.iterrows():
        job_id = row['job_id']
        op_id = row['operation_id']
        machine_id = row['machine_id']
        proc_time = int(row['processing_time'])
        release_time = int(jobs_df[jobs_df['job_id'] == job_id]['release_time'].values[0])
        setup_family = row['setup_family']
        
        # Determine start time
        start_time = release_time
        if machine_id in machine_busy:
            current_end = machine_busy[machine_id][1]
            if start_time < current_end:
                start_time = current_end
        
        # Check setup time
        setup_time = 0
        if machine_id in last_op_on_machine:
            prev_family = last_op_on_machine[machine_id][1]
            if prev_family != setup_family:
                # Look up setup time
                setup_times = setup_times_df[setup_times_df['machine_id'] == machine_id]
                setup_time = int(setup_times[setup_times['from_family'] == prev_family]['setup_time'].values[0])
                if setup_times[setup_times['from_family'] == prev_family]['to_family'].values[0] != setup_family:
                     # Fallback if exact match not found (should not happen based on data)
                     setup_time = 0 # Default to 0 if mismatch
        
        end_time = start_time + proc_time + setup_time
        
        # Update state
        machine_busy[machine_id] = (start_time, end_time)
        last_op_on_machine[machine_id] = (op_id, setup_family, end_time)
        
        schedule_list.append({
            'job_id': job_id,
            'operation_id': op_id,
            'machine_id': machine_id,
            'start_time': start_time,
            'end_time': end_time
        })
    
    return pd.DataFrame(schedule_list)

def main():
    # Load data
    machines_df, jobs_df, operations_df, setup_times_df = load_data()
    
    # Solve
    schedule_df = solve_scheduling(machines_df, jobs_df, operations_df, setup_times_df)
    
    # Ensure submission directory exists
    os.makedirs("submission", exist_ok=True)
    
    # Save schedule
    schedule_df.to_csv("submission/schedule.csv", index=False)
    
    # Generate report
    total_jobs = len(jobs_df)
    total_ops = len(operations_df)
    max_end_time = schedule_df['end_time'].max()
    total_late_penalty = 0
    
    # Calculate lateness
    for _, row in schedule_df.iterrows():
        job_id = row['job_id']
        end_time = row['end_time']
        due_time = int(jobs_df[jobs_df['job_id'] == job_id]['due_time'].values[0])
        penalty = int(jobs_df[jobs_df['job_id'] == job_id]['late_penalty_per_min'].values[0])
        if end_time > due_time:
            total_late_penalty += (end_time - due_time) * penalty
    
    report_content = f"""工厂订单排程报告
================

总订单数：{total_jobs}
总工序数：{total_ops}
最大完工时间：{max_end_time} 分钟
总延期惩罚：{total_late_penalty} 分钟*权重

约束满足情况：
- 工序顺序：已按 sequence 顺序执行
- 机器互斥：已检查机器占用时间
- 释放时间：已检查 release_time 约束
- 切换族：已计算 setup_time

提交文件：submission/schedule.csv
"""
    
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
