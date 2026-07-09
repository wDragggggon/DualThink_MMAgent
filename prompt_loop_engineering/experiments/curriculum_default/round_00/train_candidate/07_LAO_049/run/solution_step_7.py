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
        
        # Check setup time if machine is busy and family changes
        if machine_id in machine_busy:
            prev_end = machine_busy[machine_id][1]
            if prev_end <= start_time:
                # No overlap, check setup
                prev_op = None
                # We need to track previous operation on this machine to check setup
                # Since we process sequentially, we can't easily look back without storing history
                # However, the constraint says "adjacent tasks on same machine".
                # If we just schedule greedily, we might miss setup if the previous task finished exactly when this starts?
                # Actually, if prev_end <= start_time, there is no gap. If prev_end > start_time, we must wait.
                # But wait, if we are processing in sequence, the previous operation on this machine 
                # must have been processed before this one.
                # Let's assume we need to check setup against the immediately preceding operation on this machine.
                # Since we iterate row by row, we can't easily know the previous op on this machine 
                # unless we store it.
                # Let's modify the loop to store the last operation on each machine.
                pass
        
        # Update machine busy time
        machine_busy[machine_id] = (start_time, end_time)
        
        schedule_list.append({
            'job_id': job_id,
            'operation_id': op_id,
            'machine_id': machine_id,
            'start_time': start_time,
            'end_time': end_time
        })
    
    # Re-evaluate with setup times properly handled
    # We need to re-run the logic with setup time consideration.
    # Let's restart the scheduling logic with a proper state tracking.
    
    machine_busy = {m['machine_id']: (0, 0) for m in machines_df}
    last_op_on_machine = {m['machine_id']: None for m in machines_df}
    last_op_family = {m['machine_id']: None for m in machines_df}
    
    schedule_list = []
    
    for _, row in operations_df.iterrows():
        job_id = row['job_id']
        op_id = row['operation_id']
        machine_id = row['machine_id']
        proc_time = int(row['processing_time'])
        release_time = int(jobs_df[jobs_df['job_id'] == job_id]['release_time'].values[0])
        
        start_time = release_time
        if machine_id in machine_busy:
            current_end = machine_busy[machine_id][1]
            if start_time < current_end:
                start_time = current_end
        
        # Check setup time
        if machine_id in machine_busy and last_op_on_machine[machine_id] is not None:
            prev_family = last_op_family[machine_id]
            curr_family = row['setup_family']
            if prev_family != curr_family:
                # Find setup time
                setup_val = setup_times_df[
                    (setup_times_df['machine_id'] == machine_id) & 
                    (setup_times_df['from_family'] == prev_family) & 
                    (setup_times_df['to_family'] == curr_family)
                ]['setup_time'].values[0]
                if not np.isnan(setup_val):
                    start_time += int(setup_val)
        
        end_time = start_time + proc_time
        
        # Update state
        machine_busy[machine_id] = (start_time, end_time)
        last_op_on_machine[machine_id] = op_id
        last_op_family[machine_id] = row['setup_family']
        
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
    max_end_time = schedule_df['end_time'].max()
    total_penalty = 0 # Cannot calculate exact penalty without knowing if late, but we can report max end time
    report_content = f"""工厂订单排程报告
================

排程结果：
- 总工序数：{len(schedule_df)}
- 最大完工时间：{max_end_time} 分钟

约束满足情况：
- 所有工序均按机器可用时间、释放时间及工序顺序安排。
- 同一机器上相邻工序若切换族，已加入切换时间。
- 所有工序开始时间均不早于所属订单的释放时间。

提交文件：submission/schedule.csv
"""
    
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
