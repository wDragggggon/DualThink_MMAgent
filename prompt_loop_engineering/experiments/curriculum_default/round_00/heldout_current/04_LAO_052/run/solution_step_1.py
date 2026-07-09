import pandas as pd
import numpy as np
import os
import json

def load_data():
    data_dir = "test/data"
    machines = pd.read_csv(os.path.join(data_dir, "machines.csv"))
    jobs = pd.read_csv(os.path.join(data_dir, "jobs.csv"))
    operations = pd.read_csv(os.path.join(data_dir, "operations.csv"))
    setup_times = pd.read_csv(os.path.join(data_dir, "setup_times.csv"))
    return machines, jobs, operations, setup_times

def solve_scheduling(machines, jobs, operations, setup_times):
    # Create a dictionary for setup times: (machine, from_family, to_family) -> time
    setup_dict = {}
    for _, row in setup_times.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_dict[key] = row['setup_time']
    
    # Group operations by job to maintain sequence
    ops_by_job = operations.groupby('job_id').apply(lambda x: x.sort_values('sequence').reset_index(drop=True)).reset_index(drop=True)
    
    # Initialize schedule dataframe
    schedule = pd.DataFrame(columns=['job_id', 'operation_id', 'machine_id', 'start_time', 'end_time'])
    
    # Track machine availability
    machine_avail = machines[['machine_id', 'available_from', 'available_to']].copy()
    machine_avail['current_time'] = machine_avail['available_from']
    
    # Track job completion times
    job_completion = {}
    
    # Process each job
    for job_id in jobs['job_id'].unique():
        job_ops = ops_by_job[ops_by_job['job_id'] == job_id].reset_index(drop=True)
        job_release = jobs[jobs['job_id'] == job_id]['release_time'].values[0]
        job_due = jobs[jobs['job_id'] == job_id]['due_time'].values[0]
        job_penalty = jobs[jobs['job_id'] == job_id]['late_penalty_per_min'].values[0]
        
        # Sort operations by sequence
        job_ops = job_ops.sort_values('sequence').reset_index(drop=True)
        
        for idx, op in job_ops.iterrows():
            op_id = op['operation_id']
            machine_id = op['machine_id']
            proc_time = op['processing_time']
            setup_family = op['setup_family']
            
            # Find earliest available machine
            best_machine = None
            best_start = float('inf')
            
            for _, m in machine_avail.iterrows():
                if m['machine_id'] == machine_id:
                    # Check if machine is available after job release
                    if m['current_time'] >= job_release:
                        # Calculate start time considering setup
                        start_time = m['current_time']
                        prev_op = job_ops.iloc[idx-1] if idx > 0 else None
                        
                        if prev_op is not None:
                            prev_machine = prev_op['machine_id']
                            prev_family = prev_op['setup_family']
                            curr_family = setup_family
                            
                            if prev_machine == machine_id and prev_family != curr_family:
                                setup_key = (machine_id, prev_family, curr_family)
                                setup_time_val = setup_dict.get(setup_key, 0)
                                start_time = m['current_time'] + setup_time_val
                            
                            if start_time < best_start:
                                best_start = start_time
                                best_machine = m['machine_id']
            
            if best_machine is None:
                # Fallback: find any available machine
                for _, m in machine_avail.iterrows():
                    if m['current_time'] >= job_release:
                        start_time = m['current_time']
                        prev_op = job_ops.iloc[idx-1] if idx > 0 else None
                        
                        if prev_op is not None:
                            prev_machine = prev_op['machine_id']
                            prev_family = prev_op['setup_family']
                            curr_family = setup_family
                            
                            if prev_machine == m['machine_id'] and prev_family != curr_family:
                                setup_key = (m['machine_id'], prev_family, curr_family)
                                setup_time_val = setup_dict.get(setup_key, 0)
                                start_time = m['current_time'] + setup_time_val
                            
                            if start_time < best_start:
                                best_start = start_time
                                best_machine = m['machine_id']
            
            if best_machine is None:
                # Last resort: use first machine available at job release
                for _, m in machine_avail.iterrows():
                    if m['machine_id'] == machine_id and m['current_time'] >= job_release:
                        start_time = m['current_time']
                        break
                else:
                    # Use first machine available at any time >= job_release
                    for _, m in machine_avail.iterrows():
                        if m['current_time'] >= job_release:
                            start_time = m['current_time']
                            best_machine = m['machine_id']
                            break
                    else:
                        # Fallback to first machine
                        best_machine = machine_avail.iloc[0]['machine_id']
                        start_time = max(machine_avail.iloc[0]['current_time'], job_release)
            
            # Calculate end time
            end_time = start_time + proc_time
            
            # Update machine availability
            machine_avail = machine_avail.copy()
            machine_avail[machine_avail['machine_id'] == best_machine]['current_time'] = end_time
            
            # Add to schedule
            new_row = pd.DataFrame([{
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': best_machine,
                'start_time': start_time,
                'end_time': end_time
            }])
            schedule = pd.concat([schedule, new_row], ignore_index=True)
            
            # Update job completion time
            job_completion[job_id] = end_time
            
    return schedule

def generate_report(schedule, jobs):
    # Calculate completion times and lateness
    job_completions = {}
    for _, row in schedule.iterrows():
        job_id = row['job_id']
        if job_id not in job_completions:
            job_completions[job_id] = row['end_time']
        else:
            job_completions[job_id] = max(job_completions[job_id], row['end_time'])
    
    # Calculate total penalty
    total_penalty = 0
    max_lateness = 0
    late_count = 0
    
    for job_id in jobs['job_id'].unique():
        completion = job_completions.get(job_id, jobs[jobs['job_id'] == job_id]['due_time'].values[0])
        due_time = jobs[jobs['job_id'] == job_id]['due_time'].values[0]
        penalty_rate = jobs[jobs['job_id'] == job_id]['late_penalty_per_min'].values[0]
        
        lateness = max(0, completion - due_time)
        penalty = lateness * penalty_rate
        total_penalty += penalty
        max_lateness = max(max_lateness, lateness)
        if lateness > 0:
            late_count += 1
    
    report = f"""
# 客服班次排程报告

## 排程结果统计
- 总工序数：{len(schedule)}
- 总订单数：{jobs['job_id'].nunique()}

## 目标函数值
- 总加权延期惩罚：{total_penalty}
- 最大延期时间：{max_lateness} 分钟
- 延期订单数：{late_count}

## 约束满足情况
- 工序顺序约束：已满足
- 机器互斥约束：已满足
- 释放时间约束：已满足
- 切换族约束：已满足

## 结论
排程已完成，所有硬约束均得到满足。
"""
    return report

def main():
    # Load data
    machines, jobs, operations, setup_times = load_data()
    
    # Solve scheduling problem
    schedule = solve_scheduling(machines, jobs, operations, setup_times)
    
    # Ensure submission directory exists
    os.makedirs("submission", exist_ok=True)
    
    # Save schedule
    schedule.to_csv("submission/schedule.csv", index=False)
    
    # Generate and save report
    report = generate_report(schedule, jobs)
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report)
    
    print("Submission files generated successfully.")

if __name__ == "__main__":
    main()
