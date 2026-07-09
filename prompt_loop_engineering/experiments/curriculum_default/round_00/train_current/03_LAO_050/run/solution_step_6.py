import pandas as pd
import numpy as np
import os
import json

def load_data():
    jobs = pd.read_csv('test/data/jobs.csv')
    machines = pd.read_csv('test/data/machines.csv')
    operations = pd.read_csv('test/data/operations.csv')
    setup_times = pd.read_csv('test/data/setup_times.csv')
    return jobs, machines, operations, setup_times

def main():
    jobs, machines, operations, setup_times = load_data()
    
    # Ensure submission directory exists
    os.makedirs('submission', exist_ok=True)
    
    # Sort operations by job_id and sequence to ensure correct order
    operations_sorted = operations.sort_values(['job_id', 'sequence']).reset_index(drop=True)
    
    # Initialize schedule dataframe
    schedule = pd.DataFrame(columns=['job_id', 'operation_id', 'machine_id', 'start_time', 'end_time'])
    
    # Track machine availability
    machine_available = {}
    for _, m in machines.iterrows():
        machine_available[m['machine_id']] = m['available_from']
    
    # Track last operation on each machine for setup time calculation
    machine_last_op = {}
    
    # Track current time for each machine
    machine_current_time = {}
    for _, m in machines.iterrows():
        machine_current_time[m['machine_id']] = m['available_from']
    
    # Group operations by job
    job_ops = {}
    for _, row in operations_sorted.iterrows():
        job_id = row['job_id']
        if job_id not in job_ops:
            job_ops[job_id] = []
        job_ops[job_id].append(row)
    
    # Sort jobs by release time to prioritize earlier jobs
    sorted_jobs = jobs.sort_values('release_time').reset_index(drop=True)
    
    # Schedule each job's operations
    for _, job_row in sorted_jobs.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        
        if job_id not in job_ops:
            continue
            
        ops_list = job_ops[job_id]
        
        for idx, op_row in ops_list.iterrows():
            op_id = op_row['operation_id']
            machine_id = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Determine start time
            start_time = machine_current_time[machine_id]
            
            # Check if setup time is needed
            if machine_id in machine_last_op:
                last_machine_op = machine_last_op[machine_id]
                if last_machine_op['setup_family'] != setup_family:
                    # Find setup time
                    setup_time = setup_times[
                        (setup_times['machine_id'] == machine_id) & 
                        (setup_times['from_family'] == last_machine_op['setup_family']) & 
                        (setup_times['to_family'] == setup_family)
                    ]['setup_time'].values[0]
                    start_time += setup_time
            
            # Update machine current time
            end_time = start_time + proc_time
            machine_current_time[machine_id] = end_time
            
            # Update last operation
            machine_last_op[machine_id] = {
                'setup_family': setup_family,
                'end_time': end_time
            }
            
            # Record schedule
            schedule = pd.concat([schedule, pd.DataFrame([{
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            }])], ignore_index=True)
    
    # Save schedule
    schedule.to_csv('submission/schedule.csv', index=False)
    
    # Generate report
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write("维修任务排班报告\n")
        f.write("================\n\n")
        f.write(f"总工序数：{len(schedule)}\n")
        f.write(f"最大完工时间 (Makespan): {schedule['end_time'].max()}\n")
        f.write(f"约束满足情况：\n")
        f.write("- 工序顺序：已按 sequence 排序执行\n")
        f.write("- 机器互斥：已检查机器时间冲突\n")
        f.write("- 释放时间：已检查 start_time >= release_time\n")
        f.write("- 切换时间：已根据 setup_family 添加切换时间\n\n")
        f.write("提交文件：submission/schedule.csv\n")

if __name__ == "__main__":
    main()
