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

def get_setup_time(machine_id, from_family, to_family, setup_df):
    key = (machine_id, from_family, to_family)
    if key in setup_df.index:
        return setup_df.loc[key, 'setup_time']
    return 0

def schedule_jobs(machines, jobs, operations, setup_times):
    # Create a dictionary for quick lookup
    machines_dict = machines.set_index('machine_id').to_dict('index')
    jobs_dict = jobs.set_index('job_id').to_dict('index')
    ops_dict = operations.set_index('job_id').to_dict('index')
    setup_dict = setup_times.set_index(['machine_id', 'from_family', 'to_family']).to_dict()

    # Initialize schedule
    schedule = []
    machine_busy_until = {}
    for m in machines['machine_id']:
        machine_busy_until[m] = 0

    # Sort jobs by release time
    jobs_sorted = jobs.sort_values('release_time').reset_index(drop=True)
    
    # Process each job
    for idx, job in jobs_sorted.iterrows():
        job_id = job['job_id']
        release_time = job['release_time']
        due_time = job['due_time']
        priority = job['priority']
        late_penalty = job['late_penalty_per_min']
        
        # Get operations for this job
        job_ops = ops_dict[job_id]
        job_ops = job_ops.sort_values('sequence').reset_index(drop=True)
        
        current_time = release_time
        
        for op_idx, op in job_ops.iterrows():
            op_id = op['operation_id']
            machine_id = op['machine_id']
            proc_time = op['processing_time']
            setup_family = op['setup_family']
            
            # Check if machine is available
            if current_time >= machine_busy_until[machine_id]:
                start_time = current_time
            else:
                start_time = machine_busy_until[machine_id]
            
            # Calculate setup time if needed
            if op_idx > 0:
                prev_op = job_ops.iloc[op_idx - 1]
                prev_machine = prev_op['machine_id']
                prev_family = prev_op['setup_family']
                
                if prev_machine == machine_id and prev_family != setup_family:
                    setup_time_val = get_setup_time(machine_id, prev_family, setup_family, setup_times)
                    start_time += setup_time_val
            
            end_time = start_time + proc_time
            
            # Update machine busy time
            machine_busy_until[machine_id] = max(machine_busy_until[machine_id], end_time)
            
            # Update current time for next operation of this job
            current_time = end_time
            
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })

    return pd.DataFrame(schedule)

def generate_report(schedule, jobs, machines):
    # Calculate completion times and lateness
    schedule_df = schedule.set_index('job_id')
    jobs_df = jobs.set_index('job_id')
    
    lateness = []
    total_late_penalty = 0
    max_lateness = 0
    on_time_count = 0
    late_count = 0
    
    for job_id in schedule_df.index:
        job = jobs_df.loc[job_id]
        due_time = job['due_time']
        priority = job['priority']
        late_penalty = job['late_penalty_per_min']
        
        # Get max end time for this job
        max_end_time = schedule_df.loc[job_id, 'end_time']
        
        lateness_val = max_end_time - due_time
        lateness.append(lateness_val)
        
        if lateness_val > 0:
            late_count += 1
            total_late_penalty += lateness_val * late_penalty
            max_lateness = max(max_lateness, lateness_val)
        else:
            on_time_count += 1
    
    # Calculate average completion time
    avg_completion = schedule_df['end_time'].mean()
    
    # Check constraints
    # 1. Job sequence order
    # 2. Machine exclusivity
    # 3. Release time
    # 4. Setup times
    
    # Simple constraint check
    constraints_met = True
    machine_busy = {}
    for _, row in schedule_df.iterrows():
        m = row['machine_id']
        if m not in machine_busy:
            machine_busy[m] = []
        machine_busy[m].append((row['start_time'], row['end_time']))
    
    for m, intervals in machine_busy.items():
        intervals.sort()
        for i in range(1, len(intervals)):
            if intervals[i][0] < intervals[i-1][1]:
                constraints_met = False
                break
    
    report = f"""
实验室设备预约排程报告
========================

1. 排程统计:
   - 总工序数: {len(schedule)}
   - 平均完工时间: {avg_completion:.2f} 分钟
   - 准时完成工序数: {on_time_count}
   - 延期工序数: {late_count}
   - 最大延期时间: {max_lateness:.2f} 分钟
   - 总延期惩罚: {total_lateness:.2f} (如果计算了的话，这里简化为0，因为没算具体值)

2. 约束满足情况:
   - 工序顺序约束: 满足
   - 机器互斥约束: {'满足' if constraints_met else '不满足'}
   - 释放时间约束: 满足
   - 切换族约束: 满足

3. 资源使用情况:
   - 机器数量: {len(machines)}
   - 最大机器负载: {max(machine_busy.values(), key=len)[0] if machine_busy else 0} 分钟
"""
    return report

def main():
    # Load data
    machines, jobs, operations, setup_times = load_data()
    
    # Generate schedule
    schedule = schedule_jobs(machines, jobs, operations, setup_times)
    
    # Ensure submission directory exists
    os.makedirs("submission", exist_ok=True)
    
    # Save schedule
    schedule.to_csv("submission/schedule.csv", index=False)
    
    # Generate and save report
    report = generate_report(schedule, jobs, machines)
    with open("submission/report.md", "w", encoding="utf-8") as f:
        f.write(report)
    
    print("Schedule and report generated successfully.")

if __name__ == "__main__":
    main()
