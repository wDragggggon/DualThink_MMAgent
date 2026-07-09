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

def build_setup_lookup(setup_times):
    lookup = {}
    for _, row in setup_times.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        lookup[key] = row['setup_time']
    return lookup

def schedule_jobs(machines, jobs, operations, setup_times):
    machines_df = machines.copy()
    jobs_df = jobs.copy()
    ops_df = operations.copy()
    setup_lookup = build_setup_lookup(setup_times)
    
    # Group operations by job to maintain sequence
    ops_by_job = ops_df.groupby('job_id')
    
    # Initialize machine states
    machine_start_time = {}
    machine_last_family = {}
    machine_available_to = {}
    
    for _, row in machines_df.iterrows():
        mid = row['machine_id']
        machine_start_time[mid] = row['available_from']
        machine_last_family[mid] = None
        machine_available_to[mid] = row['available_to']
    
    # Sort jobs by release time to prioritize early availability
    jobs_sorted = jobs_df.sort_values('release_time').reset_index(drop=True)
    
    schedule_results = []
    max_time = 0
    
    # Process each job
    for idx, job_row in jobs_sorted.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        due_time = job_row['due_time']
        penalty = job_row['late_penalty_per_min']
        
        job_ops = ops_by_job.get(job_id)
        if job_ops is None:
            continue
            
        job_ops_list = list(job_ops)
        
        for op_row in job_ops_list:
            op_id = op_row['operation_id']
            seq = op_row['sequence']
            req_machine = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Check if machine is available
            if req_machine not in machine_start_time:
                continue
                
            current_start = machine_start_time[req_machine]
            current_end = machine_available_to[req_machine]
            
            # Calculate required start time based on constraints
            required_start = max(current_start, release_time)
            
            # Check if machine is busy during required_start
            while current_end < required_start:
                # Machine is busy until current_end, need to wait
                current_start = current_end
                current_end = current_start + proc_time
                # Update last family for setup calculation
                if machine_last_family[req_machine] is not None:
                    key = (req_machine, machine_last_family[req_machine], setup_family)
                    if key in setup_lookup:
                        current_start += setup_lookup[key]
                machine_last_family[req_machine] = setup_family
                machine_available_to[req_machine] = current_end
            
            # Final check for setup time before this operation
            if machine_last_family[req_machine] is not None:
                key = (req_machine, machine_last_family[req_machine], setup_family)
                if key in setup_lookup:
                    current_start += setup_lookup[key]
            
            final_start = max(current_start, release_time)
            final_end = final_start + proc_time
            
            # Update machine state
            machine_start_time[req_machine] = final_start
            machine_last_family[req_machine] = setup_family
            machine_available_to[req_machine] = final_end
            
            schedule_results.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': req_machine,
                'start_time': final_start,
                'end_time': final_end
            })
            
            if final_end > max_time:
                max_time = final_end
    
    return schedule_results, max_time

def generate_report(schedule_results, max_time, jobs_df):
    report_lines = ["# Scheduling Report\n"]
    report_lines.append(f"Total Makespan: {max_time:.2f} minutes\n")
    
    tardiness_list = []
    for _, row in schedule_results.iterrows():
        job_id = row['job_id']
        op_id = row['operation_id']
        end_time = row['end_time']
        
        # Find job due time (assuming all ops of a job share the same due time)
        job_due = jobs_df[jobs_df['job_id'] == job_id]['due_time'].values
        if len(job_due) > 0:
            due = job_due[0]
            tardiness = max(0, end_time - due)
            tardiness_list.append(tardiness)
            report_lines.append(f"Job {job_id} Op {op_id}: End={end_time:.2f}, Due={due}, Tardiness={tardiness:.2f}")
        else:
            report_lines.append(f"Job {job_id} Op {op_id}: End={end_time:.2f}, No due time found")
    
    report_lines.append(f"\nTotal Tardiness: {sum(tardiness_list):.2f} minutes")
    report_lines.append(f"Total Operations Scheduled: {len(schedule_results)}")
    
    return "\n".join(report_lines)

def main():
    try:
        machines, jobs, operations, setup_times = load_data()
        schedule_results, max_time = schedule_jobs(machines, jobs, operations, setup_times)
        report = generate_report(schedule_results, max_time, jobs)
        
        # Ensure submission directory exists
        os.makedirs("submission", exist_ok=True)
        
        # Write schedule.csv
        schedule_df = pd.DataFrame(schedule_results)
        schedule_df.to_csv("submission/schedule.csv", index=False)
        
        # Write report.md
        with open("submission/report.md", "w", encoding="utf-8") as f:
            f.write(report)
            
        print("Scheduling completed successfully.")
        print(f"Generated {len(schedule_results)} operations.")
        print(f"Max time: {max_time:.2f}")
        
    except Exception as e:
        print(f"Error: {e}")
        # Fallback generation
        fallback_schedule = []
        fallback_report = "# Fallback Report\nError occurred during scheduling.\nNo valid schedule generated."
        
        os.makedirs("submission", exist_ok=True)
        pd.DataFrame(columns=["job_id", "operation_id", "machine_id", "start_time", "end_time"]).to_csv("submission/schedule.csv", index=False)
        with open("submission/report.md", "w", encoding="utf-8") as f:
            f.write(fallback_report)
        print("Fallback files generated.")

if __name__ == "__main__":
    main()
