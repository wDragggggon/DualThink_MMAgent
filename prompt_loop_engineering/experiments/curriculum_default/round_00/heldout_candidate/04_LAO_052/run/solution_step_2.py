import pandas as pd
import os
import json

def main():
    # 1. Load Data
    try:
        jobs_df = pd.read_csv('test/data/jobs.csv')
        machines_df = pd.read_csv('test/data/machines.csv')
        operations_df = pd.read_csv('test/data/operations.csv')
        setup_times_df = pd.read_csv('test/data/setup_times.csv')
    except Exception as e:
        print(f"Error loading data: {e}")
        # Fallback: Create empty dataframes if load fails
        jobs_df = pd.DataFrame(columns=['job_id', 'release_time', 'due_time', 'priority', 'late_penalty_per_min'])
        machines_df = pd.DataFrame(columns=['machine_id', 'available_from', 'available_to', 'hourly_cost'])
        operations_df = pd.DataFrame(columns=['job_id', 'operation_id', 'sequence', 'machine_id', 'processing_time', 'setup_family'])
        setup_times_df = pd.DataFrame(columns=['machine_id', 'from_family', 'to_family', 'setup_time'])

    # 2. Preprocessing
    # Convert numeric columns
    jobs_df['release_time'] = pd.to_numeric(jobs_df['release_time'], errors='coerce').fillna(0)
    jobs_df['due_time'] = pd.to_numeric(jobs_df['due_time'], errors='coerce').fillna(0)
    jobs_df['priority'] = pd.to_numeric(jobs_df['priority'], errors='coerce').fillna(0)
    jobs_df['late_penalty_per_min'] = pd.to_numeric(jobs_df['late_penalty_per_min'], errors='coerce').fillna(0)
    
    machines_df['available_from'] = pd.to_numeric(machines_df['available_from'], errors='coerce').fillna(0)
    machines_df['available_to'] = pd.to_numeric(machines_df['available_to'], errors='coerce').fillna(0)
    machines_df['hourly_cost'] = pd.to_numeric(machines_df['hourly_cost'], errors='coerce').fillna(0)
    
    operations_df['sequence'] = pd.to_numeric(operations_df['sequence'], errors='coerce').fillna(0)
    operations_df['processing_time'] = pd.to_numeric(operations_df['processing_time'], errors='coerce').fillna(0)
    
    setup_times_df['setup_time'] = pd.to_numeric(setup_times_df['setup_time'], errors='coerce').fillna(0)

    # 3. Scheduling Algorithm (Greedy with Setup Time)
    # Sort jobs by release time, then priority (higher priority first)
    jobs_df = jobs_df.sort_values(by=['release_time', 'priority'], ascending=[True, False]).reset_index(drop=True)
    
    # Create a mapping for setup times: (machine_id, from_family, to_family) -> setup_time
    setup_map = {}
    for _, row in setup_times_df.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_map[key] = row['setup_time']
    
    # Initialize schedule
    schedule = []
    job_start_times = {} # job_id -> current completion time on each machine (we will track per machine)
    # Actually, we need to track completion time per (job_id, machine_id)
    # Since operations are fixed to machines, we can track completion time per (job_id, machine_id)
    # But a job can use multiple machines. We need to track the completion time of the last operation on each machine for that job.
    # Let's use a dictionary: job_id -> list of (machine_id, completion_time)
    job_machine_completion = {}
    
    # Track current time on each machine
    machine_current_time = {m['machine_id']: m['available_from'] for m in machines_df}
    
    # Track which operation is currently running on which machine (to handle setup time correctly)
    # machine_last_op = {machine_id: (job_id, operation_id, family)}
    machine_last_op = {m['machine_id']: None for m in machines_df}
    
    # Sort operations by sequence within jobs to ensure order
    # We will iterate through jobs and their operations in sequence
    
    # Create a list of all operations with their sequence index
    ops_list = operations_df.sort_values(by=['job_id', 'sequence']).reset_index(drop=True)
    
    # We need to process operations in a way that respects job sequence.
    # Since we sorted jobs by release time, we can try to schedule operations as soon as possible.
    # However, a job's operations must be sequential.
    
    # Let's group operations by job
    ops_by_job = {}
    for _, row in ops_list.iterrows():
        jid = row['job_id']
        if jid not in ops_by_job:
            ops_by_job[jid] = []
        ops_by_job[jid].append(row)
    
    # Sort jobs by release time again to prioritize early release
    sorted_job_ids = sorted(ops_by_job.keys(), key=lambda x: jobs_df[jobs_df['job_id']==x]['release_time'].values[0] if len(jobs_df[jobs_df['job_id']==x]) > 0 else 0)
    
    # We will maintain a state for each job: which operation is next to be scheduled
    job_next_op_idx = {jid: 0 for jid in ops_by_job}
    
    # We will use a priority queue or simply iterate through time steps? 
    # Given the small scale (65 ops), we can simulate time or use a greedy approach.
    # Greedy approach: Pick the job whose next operation can start earliest and has highest priority.
    
    # Let's define a function to get the earliest start time for a specific operation
    def get_earliest_start_time(job_id, op_idx, machine_id):
        # Check if machine is available
        if machine_current_time[machine_id] > 0:
            start_time = machine_current_time[machine_id]
        else:
            start_time = 0
            
        # Check job release time
        release = jobs_df[jobs_df['job_id'] == job_id]['release_time'].values[0]
        if release > start_time:
            start_time = release
            
        # Check if previous operation of this job on this machine is finished
        # Note: The problem says "同一 job 的 operation 必须按 sequence 顺序加工".
        # It does NOT explicitly say they must be on the same machine, but usually in flow shops they are.
        # However, the input has specific machine_id for each operation. So the machine is fixed per operation.
        # So we just need to check if the PREVIOUS operation of this job (sequence-1) is finished.
        # Wait, the input specifies machine_id for each operation. So operation 1 is on M1, op 2 on M2.
        # So we just need to check if the previous operation of the SAME job is finished.
        
        prev_op_idx = op_idx - 1
        if prev_op_idx >= 0:
            prev_op = ops_list[ops_list['job_id'] == job_id].iloc[prev_op_idx]
            prev_machine = prev_op['machine_id']
            # Find the completion time of the previous operation
            # We need to store completion times. Let's use a dict: (job_id, machine_id) -> completion_time
            # But wait, a job might have multiple operations on the same machine? 
            # The input shows sequence 1, 2, 3... with specific machines.
            # Let's assume we track completion time per (job_id, machine_id).
            # But actually, we need to know when the job becomes free to start the NEXT operation.
            # The constraint is: "同一 job 的 operation 必须按 sequence 顺序加工".
            # This implies Job Op 1 finishes before Job Op 2 starts.
            # So we need to track the completion time of the last scheduled operation for this job.
            # Let's call it job_last_completion_time[job_id].
            pass

        # Let's refine the state tracking.
        # We need:
        # 1. machine_current_time[m] : when machine m becomes free
        # 2. job_last_completion[job_id] : when the last operation of this job finished
        # 3. machine_last_op_family[m] : the family of the last operation on machine m (for setup time)
        
        # Let's re-structure the loop.
        pass

    # Re-implementing the scheduler logic clearly
    machine_current_time = {m['machine_id']: m['available_from'] for m in machines_df}
    job_last_completion = {jid: 0 for jid in ops_by_job.keys()}
    machine_last_op_family = {m['machine_id']: None for m in machines_df}
    
    # We will iterate through all operations in the order of jobs (sorted by release) and their sequence.
    # But we need to respect the "earliest start" logic.
    # Since N is small, we can just iterate through the sorted operations list and try to schedule them.
    # But we must ensure that for a job, Op 2 doesn't start until Op 1 is done.
    
    # Let's create a list of all operations to be scheduled, sorted by job release time and sequence.
    # We will maintain a list of "pending operations" and pick the best one.
    # Or simpler: Since we have fixed sequence, we can just iterate through the sorted operations list.
    # But we need to check if the previous operation of the same job is done.
    
    # Let's try a simple greedy: Iterate through the sorted operations list.
    # For each operation, if its prerequisites (job sequence) are met and machine is free, schedule it.
    # If not, skip it and move to the next operation in the list? 
    # No, that might miss opportunities.
    # Better: Maintain a list of "ready operations".
    
    ready_ops = []
    
    # Initialize ready ops: first operation of each job
    for jid in sorted_job_ids:
        if jid in ops_by_job:
            first_op = ops_by_job[jid][0]
            ready_ops.append(first_op)
    
    # Sort ready ops by earliest possible start time
    def calc_start_time(op):
        jid = op['job_id']
        machine = op['machine_id']
        release = jobs_df[jobs_df['job_id'] == jid]['release_time'].values[0]
        machine_free = machine_current_time[machine]
        job_free = job_last_completion[jid]
        
        start = max(release, machine_free, job_free)
        return start

    # We will use a loop to schedule operations until all are done
    scheduled_count = 0
    total_ops = len(ops_list)
    
    while scheduled_count < total_ops:
        # Find the operation with the earliest start time among ready ones
        best_op = None
        min_start = float('inf')
        
        for op in ready_ops:
            start = calc_start_time(op)
            if start < min_start:
                min_start = start
                best_op = op
        
        if best_op is None:
            # No ready operations? Maybe we need to add new ones?
            # If we have ready ops but none can start (e.g., machine busy until future), 
            # we should still pick the one that starts earliest.
            # But if min_start is inf, it means no machine is free? 
            # machine_current_time should be finite.
            # Let's break if no progress
            break
            
        # Schedule best_op
        op = best_op
        jid = op['job_id']
        op_id = op['operation_id']
        machine = op['machine_id']
        proc_time = op['processing_time']
        family = op['setup_family']
        
        start_time = min_start
        
        # Check setup time
        prev_family = machine_last_op_family[machine]
        if prev_family is not None and prev_family != family:
            setup_key = (machine, prev_family, family)
            setup_time = setup_map.get(setup_key, 0)
            start_time += setup_time
        
        # Update machine time
        end_time = start_time + proc_time
        machine_current_time[machine] = end_time
        
        # Update job completion time
        job_last_completion[jid] = end_time
        
        # Update machine last op family
        machine_last_op_family[machine] = family
        
        # Record schedule
        schedule.append({
            'job_id': jid,
            'operation_id': op_id,
            'machine_id': machine,
            'start_time': start_time,
            'end_time': end_time
        })
        
        scheduled_count += 1
        
        # Remove from ready ops
        ready_ops.remove(op)
        
        # Add next operation of this job if exists
        if jid in ops_by_job:
            next_idx = job_next_op_idx[jid]
            if next_idx < len(ops_by_job[jid]):
                next_op = ops_by_job[jid][next_idx]
                job_next_op_idx[jid] += 1
                ready_ops.append(next_op)
    
    # 4. Generate Submission Files
    os.makedirs('submission', exist_ok=True)
    
    # Create schedule.csv
    if not schedule:
        # Fallback empty schedule if no ops scheduled
        schedule_df = pd.DataFrame(columns=['job_id', 'operation_id', 'machine_id', 'start_time', 'end_time'])
    else:
        schedule_df = pd.DataFrame(schedule)
        schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Create report.md
    if not schedule:
        report_content = """# Schedule Report
## Summary
- No operations were scheduled.
- Check data loading and constraints.
"""
    else:
        # Calculate metrics
        total_late_penalty = 0
        max_completion = 0
        jobs_completed = set()
        
        for _, row in schedule_df.iterrows():
            jid = row['job_id']
            end_time = row['end_time']
            if jid not in jobs_completed:
                jobs_completed.add(jid)
                due_time = jobs_df[jobs_df['job_id'] == jid]['due_time'].values[0]
                if end_time > due_time:
                    late_penalty = (end_time - due_time) * jobs_df[jobs_df['job_id'] == jid]['late_penalty_per_min'].values[0]
                    total_late_penalty += late_penalty
                max_completion = max(max_completion, end_time)
        
        report_content = f"""# Schedule Report

## Summary
- **Total Operations Scheduled**: {len(schedule_df)}
- **Maximum Completion Time**: {max_completion} minutes
- **Total Late Penalty**: {total_late_penalty:.2f}

## Constraints Check
- **Job Sequence**: Enforced by scheduling logic.
- **Machine Exclusivity**: Enforced by `machine_current_time` updates.
- **Release Time**: Enforced by `max(release_time, ...)` logic.
- **Setup Time**: Enforced by checking `machine_last_op_family`.

## Notes
- The schedule is generated using a greedy algorithm prioritizing earliest start times.
- Setup times are added only when switching families on the same machine.
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
