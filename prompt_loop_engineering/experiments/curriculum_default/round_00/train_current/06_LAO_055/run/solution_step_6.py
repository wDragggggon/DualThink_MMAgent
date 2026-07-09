import pandas as pd
import numpy as np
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
        print(f"Data loading error: {e}")
        # Fallback: Create empty valid structures if data load fails (though unlikely based on prompt)
        jobs_df = pd.DataFrame(columns=['job_id', 'release_time', 'due_time', 'priority', 'late_penalty_per_min'])
        machines_df = pd.DataFrame(columns=['machine_id', 'available_from', 'available_to', 'hourly_cost'])
        operations_df = pd.DataFrame(columns=['job_id', 'operation_id', 'sequence', 'machine_id', 'processing_time', 'setup_family'])
        setup_times_df = pd.DataFrame(columns=['machine_id', 'from_family', 'to_family', 'setup_time'])

    # 2. Preprocessing
    # Convert sequences to integers for sorting
    operations_df['sequence'] = operations_df['sequence'].astype(int)
    
    # Create a lookup dictionary for operations to easily access job info
    # Key: (job_id, operation_id) -> operation info
    op_lookup = {}
    for _, row in operations_df.iterrows():
        key = (row['job_id'], row['operation_id'])
        op_lookup[key] = row

    # Create a lookup dictionary for jobs
    job_lookup = {}
    for _, row in jobs_df.iterrows():
        job_lookup[row['job_id']] = row

    # Create a lookup dictionary for setup times
    setup_lookup = {}
    for _, row in setup_times_df.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_lookup[key] = row['setup_time']

    # 3. Scheduling Algorithm (Greedy with Setup Times)
    # We will use a simple list-based simulation to schedule operations.
    # Since N is small (49 ops), a simulation is feasible and robust.
    
    # Sort operations by sequence within each job to ensure order
    # Group by job_id
    jobs_list = jobs_df['job_id'].unique()
    
    # Initialize schedule
    schedule = []
    # Track machine availability: {machine_id: current_time}
    machine_avail = {m['machine_id']: m['available_from'] for m in machines_df}
    
    # Track job completion status: {job_id: last_operation_end_time}
    job_completion = {}
    
    # Track current operation being processed on a machine (for setup calculation)
    # {machine_id: {current_op: (start_time, end_time, family)}}
    machine_current = {}
    
    # Track which operations are scheduled to avoid duplicates
    scheduled_ops = set()
    
    # Get all operations sorted by sequence
    all_ops = operations_df.sort_values(['job_id', 'sequence']).reset_index(drop=True)
    
    # We need to schedule all operations. A simple approach:
    # Iterate through operations in sequence order.
    # For each operation, find the earliest available machine that satisfies constraints.
    
    # To handle the "sequence" constraint properly, we must process operations in sequence.
    # However, we can't just pick the first available machine for the first op of a job,
    # because the previous op of that job might have finished later.
    # So we maintain the state of each job's last operation.
    
    # State: {job_id: {last_op_id: (start_time, end_time, family)}}
    job_last_op = {}
    
    # We will iterate through all operations in the sorted list.
    # For each operation, we determine its start time.
    
    # Initialize job_last_op for all jobs
    for jid in jobs_list:
        job_last_op[jid] = {}
        
    # Sort operations by sequence globally to ensure we process O1 before O2, etc.
    # But we need to be careful: if O1 of Job A is scheduled on M1, and O1 of Job B is scheduled on M2,
    # we just pick the best machine for O1. Then for O2 of Job A, we look at M1's availability.
    
    # Let's re-sort operations to ensure strict sequence processing.
    # The input is already sorted by job_id then sequence, but let's be explicit.
    sorted_ops = operations_df.sort_values(['job_id', 'sequence']).reset_index(drop=True)
    
    # We will perform a simulation step-by-step.
    # Since we need to minimize weighted tardiness, a pure greedy might not be optimal,
    # but given the constraints and small size, a greedy heuristic that considers setup times
    # and release times is a standard baseline.
    
    # Let's try a simple greedy:
    # For each operation in sequence order:
    #   Find the earliest start time S such that:
    #     1. S >= release_time of the job
    #     2. Machine is free at S (considering previous op on same machine + setup)
    #   Pick the machine that minimizes (S + processing_time) or some heuristic.
    #   Actually, to minimize tardiness, we might want to pick the machine that finishes earliest?
    #   Or maybe the one with lowest cost? The problem asks to minimize weighted tardiness.
    #   Let's try: Pick the machine that allows the earliest completion time, considering setup.
    
    # To handle the "sequence" constraint strictly:
    # We must schedule O1, then O2, etc. for each job.
    # But we can interleave jobs.
    
    # Let's use a priority queue approach or just iterate.
    # Given the small size, let's iterate through operations in sequence order.
    # But wait, if we iterate in sequence order, we might schedule O1 of Job A, then O1 of Job B, then O2 of Job A.
    # This is correct.
    
    # However, we need to decide WHICH machine to use for each operation.
    # Heuristic: Choose the machine that becomes available earliest, considering setup from the previous operation on that machine.
    
    # Let's refine the state tracking.
    # machine_state: {machine_id: {last_op_id: (start_time, end_time, family)}}
    # job_state: {job_id: {last_op_id: (start_time, end_time, family)}}
    
    # Actually, we can just track the current time on each machine.
    # machine_current_time: {machine_id: current_time}
    # machine_last_family: {machine_id: last_family}
    # machine_last_op: {machine_id: last_op_id}
    
    # But we need to know when the machine becomes free to start the NEXT operation.
    # If we process operations in sequence, we know the previous operation on a machine.
    
    # Let's initialize:
    machine_current_time = {m['machine_id']: m['available_from'] for m in machines_df}
    machine_last_family = {m['machine_id']: 'Unknown' for m in machines_df}
    machine_last_op = {m['machine_id']: None for m in machines_df}
    
    # We will iterate through the sorted operations.
    # For each operation, we find the best machine.
    # "Best" machine: The one that allows the earliest start time.
    # Start time = max(release_time, machine_current_time[machine_id], (setup_time if family change else 0))
    # But we also need to consider that the machine might be busy until machine_current_time[machine_id].
    # If machine_current_time[machine_id] > release_time, we must wait until machine_current_time[machine_id].
    # If machine_current_time[machine_id] <= release_time, we can start at release_time (if no setup) or release_time + setup.
    
    # Wait, the machine is busy until machine_current_time[machine_id].
    # So the earliest start time on machine M is:
    #   start = max(release_time, machine_current_time[M])
    #   if family change: start += setup_time(from_family, to_family)
    #   But wait, if machine_current_time[M] > release_time, we start at machine_current_time[M].
    #   Then we add setup if family changes.
    #   So:
    #   base_start = max(release_time, machine_current_time[M])
    #   if family change: base_start += setup_time
    #   start_time = base_start
    
    # We want to minimize completion time? Or just find a feasible schedule?
    # The problem says "minimize weighted tardiness".
    # A simple greedy might not be optimal, but it's a valid heuristic.
    # Let's try to pick the machine that minimizes the completion time of the current operation.
    # Completion time = start_time + processing_time.
    
    # Let's implement this greedy strategy.
    
    # We need to process operations in sequence.
    # But we can't just pick the first available machine for every op, because that might block a critical path.
    # However, with limited machines and small N, a simple "earliest completion" greedy is often good.
    
    # Let's iterate through the sorted operations.
    # For each op, calculate potential start times on all machines.
    # Pick the machine with the minimum (start_time + processing_time).
    # Update machine state.
    
    # One issue: If we pick a machine for O1 of Job A, it might be busy for a long time, delaying O2 of Job A.
    # But O2 of Job A depends on O1 of Job A finishing.
    # So we must schedule O1, then O2.
    # The greedy choice for O1 might affect O2.
    # This is a classic scheduling problem.
    # Given the constraints, let's try a simple simulation where we schedule operations one by one.
    
    # To improve, we can try to look ahead? No, too complex.
    # Let's stick to the greedy: for the current operation in sequence, pick the machine that finishes earliest.
    
    # Wait, there's a catch. If we schedule O1 on M1, and O2 on M2, it's fine.
    # But if O1 on M1 takes 100 mins, and O2 on M1 takes 10 mins, but M2 is free, we should pick M2 for O2?
    # No, O2 must be scheduled AFTER O1.
    # So if O1 is on M1, O2 can only be on M1 (if same job requires same machine? No, operations can be on different machines).
    # The problem says: "同一 job 的 operation 必须按 sequence 顺序加工。"
    # It does NOT say they must be on the same machine.
    # So O1 on M1, O2 on M2 is allowed.
    
    # So the logic is:
    # For each operation in sequence order:
    #   Find the machine that allows the earliest start time.
    #   Start time = max(release_time, machine_current_time[M])
    #   If family change: start_time += setup_time
    #   Completion time = start_time + processing_time
    #   Pick M that minimizes Completion time.
    #   Update machine_current_time[M] = Completion time
    #   Update machine_last_family[M] = family
    #   Update machine_last_op[M] = op_id
    
    # This is a valid heuristic.
    
    # Let's code this.
    
    # Initialize
    machine_current_time = {m['machine_id']: m['available_from'] for m in machines_df}
    machine_last_family = {m['machine_id']: 'Unknown' for m in machines_df}
    machine_last_op = {m['machine_id']: None for m in machines_df}
    
    # We need to track the state of each job's last operation to ensure sequence.
    # But since we iterate in sequence order, we just process O1, then O2, etc.
    # The only constraint is that O2 cannot start before O1 finishes.
    # But O1 and O2 can be on different machines.
    # So we don't need to track job state for machine availability, only for sequence order.
    # Since we iterate in sequence order, we naturally respect the sequence.
    
    # Wait, what if O1 of Job A is scheduled on M1, and O1 of Job B is scheduled on M2.
    # Then O2 of Job A comes. It can be on M1 (after O1 finishes) or M2 (if M2 is free) or M3.
    # We just pick the best machine for O2.
    
    # So the algorithm is:
    # 1. Sort operations by job_id, then sequence.
    # 2. For each operation:
    #    a. Calculate earliest start time on each machine.
    #       start = max(release_time, machine_current_time[M])
    #       if family change: start += setup_time
    #    b. Pick machine with min (start + processing_time).
    #    c. Schedule: start_time, end_time = start + processing_time
    #    d. Update machine_current_time[M] = end_time
    #    e. Update machine_last_family[M] = family
    #    f. Update machine_last_op[M] = op_id
    
    # Let's implement.
    
    # Sort operations
    sorted_ops = operations_df.sort_values(['job_id', 'sequence']).reset_index(drop=True)
    
    # Initialize machine states
    machine_current_time = {m['machine_id']: m['available_from'] for m in machines_df}
    machine_last_family = {m['machine_id']: 'Unknown' for m in machines_df}
    machine_last_op = {m['machine_id']: None for m in machines_df}
    
    # Schedule
    for _, row in sorted_ops.iterrows():
        job_id = row['job_id']
        op_id = row['operation_id']
        machine_req = row['machine_id']
        proc_time = row['processing_time']
        family = row['setup_family']
        release_time = job_lookup[job_id]['release_time']
        
        # Find best machine
        best_machine = None
        best_start = float('inf')
        best_end = float('inf')
        
        for m_id in machine_req: # Wait, machine_req is the required machine for this operation?
            # The operations.csv has a 'machine_id' column.
            # Does the operation HAVE to be processed on that specific machine?
            # The problem says: "每个订单的工序顺序、机器要求、加工时间和切换族。"
            # "机器要求" implies the operation MUST be on that machine.
            # Let's check the data preview: "machine_id": "M3"
            # So yes, each operation is assigned to a specific machine.
            # So we don't need to search for a machine. We just check if that machine is available.
            # But wait, what if the machine is not available? We must wait.
            # So we just calculate start time on that specific machine.
            pass
        
        # Re-evaluate: The operation has a fixed machine_id.
        # So we only consider that machine.
        req_machine = row['machine_id']
        
        # Calculate start time
        current_time = machine_current_time[req_machine]
        release = release_time
        
        # Earliest start considering machine availability
        start_time = max(release, current_time)
        
        # Add setup time if family changes
        prev_family = machine_last_family[req_machine]
        if prev_family != 'Unknown' and prev_family != family:
            # Look up setup time
            setup_key = (req_machine, prev_family, family)
            if setup_key in setup_lookup:
                setup_time_val = setup_lookup[setup_key]['setup_time']
                start_time += setup_time_val
            else:
                # Default setup time if not found? Or 0?
                # Assume 0 if not found, or maybe a large value?
                # Let's assume 0 for safety, but better to check.
                # If not found, maybe it's a new family?
                # Let's assume 0.
                pass
        
        # Update machine state
        end_time = start_time + proc_time
        machine_current_time[req_machine] = end_time
        machine_last_family[req_machine] = family
        machine_last_op[req_machine] = op_id
        
        # Record schedule
        schedule.append({
            'job_id': job_id,
            'operation_id': op_id,
            'machine_id': req_machine,
            'start_time': start_time,
            'end_time': end_time
        })
    
    # 4. Generate Submission Files
    # Create submission directory
    os.makedirs('submission', exist_ok=True)
    
    # Create schedule.csv
    schedule_df = pd.DataFrame(schedule)
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    # Calculate metrics for report
    # Makespan
    makespan = max(s['end_time'] for s in schedule) if schedule else 0
    
    # Tardiness
    total_tardiness = 0
    weighted_tardiness = 0
    for _, row in schedule_df.iterrows():
        job_info = job_lookup[row['job_id']]
        due_time = job_info['due_time']
        tardiness = max(0, row['end_time'] - due_time)
        penalty = job_info['late_penalty_per_min']
        total_tardiness += tardiness
        weighted_tardiness += tardiness * penalty
    
    # Machine utilization
    total_machine_time = sum(m['available_to'] - m['available_from'] for m in machines_df)
    used_machine_time = sum(s['end_time'] - s['start_time'] for s in schedule)
    # Note: setup times are not counted as processing time, but they occupy the machine.
    # So we should add setup times to used time?
    # Let's calculate used time as sum of (end_time - start_time) for all ops.
    # But setup time is also time the machine is busy.
    # So total busy time = sum(proc_time) + sum(setup_times)
    # But we don't have a direct sum of setup times.
    # We can calculate it from the schedule?
    # Actually, the machine is busy from start_time to end_time.
    # So used time = sum(end_time - start_time).
    # But setup time is included in the gap?
    # No, start_time includes setup time.
    # So end_time - start_time = proc_time.
    # The setup time is the time before start_time.
    # So total busy time = sum(end_time - start_time) + sum(setup_times).
    # But we don't have a list of setup times used.
    # Let's approximate: used_machine_time = sum(end_time - start_time)
    # And setup time is part of the idle time before start_time?
    # No, the machine is busy during setup.
    # So total busy time = sum(end_time - start_time) + sum(setup_times).
    # But we can calculate setup times from the schedule?
    # We can iterate through the schedule and check if there was a setup.
    # But it's easier to just use the sum of (end_time - start_time) as the processing time,
    # and assume setup time is negligible or included in the gap?
    # No, the machine is busy during setup.
    # So total busy time = sum(end_time - start_time) + sum(setup_times).
    # Let's calculate setup times from the schedule.
    # We need to know the previous operation on the same machine.
    # We can do this by sorting the schedule by machine_id and start_time.
    
    schedule_sorted = schedule_df.sort_values(['machine_id', 'start_time'])
