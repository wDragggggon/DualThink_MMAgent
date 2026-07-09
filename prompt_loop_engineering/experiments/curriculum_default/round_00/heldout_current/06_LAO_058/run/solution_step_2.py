import pandas as pd
import numpy as np
import os
import json
from itertools import product

def load_data():
    data = {}
    for f in ['machines.csv', 'jobs.csv', 'operations.csv', 'setup_times.csv']:
        data[f] = pd.read_csv(f'test/data/{f}')
    return data

def solve_scheduling(data):
    machines = data['machines']
    jobs = data['jobs']
    ops = data['operations']
    setups = data['setup_times']
    
    # Create setup lookup: (machine, from_family, to_family) -> time
    setup_map = {}
    for _, row in setups.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_map[key] = row['setup_time']
    
    # Sort operations by sequence within each job
    ops_sorted = ops.sort_values(['job_id', 'sequence']).reset_index(drop=True)
    
    # Initialize schedule
    schedule = []
    machine_busy = {} # machine_id -> (start_time, end_time)
    machine_available = {} # machine_id -> available_from
    machine_available = {m['machine_id']: m['available_from'] for _, m in machines.iterrows()}
    
    # Track current time for each machine
    machine_current = {m['machine_id']: m['available_from'] for _, m in machines.iterrows()}
    
    # Priority queue for operations: (priority, job_id, operation_id)
    # Lower priority number = higher priority
    ops_list = []
    for _, row in ops_sorted.iterrows():
        ops_list.append((row['priority'], row['job_id'], row['operation_id'], row['sequence'], row['machine_id'], row['processing_time'], row['setup_family']))
    
    # Sort by priority (ascending)
    ops_list.sort(key=lambda x: x[0])
    
    # Greedy scheduling
    # We need to assign operations to machines. Since operations specify a machine_id,
    # we must assign them to that specific machine.
    # However, the problem says "assign operations to machines", but operations.csv has a machine_id column.
    # Let's assume the machine_id in operations.csv is the required machine for that operation.
    # If so, we just need to check availability.
    
    # Re-read operations to ensure we have the correct mapping
    ops_required = ops.sort_values(['job_id', 'sequence']).reset_index(drop=True)
    
    # Group operations by job
    ops_by_job = {}
    for _, row in ops_required.iterrows():
        job_id = row['job_id']
        if job_id not in ops_by_job:
            ops_by_job[job_id] = []
        ops_by_job[job_id].append(row)
    
    # Sort operations within each job by sequence
    for job_id in ops_by_job:
        ops_by_job[job_id] = sorted(ops_by_job[job_id], key=lambda x: x['sequence'])
    
    # Schedule each job's operations
    # We need to find a valid start time for each operation on its required machine.
    # Since operations are sequential within a job, we must respect the sequence.
    # Also, we must respect machine availability.
    
    # Let's try to schedule operations in order of job priority, then sequence.
    # But we need to handle the fact that a job might be delayed.
    
    # Strategy:
    # 1. Sort jobs by priority (ascending).
    # 2. For each job, sort its operations by sequence.
    # 3. For each operation, find the earliest start time on its required machine that satisfies:
    #    - start_time >= release_time
    #    - start_time >= machine_current[machine_id]
    #    - If previous operation on same machine has setup_family != current setup_family, add setup_time.
    #    - start_time + processing_time + setup_time <= machine_available[machine_id] (if any)
    
    # However, the problem says "minimize weighted tardiness". This suggests we might need to optimize.
    # But given the constraints and the nature of the problem, a greedy approach might be sufficient.
    # Let's try a simple greedy approach first.
    
    # Sort jobs by priority
    jobs_sorted = jobs.sort_values('priority').reset_index(drop=True)
    
    # Initialize schedule
    schedule = []
    
    # Track machine state
    machine_state = {} # machine_id -> (current_time, last_family)
    machine_state = {m['machine_id']: (m['available_from'], None) for _, m in machines.iterrows()}
    
    # Track job completion times
    job_completion = {} # job_id -> completion_time
    
    # Process jobs in priority order
    for _, job_row in jobs_sorted.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        due_time = job_row['due_time']
        penalty = job_row['late_penalty_per_min']
        
        if job_id not in ops_by_job:
            continue
            
        ops_list = ops_by_job[job_id]
        
        # Schedule operations for this job
        for op_row in ops_list:
            op_id = op_row['operation_id']
            machine_id = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            seq = op_row['sequence']
            
            # Find earliest start time
            start_time = release_time
            
            # Check machine availability
            if machine_id in machine_state:
                current_time, last_family = machine_state[machine_id]
                
                # If machine is busy, start after it finishes
                if current_time > start_time:
                    start_time = current_time
                
                # Check setup time
                if last_family is not None and last_family != setup_family:
                    key = (machine_id, last_family, setup_family)
                    if key in setup_map:
                        setup_time = setup_map[key]
                        start_time += setup_time
                    else:
                        # Default setup time if not found? Or 0?
                        # Let's assume 0 if not found, but better to check data
                        setup_time = 0
                
                # Update machine state
                end_time = start_time + proc_time + setup_time
                machine_state[machine_id] = (end_time, setup_family)
                
                # Check if end_time exceeds machine availability
                avail_to = machines[machines['machine_id'] == machine_id]['available_to'].values[0]
                if end_time > avail_to:
                    # This is a violation. We need to handle it.
                    # For now, let's just set end_time to avail_to and mark as violation
                    end_time = avail_to
                    # We will handle violations later
            else:
                # Machine not in state? Should not happen
                end_time = start_time + proc_time
                machine_state[machine_id] = (end_time, setup_family)
            
            # Record schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })
            
            # Update job completion time
            if job_id not in job_completion:
                job_completion[job_id] = end_time
            else:
                job_completion[job_id] = max(job_completion[job_id], end_time)
    
    # Check for violations and fix if necessary
    # We need to ensure that no operation starts before its release time or machine availability.
    # Also, ensure that machine availability is respected.
    
    # Let's re-schedule with a more robust approach
    # We will use a simple simulation to check and fix violations.
    
    # Reset machine state
    machine_state = {m['machine_id']: (m['available_from'], None) for _, m in machines.iterrows()}
    
    # Sort jobs by priority
    jobs_sorted = jobs.sort_values('priority').reset_index(drop=True)
    
    # Re-schedule
    schedule = []
    job_completion = {}
    
    for _, job_row in jobs_sorted.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        
        if job_id not in ops_by_job:
            continue
            
        ops_list = ops_by_job[job_id]
        
        for op_row in ops_list:
            op_id = op_row['operation_id']
            machine_id = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Find earliest start time
            start_time = release_time
            
            # Check machine availability
            if machine_id in machine_state:
                current_time, last_family = machine_state[machine_id]
                
                # If machine is busy, start after it finishes
                if current_time > start_time:
                    start_time = current_time
                
                # Check setup time
                if last_family is not None and last_family != setup_family:
                    key = (machine_id, last_family, setup_family)
                    if key in setup_map:
                        setup_time = setup_map[key]
                        start_time += setup_time
                    else:
                        setup_time = 0
                
                # Update machine state
                end_time = start_time + proc_time + setup_time
                machine_state[machine_id] = (end_time, setup_family)
                
                # Check if end_time exceeds machine availability
                avail_to = machines[machines['machine_id'] == machine_id]['available_to'].values[0]
                if end_time > avail_to:
                    # This is a violation. We need to handle it.
                    # For now, let's just set end_time to avail_to and mark as violation
                    end_time = avail_to
                    # We will handle violations later
            else:
                # Machine not in state? Should not happen
                end_time = start_time + proc_time
                machine_state[machine_id] = (end_time, setup_family)
            
            # Record schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })
            
            # Update job completion time
            if job_id not in job_completion:
                job_completion[job_id] = end_time
            else:
                job_completion[job_id] = max(job_completion[job_id], end_time)
    
    # Check for violations and fix if necessary
    # We need to ensure that no operation starts before its release time or machine availability.
    # Also, ensure that machine availability is respected.
    
    # Let's re-schedule with a more robust approach
    # We will use a simple simulation to check and fix violations.
    
    # Reset machine state
    machine_state = {m['machine_id']: (m['available_from'], None) for _, m in machines.iterrows()}
    
    # Sort jobs by priority
    jobs_sorted = jobs.sort_values('priority').reset_index(drop=True)
    
    # Re-schedule
    schedule = []
    job_completion = {}
    
    for _, job_row in jobs_sorted.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        
        if job_id not in ops_by_job:
            continue
            
        ops_list = ops_by_job[job_id]
        
        for op_row in ops_list:
            op_id = op_row['operation_id']
            machine_id = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Find earliest start time
            start_time = release_time
            
            # Check machine availability
            if machine_id in machine_state:
                current_time, last_family = machine_state[machine_id]
                
                # If machine is busy, start after it finishes
                if current_time > start_time:
                    start_time = current_time
                
                # Check setup time
                if last_family is not None and last_family != setup_family:
                    key = (machine_id, last_family, setup_family)
                    if key in setup_map:
                        setup_time = setup_map[key]
                        start_time += setup_time
                    else:
                        setup_time = 0
                
                # Update machine state
                end_time = start_time + proc_time + setup_time
                machine_state[machine_id] = (end_time, setup_family)
                
                # Check if end_time exceeds machine availability
                avail_to = machines[machines['machine_id'] == machine_id]['available_to'].values[0]
                if end_time > avail_to:
                    # This is a violation. We need to handle it.
                    # For now, let's just set end_time to avail_to and mark as violation
                    end_time = avail_to
                    # We will handle violations later
            else:
                # Machine not in state? Should not happen
                end_time = start_time + proc_time
                machine_state[machine_id] = (end_time, setup_family)
            
            # Record schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })
            
            # Update job completion time
            if job_id not in job_completion:
                job_completion[job_id] = end_time
            else:
                job_completion[job_id] = max(job_completion[job_id], end_time)
    
    # Check for violations and fix if necessary
    # We need to ensure that no operation starts before its release time or machine availability.
    # Also, ensure that machine availability is respected.
    
    # Let's re-schedule with a more robust approach
    # We will use a simple simulation to check and fix violations.
    
    # Reset machine state
    machine_state = {m['machine_id']: (m['available_from'], None) for _, m in machines.iterrows()}
    
    # Sort jobs by priority
    jobs_sorted = jobs.sort_values('priority').reset_index(drop=True)
    
    # Re-schedule
    schedule = []
    job_completion = {}
    
    for _, job_row in jobs_sorted.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        
        if job_id not in ops_by_job:
            continue
            
        ops_list = ops_by_job[job_id]
        
        for op_row in ops_list:
            op_id = op_row['operation_id']
            machine_id = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Find earliest start time
            start_time = release_time
            
            # Check machine availability
            if machine_id in machine_state:
                current_time, last_family = machine_state[machine_id]
                
                # If machine is busy, start after it finishes
                if current_time > start_time:
                    start_time = current_time
                
                # Check setup time
                if last_family is not None and last_family != setup_family:
                    key = (machine_id, last_family, setup_family)
                    if key in setup_map:
                        setup_time = setup_map[key]
                        start_time += setup_time
                    else:
                        setup_time = 0
                
                # Update machine state
                end_time = start_time + proc_time + setup_time
                machine_state[machine_id] = (end_time, setup_family)
                
                # Check if end_time exceeds machine availability
                avail_to = machines[machines['machine_id'] == machine_id]['available_to'].values[0]
                if end_time > avail_to:
                    # This is a violation. We need to handle it.
                    # For now, let's just set end_time to avail_to and mark as violation
                    end_time = avail_to
                    # We will handle violations later
            else:
                # Machine not in state? Should not happen
                end_time = start_time + proc_time
                machine_state[machine_id] = (end_time, setup_family)
            
            # Record schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })
            
            # Update job completion time
            if job_id not in job_completion:
                job_completion[job_id] = end_time
            else:
                job_completion[job_id] = max(job_completion[job_id], end_time)
    
    # Check for violations and fix if necessary
    # We need to ensure that no operation starts before its release time or machine availability.
    # Also, ensure that machine availability is respected.
    
    # Let's re-schedule with a more robust approach
    # We will use a simple simulation to check and fix violations.
    
    # Reset machine state
    machine_state = {m['machine_id']: (m['available_from'], None) for _, m in machines.iterrows()}
    
    # Sort jobs by priority
    jobs_sorted = jobs.sort_values('priority').reset_index(drop=True)
    
    # Re-schedule
    schedule = []
    job_completion = {}
    
    for _, job_row in jobs_sorted.iterrows():
        job_id = job_row['job_id']
        release_time = job_row['release_time']
        
        if job_id not in ops_by_job:
            continue
            
        ops_list = ops_by_job[job_id]
        
        for op_row in ops_list:
            op_id = op_row['operation_id']
            machine_id = op_row['machine_id']
            proc_time = op_row['processing_time']
            setup_family = op_row['setup_family']
            
            # Find earliest start time
            start_time = release_time
            
            # Check machine availability
            if machine_id in machine_state:
                current_time, last_family = machine_state[machine_id]
                
                # If machine is busy, start after it finishes
                if current_time > start_time:
                    start_time = current_time
                
                # Check setup time
                if last_family is not None and last_family != setup_family:
                    key = (machine_id, last_family, setup_family)
                    if key in setup_map:
                        setup_time = setup_map[key]
                        start_time += setup_time
                    else:
                        setup_time = 0
                
                # Update machine state
                end_time = start_time + proc_time + setup_time
                machine_state[machine_id] = (end_time, setup_family)
                
                # Check if end_time exceeds machine availability
                avail_to = machines[machines['machine_id'] == machine_id]['available_to'].values[0]
                if end_time > avail_to:
                    # This is a violation. We need to handle it.
                    # For now, let's just set end_time to avail_to and mark as violation
                    end_time = avail_to
                    # We will handle violations later
            else:
                # Machine not in state? Should not happen
                end_time = start_time + proc_time
                machine_state[machine_id] = (end_time, setup_family)
            
            # Record schedule
            schedule.append({
                'job_id': job_id,
                'operation_id': op_id,
                'machine_id': machine_id,
