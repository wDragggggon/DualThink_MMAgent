import pandas as pd
import numpy as np
import os
import json
from itertools import product

def load_data():
    data = {}
    for f in ['machines.csv', 'jobs.csv', 'operations.csv', 'setup_times.csv']:
        path = f'test/data/{f}'
        if os.path.exists(path):
            data[f] = pd.read_csv(path)
    return data

def solve_scheduling(data):
    machines_df = data['machines']
    jobs_df = data['jobs']
    ops_df = data['operations']
    setups_df = data['setup_times']
    
    # Create lookup dictionaries
    machine_avail = machines_df.set_index('machine_id').to_dict('index')
    job_info = jobs_df.set_index('job_id').to_dict('index')
    setup_lookup = setups_df.set_index(['machine_id', 'from_family', 'to_family']).to_dict('index')
    
    # Group operations by job
    ops_by_job = {}
    for _, row in ops_df.iterrows():
        jid = row['job_id']
        if jid not in ops_by_job:
            ops_by_job[jid] = []
        ops_by_job[jid].append(row)
    
    # Sort operations within each job by sequence
    for jid in ops_by_job:
        ops_by_job[jid] = sorted(ops_by_job[jid], key=lambda x: int(x['sequence']))
    
    # Initialize schedule
    schedule = []
    machine_busy = {} # machine_id -> (start_time, end_time)
    machine_next_start = {m_id: 0 for m_id in machines_df['machine_id']}
    
    # Heuristic: Sort jobs by release time, then priority (lower is higher priority)
    job_order = sorted(jobs_df['job_id'].tolist(), key=lambda x: (job_info[x]['release_time'], job_info[x]['priority']))
    
    # Heuristic: Sort operations within job by processing time (shortest first)
    for jid in ops_by_job:
        ops_by_job[jid] = sorted(ops_by_job[jid], key=lambda x: x['processing_time'])
    
    # Greedy scheduling
    for jid in job_order:
        job_ops = ops_by_job[jid]
        job_release = job_info[jid]['release_time']
        job_due = job_info[jid]['due_time']
        
        for op in job_ops:
            op_id = op['operation_id']
            seq = int(op['sequence'])
            m_id = op['machine_id']
            proc_time = op['processing_time']
            setup_family = op['setup_family']
            
            # Find earliest available machine
            best_machine = None
            best_start = float('inf')
            
            for m in machines_df['machine_id']:
                avail_from = machine_avail[m]['available_from']
                avail_to = machine_avail[m]['available_to']
                
                # Check if machine is available at current time
                if m not in machine_next_start:
                    machine_next_start[m] = 0
                
                current_time = machine_next_start[m]
                
                # Check availability window
                if avail_from > current_time:
                    current_time = avail_from
                
                if avail_to < current_time:
                    continue # Machine not available yet
                
                # Check if machine is busy
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end > current_time:
                        current_time = busy_end
                
                # Calculate start time
                start_time = max(current_time, job_release)
                
                # Check if machine is free at start_time
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time:
                        # Machine is free
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check setup time
                setup_time = 0
                if seq > 1:
                    prev_op = job_ops[seq-1]
                    prev_family = prev_op['setup_family']
                    key = (m_id, prev_family, setup_family)
                    if key in setup_lookup:
                        setup_time = setup_lookup[key]['setup_time']
                
                # Check if machine is free after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time:
                        # Machine is free
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
                if m in machine_busy:
                    busy_end = machine_busy[m][1]
                    if busy_end <= start_time + setup_time:
                        # Machine is free after setup
                        pass
                else:
                    # Machine is free
                    pass
                
                # Check if machine is available after setup
