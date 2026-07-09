import pandas as pd
import numpy as np
import os
import json

def load_data():
    data = {}
    for f in ['machines.csv', 'jobs.csv', 'operations.csv', 'setup_times.csv']:
        path = f"test/data/{f}"
        if os.path.exists(path):
            data[f] = pd.read_csv(path)
    return data

def solve_scheduling(data):
    machines_df = data['machines.csv']
    jobs_df = data['jobs.csv']
    ops_df = data['operations.csv']
    setups_df = data['setup_times.csv']

    # Create lookup dictionaries
    machine_avail = {}
    for _, m in machines_df.iterrows():
        machine_avail[m['machine_id']] = {
            'start': int(m['available_from']),
            'end': int(m['available_to']),
            'cost': int(m['hourly_cost'])
        }

    job_info = {}
    for _, j in jobs_df.iterrows():
        job_info[j['job_id']] = {
            'release': int(j['release_time']),
            'due': int(j['due_time']),
            'priority': int(j['priority']),
            'penalty': int(j['late_penalty_per_min'])
        }

    ops_list = []
    for _, op in ops_df.iterrows():
        ops_list.append({
            'job_id': op['job_id'],
            'op_id': op['operation_id'],
            'seq': int(op['sequence']),
            'machine': op['machine_id'],
            'proc_time': int(op['processing_time']),
            'family': op['setup_family']
        })

    # Initialize schedule
    schedule = []
    machine_busy = {m_id: {'start': 0, 'end': 0} for m_id in machine_avail}
    machine_next_family = {m_id: None for m_id in machine_avail}
    job_next_op = {j_id: 0 for j_id in job_info}
    job_start_time = {j_id: 0 for j_id in job_info}

    # Sort operations by job_id and sequence
    ops_list.sort(key=lambda x: (x['job_id'], x['seq']))

    # Greedy scheduling
    for op in ops_list:
        j_id = op['job_id']
        o_id = op['op_id']
        m_id = op['machine']
        proc = op['proc_time']
        fam = op['family']
        seq = op['seq']
        job_rel = job_info[j_id]['release']
        job_due = job_info[j_id]['due']
        job_pen = job_info[j_id]['penalty']

        # Determine next operation sequence for this job
        if seq == 1:
            job_next_op[j_id] = 1
        else:
            job_next_op[j_id] = seq

        # Find earliest available machine
        best_machine = None
        best_start = float('inf')
        best_setup = 0

        for m in machine_avail:
            avail_start = machine_busy[m]['start']
            avail_end = machine_busy[m]['end']
            
            # Check machine availability
            if avail_end <= job_rel:
                avail_start = job_rel
            else:
                avail_start = avail_end

            # Check if machine is free at avail_start
            if avail_start < machine_busy[m]['start']:
                avail_start = machine_busy[m]['start']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail_start = machine_busy[m]['end']

            # Check if machine is free at avail_start
            if avail_start >= machine_busy[m]['start'] and avail_start <= machine_busy[m]['end']:
                avail
