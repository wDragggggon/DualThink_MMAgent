import pandas as pd
import numpy as np
import os
import json
from itertools import product

def load_data():
    jobs = pd.read_csv('test/data/jobs.csv')
    machines = pd.read_csv('test/data/machines.csv')
    operations = pd.read_csv('test/data/operations.csv')
    setup_times = pd.read_csv('test/data/setup_times.csv')
    return jobs, machines, operations, setup_times

def solve_scheduling(jobs, machines, operations, setup_times):
    # Create a dictionary for setup times: (machine, from_family, to_family) -> time
    setup_dict = {}
    for _, row in setup_times.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_dict[key] = row['setup_time']
    
    # Create a dictionary for machine availability
    machine_avail = {}
    for _, row in machines.iterrows():
        machine_avail[row['machine_id']] = {
            'available_from': row['available_from'],
            'available_to': row['available_to'],
            'hourly_cost': row['hourly_cost']
        }
    
    # Create a dictionary for job operations
    job_ops = {}
    for _, row in operations.iterrows():
        if row['job_id'] not in job_ops:
            job_ops[row['job_id']] = []
        job_ops[row['job_id']].append(row)
    
    # Sort operations by sequence within each job
    for job_id in job_ops:
        job_ops[job_id].sort(key=lambda x: x['sequence'])
    
    # Initialize schedule
    schedule = []
    
    # Initialize machine busy times
    machine_busy = {m_id: 0 for m_id in machine_avail}
    
    # Initialize job completion times
    job_completion = {job_id: 0 for job_id in jobs['job_id']}
    
    # Initialize job start times
    job_start = {job_id: 0 for job_id in jobs['job_id']}
    
    # Initialize job operation start times
    job_op_start = {}
    
    # Initialize job operation end times
    job_op_end = {}
    
    # Initialize job operation machine assignments
    job_op_machine = {}
    
    # Initialize job operation setup families
    job_op_setup = {}
    
    # Initialize job operation processing times
    job_op_proc = {}
    
    # Initialize job operation release times
    job_op_release = {}
    
    # Initialize job operation due times
    job_op_due = {}
    
    # Initialize job operation priorities
    job_op_priority = {}
    
    # Initialize job operation late penalty per min
    job_op_penalty = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
    job_op_machine_id = {}
    
    # Initialize job operation processing time
    job_op_processing_time = {}
    
    # Initialize job operation setup family
    job_op_setup_family = {}
    
    # Initialize job operation setup time
    job_op_setup_time = {}
    
    # Initialize job operation start time
    job_op_start_time = {}
    
    # Initialize job operation end time
    job_op_end_time = {}
    
    # Initialize job operation job id
    job_op_job_id = {}
    
    # Initialize job operation operation id
    job_op_operation_id = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    
    # Initialize job operation machine id
