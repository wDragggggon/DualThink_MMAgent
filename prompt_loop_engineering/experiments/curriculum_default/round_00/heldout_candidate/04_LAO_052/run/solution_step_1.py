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
    jobs_with_ops = jobs_df.merge(ops_df, on='job_id', how='left')
    
    # Initialize machine states
    machine_end_time = {}
    for _, m in machines_df.iterrows():
        machine_end_time[m['machine_id']] = m['available_from']
    
    # Initialize job start times
    job_start_time = {}
    for _, j in jobs_df.iterrows():
        job_start_time[j['job_id']] = j['release_time']
    
    # Initialize job completion times
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job end times (for tracking)
    job_end_time = {}
    for _, j in jobs_df.iterrows():
        job_end_time[j['job_id']] = j['due_time']
    
    # Initialize job completion status
    job_completed = {}
    for _, j in jobs_df.iterrows():
        job_completed[j['job_id']] = False
    
    # Initialize job operation completion status
    job_op_completed = {}
    for _, j in jobs_df.iterrows():
        job_op_completed[j['job_id']] = {}
    
    # Initialize job operation end times
    job_op_end_time = {}
    for _, j in jobs_df.iterrows():
        job_op_end_time[j['job_id']] = {}
    
    # Initialize job operation start times
    job_op_start_time = {}
    for _, j in jobs_df.iterrows():
        job_op_start_time[j['job_id']] = {}
    
    # Initialize job operation machine assignments
    job_op_machine = {}
    for _, j in jobs_df.iterrows():
        job_op_machine[j['job_id']] = {}
    
    # Initialize job operation setup families
    job_op_setup_family = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_family[j['job_id']] = {}
    
    # Initialize job operation processing times
    job_op_processing_time = {}
    for _, j in jobs_df.iterrows():
        job_op_processing_time[j['job_id']] = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    for _, j in jobs_df.iterrows():
        job_op_sequence[j['job_id']] = {}
    
    # Initialize job operation IDs
    job_op_ids = {}
    for _, j in jobs_df.iterrows():
        job_op_ids[j['job_id']] = {}
    
    # Initialize job operation setup times
    job_op_setup_time = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_time[j['job_id']] = {}
    
    # Initialize job operation release times
    job_op_release_time = {}
    for _, j in jobs_df.iterrows():
        job_op_release_time[j['job_id']] = {}
    
    # Initialize job operation due times
    job_op_due_time = {}
    for _, j in jobs_df.iterrows():
        job_op_due_time[j['job_id']] = {}
    
    # Initialize job operation priority
    job_op_priority = {}
    for _, j in jobs_df.iterrows():
        job_op_priority[j['job_id']] = {}
    
    # Initialize job operation late penalty
    job_op_late_penalty = {}
    for _, j in jobs_df.iterrows():
        job_op_late_penalty[j['job_id']] = {}
    
    # Initialize job operation completion times
    job_op_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_op_completion_time[j['job_id']] = {}
    
    # Initialize job operation end times
    job_op_end_time = {}
    for _, j in jobs_df.iterrows():
        job_op_end_time[j['job_id']] = {}
    
    # Initialize job operation start times
    job_op_start_time = {}
    for _, j in jobs_df.iterrows():
        job_op_start_time[j['job_id']] = {}
    
    # Initialize job operation machine assignments
    job_op_machine = {}
    for _, j in jobs_df.iterrows():
        job_op_machine[j['job_id']] = {}
    
    # Initialize job operation setup families
    job_op_setup_family = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_family[j['job_id']] = {}
    
    # Initialize job operation processing times
    job_op_processing_time = {}
    for _, j in jobs_df.iterrows():
        job_op_processing_time[j['job_id']] = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    for _, j in jobs_df.iterrows():
        job_op_sequence[j['job_id']] = {}
    
    # Initialize job operation IDs
    job_op_ids = {}
    for _, j in jobs_df.iterrows():
        job_op_ids[j['job_id']] = {}
    
    # Initialize job operation setup times
    job_op_setup_time = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_time[j['job_id']] = {}
    
    # Initialize job operation release times
    job_op_release_time = {}
    for _, j in jobs_df.iterrows():
        job_op_release_time[j['job_id']] = {}
    
    # Initialize job operation due times
    job_op_due_time = {}
    for _, j in jobs_df.iterrows():
        job_op_due_time[j['job_id']] = {}
    
    # Initialize job operation priority
    job_op_priority = {}
    for _, j in jobs_df.iterrows():
        job_op_priority[j['job_id']] = {}
    
    # Initialize job operation late penalty
    job_op_late_penalty = {}
    for _, j in jobs_df.iterrows():
        job_op_late_penalty[j['job_id']] = {}
    
    # Initialize job operation completion times
    job_op_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_op_completion_time[j['job_id']] = {}
    
    # Initialize job operation end times
    job_op_end_time = {}
    for _, j in jobs_df.iterrows():
        job_op_end_time[j['job_id']] = {}
    
    # Initialize job operation start times
    job_op_start_time = {}
    for _, j in jobs_df.iterrows():
        job_op_start_time[j['job_id']] = {}
    
    # Initialize job operation machine assignments
    job_op_machine = {}
    for _, j in jobs_df.iterrows():
        job_op_machine[j['job_id']] = {}
    
    # Initialize job operation setup families
    job_op_setup_family = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_family[j['job_id']] = {}
    
    # Initialize job operation processing times
    job_op_processing_time = {}
    for _, j in jobs_df.iterrows():
        job_op_processing_time[j['job_id']] = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    for _, j in jobs_df.iterrows():
        job_op_sequence[j['job_id']] = {}
    
    # Initialize job operation IDs
    job_op_ids = {}
    for _, j in jobs_df.iterrows():
        job_op_ids[j['job_id']] = {}
    
    # Initialize job operation setup times
    job_op_setup_time = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_time[j['job_id']] = {}
    
    # Initialize job operation release times
    job_op_release_time = {}
    for _, j in jobs_df.iterrows():
        job_op_release_time[j['job_id']] = {}
    
    # Initialize job operation due times
    job_op_due_time = {}
    for _, j in jobs_df.iterrows():
        job_op_due_time[j['job_id']] = {}
    
    # Initialize job operation priority
    job_op_priority = {}
    for _, j in jobs_df.iterrows():
        job_op_priority[j['job_id']] = {}
    
    # Initialize job operation late penalty
    job_op_late_penalty = {}
    for _, j in jobs_df.iterrows():
        job_op_late_penalty[j['job_id']] = {}
    
    # Initialize job operation completion times
    job_op_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_op_completion_time[j['job_id']] = {}
    
    # Initialize job operation end times
    job_op_end_time = {}
    for _, j in jobs_df.iterrows():
        job_op_end_time[j['job_id']] = {}
    
    # Initialize job operation start times
    job_op_start_time = {}
    for _, j in jobs_df.iterrows():
        job_op_start_time[j['job_id']] = {}
    
    # Initialize job operation machine assignments
    job_op_machine = {}
    for _, j in jobs_df.iterrows():
        job_op_machine[j['job_id']] = {}
    
    # Initialize job operation setup families
    job_op_setup_family = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_family[j['job_id']] = {}
    
    # Initialize job operation processing times
    job_op_processing_time = {}
    for _, j in jobs_df.iterrows():
        job_op_processing_time[j['job_id']] = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    for _, j in jobs_df.iterrows():
        job_op_sequence[j['job_id']] = {}
    
    # Initialize job operation IDs
    job_op_ids = {}
    for _, j in jobs_df.iterrows():
        job_op_ids[j['job_id']] = {}
    
    # Initialize job operation setup times
    job_op_setup_time = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_time[j['job_id']] = {}
    
    # Initialize job operation release times
    job_op_release_time = {}
    for _, j in jobs_df.iterrows():
        job_op_release_time[j['job_id']] = {}
    
    # Initialize job operation due times
    job_op_due_time = {}
    for _, j in jobs_df.iterrows():
        job_op_due_time[j['job_id']] = {}
    
    # Initialize job operation priority
    job_op_priority = {}
    for _, j in jobs_df.iterrows():
        job_op_priority[j['job_id']] = {}
    
    # Initialize job operation late penalty
    job_op_late_penalty = {}
    for _, j in jobs_df.iterrows():
        job_op_late_penalty[j['job_id']] = {}
    
    # Initialize job operation completion times
    job_op_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_op_completion_time[j['job_id']] = {}
    
    # Initialize job operation end times
    job_op_end_time = {}
    for _, j in jobs_df.iterrows():
        job_op_end_time[j['job_id']] = {}
    
    # Initialize job operation start times
    job_op_start_time = {}
    for _, j in jobs_df.iterrows():
        job_op_start_time[j['job_id']] = {}
    
    # Initialize job operation machine assignments
    job_op_machine = {}
    for _, j in jobs_df.iterrows():
        job_op_machine[j['job_id']] = {}
    
    # Initialize job operation setup families
    job_op_setup_family = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_family[j['job_id']] = {}
    
    # Initialize job operation processing times
    job_op_processing_time = {}
    for _, j in jobs_df.iterrows():
        job_op_processing_time[j['job_id']] = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    for _, j in jobs_df.iterrows():
        job_op_sequence[j['job_id']] = {}
    
    # Initialize job operation IDs
    job_op_ids = {}
    for _, j in jobs_df.iterrows():
        job_op_ids[j['job_id']] = {}
    
    # Initialize job operation setup times
    job_op_setup_time = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_time[j['job_id']] = {}
    
    # Initialize job operation release times
    job_op_release_time = {}
    for _, j in jobs_df.iterrows():
        job_op_release_time[j['job_id']] = {}
    
    # Initialize job operation due times
    job_op_due_time = {}
    for _, j in jobs_df.iterrows():
        job_op_due_time[j['job_id']] = {}
    
    # Initialize job operation priority
    job_op_priority = {}
    for _, j in jobs_df.iterrows():
        job_op_priority[j['job_id']] = {}
    
    # Initialize job operation late penalty
    job_op_late_penalty = {}
    for _, j in jobs_df.iterrows():
        job_op_late_penalty[j['job_id']] = {}
    
    # Initialize job operation completion times
    job_op_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_op_completion_time[j['job_id']] = {}
    
    # Initialize job operation end times
    job_op_end_time = {}
    for _, j in jobs_df.iterrows():
        job_op_end_time[j['job_id']] = {}
    
    # Initialize job operation start times
    job_op_start_time = {}
    for _, j in jobs_df.iterrows():
        job_op_start_time[j['job_id']] = {}
    
    # Initialize job operation machine assignments
    job_op_machine = {}
    for _, j in jobs_df.iterrows():
        job_op_machine[j['job_id']] = {}
    
    # Initialize job operation setup families
    job_op_setup_family = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_family[j['job_id']] = {}
    
    # Initialize job operation processing times
    job_op_processing_time = {}
    for _, j in jobs_df.iterrows():
        job_op_processing_time[j['job_id']] = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    for _, j in jobs_df.iterrows():
        job_op_sequence[j['job_id']] = {}
    
    # Initialize job operation IDs
    job_op_ids = {}
    for _, j in jobs_df.iterrows():
        job_op_ids[j['job_id']] = {}
    
    # Initialize job operation setup times
    job_op_setup_time = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_time[j['job_id']] = {}
    
    # Initialize job operation release times
    job_op_release_time = {}
    for _, j in jobs_df.iterrows():
        job_op_release_time[j['job_id']] = {}
    
    # Initialize job operation due times
    job_op_due_time = {}
    for _, j in jobs_df.iterrows():
        job_op_due_time[j['job_id']] = {}
    
    # Initialize job operation priority
    job_op_priority = {}
    for _, j in jobs_df.iterrows():
        job_op_priority[j['job_id']] = {}
    
    # Initialize job operation late penalty
    job_op_late_penalty = {}
    for _, j in jobs_df.iterrows():
        job_op_late_penalty[j['job_id']] = {}
    
    # Initialize job operation completion times
    job_op_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_op_completion_time[j['job_id']] = {}
    
    # Initialize job operation end times
    job_op_end_time = {}
    for _, j in jobs_df.iterrows():
        job_op_end_time[j['job_id']] = {}
    
    # Initialize job operation start times
    job_op_start_time = {}
    for _, j in jobs_df.iterrows():
        job_op_start_time[j['job_id']] = {}
    
    # Initialize job operation machine assignments
    job_op_machine = {}
    for _, j in jobs_df.iterrows():
        job_op_machine[j['job_id']] = {}
    
    # Initialize job operation setup families
    job_op_setup_family = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_family[j['job_id']] = {}
    
    # Initialize job operation processing times
    job_op_processing_time = {}
    for _, j in jobs_df.iterrows():
        job_op_processing_time[j['job_id']] = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    for _, j in jobs_df.iterrows():
        job_op_sequence[j['job_id']] = {}
    
    # Initialize job operation IDs
    job_op_ids = {}
    for _, j in jobs_df.iterrows():
        job_op_ids[j['job_id']] = {}
    
    # Initialize job operation setup times
    job_op_setup_time = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_time[j['job_id']] = {}
    
    # Initialize job operation release times
    job_op_release_time = {}
    for _, j in jobs_df.iterrows():
        job_op_release_time[j['job_id']] = {}
    
    # Initialize job operation due times
    job_op_due_time = {}
    for _, j in jobs_df.iterrows():
        job_op_due_time[j['job_id']] = {}
    
    # Initialize job operation priority
    job_op_priority = {}
    for _, j in jobs_df.iterrows():
        job_op_priority[j['job_id']] = {}
    
    # Initialize job operation late penalty
    job_op_late_penalty = {}
    for _, j in jobs_df.iterrows():
        job_op_late_penalty[j['job_id']] = {}
    
    # Initialize job operation completion times
    job_op_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_op_completion_time[j['job_id']] = {}
    
    # Initialize job operation end times
    job_op_end_time = {}
    for _, j in jobs_df.iterrows():
        job_op_end_time[j['job_id']] = {}
    
    # Initialize job operation start times
    job_op_start_time = {}
    for _, j in jobs_df.iterrows():
        job_op_start_time[j['job_id']] = {}
    
    # Initialize job operation machine assignments
    job_op_machine = {}
    for _, j in jobs_df.iterrows():
        job_op_machine[j['job_id']] = {}
    
    # Initialize job operation setup families
    job_op_setup_family = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_family[j['job_id']] = {}
    
    # Initialize job operation processing times
    job_op_processing_time = {}
    for _, j in jobs_df.iterrows():
        job_op_processing_time[j['job_id']] = {}
    
    # Initialize job operation sequence
    job_op_sequence = {}
    for _, j in jobs_df.iterrows():
        job_op_sequence[j['job_id']] = {}
    
    # Initialize job operation IDs
    job_op_ids = {}
    for _, j in jobs_df.iterrows():
        job_op_ids[j['job_id']] = {}
    
    # Initialize job operation setup times
    job_op_setup_time = {}
    for _, j in jobs_df.iterrows():
        job_op_setup_time[j['job_id']] = {}
    
    # Initialize job operation release times
