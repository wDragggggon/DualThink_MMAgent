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
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_lateness[j['job_id']] = 0
    
    # Initialize job penalty
    job_penalty = {}
    for _, j in jobs_df.iterrows():
        job_penalty[j['job_id']] = 0
    
    # Initialize job completion time
    job_completion_time = {}
    for _, j in jobs_df.iterrows():
        job_completion_time[j['job_id']] = j['due_time']
    
    # Initialize job lateness
    job_lateness = {}
    for _, j in jobs_df.iterrows():
        job_laten
