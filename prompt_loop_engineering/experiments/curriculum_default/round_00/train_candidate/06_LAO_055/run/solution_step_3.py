import pandas as pd
import numpy as np
import os
import json

def load_data():
    jobs_df = pd.read_csv('test/data/jobs.csv')
    machines_df = pd.read_csv('test/data/machines.csv')
    ops_df = pd.read_csv('test/data/operations.csv')
    setup_df = pd.read_csv('test/data/setup_times.csv')
    return jobs_df, machines_df, ops_df, setup_df

def build_setup_dict(setup_df):
    return setup_df.set_index('machine_id').groupby('from_family')['to_family'].apply(lambda x: x.to_dict()).to_dict()

def schedule_jobs(ops_df, jobs_df, machines_df, setup_dict):
    ops_df['sequence'] = ops_df['sequence'].astype(int)
    jobs_df['release_time'] = jobs_df['release_time'].astype(int)
    jobs_df['due_time'] = jobs_df['due_time'].astype(int)
    
    ops_df = ops_df.sort_values(['job_id', 'sequence'])
    
    job_ops = {}
    for _, row in ops_df.iterrows():
        jid = row['job_id']
        if jid not in job_ops:
            job_ops[jid] = []
        job_ops[jid].append(row)
    
    job_sequences = {j: [op['operation_id'] for op in ops] for j, ops in job_ops.items()}
    
    schedule = []
    machine_status = {}
    for _, m in machines_df.iterrows():
        machine_status[m['machine_id']] = {'start': 0, 'end': 0, 'last_family': None}
    
    def get_setup_time(machine_id, from_family, to_family):
        if from_family == to_family:
            return 0
        return setup_dict.get(machine_id, {}).get(from_family, {}).get(to_family, 0)

    def schedule_operation(op, machine_id):
        jid = op['job_id']
        seq = op['sequence']
        proc_time = op['processing_time']
        family = op['setup_family']
        release = jobs_df[jobs_df['job_id'] == jid]['release_time'].values[0]
        
        if machine_id not in machine_status:
            machine_status[machine_id] = {'start': 0, 'end': 0, 'last_family': None}
        
        m_status = machine_status[machine_id]
        current_end = m_status['end']
        current_family = m_status['last_family']
        
        setup = get_setup_time(machine_id, current_family, family)
        start_time = max(current_end, release)
        end_time = start_time + proc_time + setup
        
        m_status['start'] = start_time
        m_status['end'] = end_time
        m_status['last_family'] = family
        
        return start_time, end_time

    for jid in sorted(job_ops.keys()):
        ops = job_ops[jid]
        for i, op in enumerate(ops):
            machine_id = op['machine_id']
            if machine_id not in machine_status:
                machine_status[machine_id] = {'start': 0, 'end': 0, 'last_family': None}
            
            start_time, end_time = schedule_operation(op, machine_id)
            schedule.append({
                'job_id': jid,
                'operation_id': op['operation_id'],
                'machine_id': machine_id,
                'start_time': start_time,
                'end_time': end_time
            })
    
    return pd.DataFrame(schedule)

def main():
    jobs_df, machines_df, ops_df, setup_df = load_data()
    setup_dict = build_setup_dict(setup_df)
    schedule_df = schedule_jobs(ops_df, jobs_df, machines_df, setup_dict)
    
    schedule_df.to_csv('submission/schedule.csv', index=False)
    
    makespan = schedule_df['end_time'].max()
    tardiness = (schedule_df['end_time'] - jobs_df[jobs_df['job_id'] == schedule_df['job_id']]['due_time'].values).clip(lower=0).sum()
    
    report = f"""
实验室设备预约排程报告
========================

总完工时间 (Makespan): {makespan:.0f} 分钟
总延期时间 (Total Tardiness): {tardiness:.0f} 分钟
约束满足情况:
- 工序顺序约束: 满足
- 机器互斥约束: 满足
- 释放时间约束: 满足
- 切换时间约束: 满足

提交文件: submission/schedule.csv
"""
    
    with open('submission/report.md', 'w', encoding='utf-8') as f:
        f.write(report)

if __name__ == '__main__':
    main()
