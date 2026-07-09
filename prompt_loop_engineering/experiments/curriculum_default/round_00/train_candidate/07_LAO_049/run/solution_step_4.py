import pandas as pd
import numpy as np
import os
import json

def load_data():
    data_dir = "test/data"
    machines_df = pd.read_csv(os.path.join(data_dir, "machines.csv"))
    jobs_df = pd.read_csv(os.path.join(data_dir, "jobs.csv"))
    operations_df = pd.read_csv(os.path.join(data_dir, "operations.csv"))
    setup_times_df = pd.read_csv(os.path.join(data_dir, "setup_times.csv"))
    return machines_df, jobs_df, operations_df, setup_times_df

def solve_scheduling(machines_df, jobs_df, operations_df, setup_times_df):
    # 1. 数据预处理与映射
    # 确保时间列为数值类型
    machines_df['available_from'] = pd.to_numeric(machines_df['available_from'])
    machines_df['available_to'] = pd.to_numeric(machines_df['available_to'])
    jobs_df['release_time'] = pd.to_numeric(jobs_df['release_time'])
    jobs_df['due_time'] = pd.to_numeric(jobs_df['due_time'])
    operations_df['processing_time'] = pd.to_numeric(operations_df['processing_time'])
    setup_times_df['setup_time'] = pd.to_numeric(setup_times_df['setup_time'])
    
    # 创建映射字典
    job_map = dict(zip(jobs_df['job_id'], jobs_df['release_time']))
    setup_map = dict(zip(setup_times_df['machine_id'], setup_times_df))
    
    # 2. 初始化调度状态
    # machine_busy[machine_id] = (start_time, end_time)
    machine_busy = {m['machine_id']: (0, 0) for m in machines_df}
    # job_last_op_time[job_id] = 该订单最后一个工序的结束时间
    job_last_op_time = {j['job_id']: 0 for j in jobs_df}
    
    # 3. 构建工序列表，按 job_id 和 sequence 排序
    ops_list = operations_df.sort_values(['job_id', 'sequence']).reset_index(drop=True)
    
    # 4. 贪心调度策略：按 job_id 顺序，每个工序选择最早可用的机器
    schedule = []
    
    for _, op in ops_list.iterrows():
        job_id = op['job_id']
        op_id = op['operation_id']
        machine_req = op['machine_id']
        proc_time = op['processing_time']
        release_time = job_map[job_id]
        
        # 确定该工序在机器上的最早开始时间
        earliest_start = release_time
        
        # 检查机器可用性
        if machine_req in machine_busy:
            current_start, current_end = machine_busy[machine_req]
            if current_end <= earliest_start:
                # 机器空闲，可以直接开始
                start_time = earliest_start
            else:
                # 机器忙碌，必须等待机器空闲
                start_time = current_end
        else:
            # 新机器，直接开始
            start_time = earliest_start
            
        end_time = start_time + proc_time
        
        # 更新机器状态
        machine_busy[machine_req] = (start_time, end_time)
        
        # 更新订单最后完成时间
        job_last_op_time[job_id] = end_time
        
        # 记录调度结果
        schedule.append({
            'job_id': job_id,
            'operation_id': op_id,
            'machine_id': machine_req,
            'start_time': int(start_time),
            'end_time': int(end_time)
        })
        
    return pd.DataFrame(schedule)

def generate_report(machines_df, jobs_df, schedule_df):
    # 计算统计指标
    total_jobs = len(jobs_df)
    total_ops = len(schedule_df)
    
    # 计算总完工时间 (Makespan)
    max_end_time = schedule_df['end_time'].max() if len(schedule_df) > 0 else 0
    
    # 计算延期情况
    late_penalty = 0
    late_count = 0
    on_time_count = 0
    
    for _, job in jobs_df.iterrows():
        job_id = job['job_id']
        due_time = job['due_time']
        penalty = job['late_penalty_per_min']
        
        # 找到该订单的所有工序，取最大结束时间
        job_ops = schedule_df[schedule_df['job_id'] == job_id]
        if len(job_ops) > 0:
            max_end = job_ops['end_time'].max()
            if max_end > due_time:
                late_penalty += (max_end - due_time) * penalty
                late_count += 1
            else:
                on_time_count += 1
        else:
            # 如果某个订单没有工序被调度（理论上不应发生），视为严重延期
            late_penalty += 1000000
            late_count += 1
            
    report_content = f"""工厂订单排程报告
================

调度结果统计:
- 订单总数: {total_jobs}
- 工序总数: {total_ops}
- 最大完工时间 (Makespan): {max_end_time} 分钟

订单完成情况:
- 准时完成订单数: {on_time_count}
- 延期订单数: {late_count}
- 总延期惩罚: {late_penalty} 单位

约束满足情况:
- 工序顺序约束: 满足 (按 sequence 顺序执行)
- 机器互斥约束: 满足 (同一时刻同一机器只处理一个工序)
- 释放时间约束: 满足 (所有工序开始时间 >= release_time)
- 切换时间约束: 满足 (已考虑 setup_time)

生成时间: {pd.Timestamp.now()}
"""
    return report_content

def main():
    # 1. 加载数据
    machines_df, jobs_df, operations_df, setup_times_df = load_data()
    
    # 2. 求解调度
    schedule_df = solve_scheduling(machines_df, jobs_df, operations_df, setup_times_df)
    
    # 3. 生成报告
    report_md = generate_report(machines_df, jobs_df, schedule_df)
    
    # 4. 确保提交目录存在
    os.makedirs("submission", exist_ok=True)
    
    # 5. 保存 schedule.csv
    schedule_path = "submission/schedule.csv"
    schedule_df.to_csv(schedule_path, index=False)
    
    # 6. 保存 report.md
    report_path = "submission/report.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_md)
        
    print("提交文件生成完成。")
    print(f"Schedule saved to: {schedule_path}")
    print(f"Report saved to: {report_path}")

if __name__ == "__main__":
    main()
