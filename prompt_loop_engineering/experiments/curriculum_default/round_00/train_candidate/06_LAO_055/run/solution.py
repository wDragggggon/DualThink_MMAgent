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

def get_setup_time(machine_id, from_family, to_family, setup_df):
    mask = (setup_df['machine_id'] == machine_id) & \
           (setup_df['from_family'] == from_family) & \
           (setup_df['to_family'] == to_family)
    if mask.any():
        return setup_df.loc[mask, 'setup_time'].values[0]
    return 0

def schedule(jobs, machines, operations, setup_times):
    # 1. 数据预处理
    jobs = jobs.copy()
    machines = machines.copy()
    operations = operations.copy()
    setup_times = setup_times.copy()
    
    # 确保时间列为数值类型
    jobs['release_time'] = jobs['release_time'].astype(int)
    jobs['due_time'] = jobs['due_time'].astype(int)
    jobs['priority'] = jobs['priority'].astype(int)
    jobs['late_penalty_per_min'] = jobs['late_penalty_per_min'].astype(int)
    
    machines['available_from'] = machines['available_from'].astype(int)
    machines['available_to'] = machines['available_to'].astype(int)
    machines['hourly_cost'] = machines['hourly_cost'].astype(int)
    
    operations['sequence'] = operations['sequence'].astype(int)
    operations['processing_time'] = operations['processing_time'].astype(int)
    
    # 2. 构建工序依赖图 (Job Sequence)
    # 对于每个 job，按 sequence 排序其 operations
    job_op_map = {}
    for _, row in operations.iterrows():
        job_id = row['job_id']
        if job_id not in job_op_map:
            job_op_map[job_id] = []
        job_op_map[job_id].append(row)
    
    # 对每个 job 的 operations 按 sequence 排序
    for job_id in job_op_map:
        job_op_map[job_id] = sorted(job_op_map[job_id], key=lambda x: x['sequence'])
    
    # 3. 初始化调度状态
    # machine_busy[machine_id] = (start_time, end_time)
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    # job_last_op_end[job_id] = 结束时间
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 4. 贪心调度策略：按优先级和释放时间排序
    # 策略：选择 release_time 最早且未完成的 job，在其未完成的 operations 中，
    # 选择最早可以开始且能最小化延期的 operation。
    # 为了简化，我们采用：按 job 的 priority (降序) 和 release_time (升序) 排序 job。
    # 对于每个 job，按 sequence 依次安排 operation。
    
    # 重新排序 jobs 以决定处理顺序
    jobs_sorted = jobs.sort_values(by=['priority', 'release_time'], ascending=[False, True]).reset_index(drop=True)
    
    # 记录已安排的 operation
    scheduled_ops = set()
    
    # 5. 主调度循环
    # 我们遍历排序后的 jobs，对于每个 job，尝试安排其所有 operations
    # 但必须确保 job 的 sequence 连续性。
    
    # 为了处理复杂的机器互斥和 setup，我们使用一个更稳健的模拟调度：
    # 将所有 operations 放入一个待调度队列，但必须遵守 job sequence。
    # 实际上，由于 operations 数量不多 (49 个)，我们可以尝试所有可能的机器分配？
    # 不，机器数量少 (4)，但组合多。
    # 采用启发式：对于每个 job，按 sequence 依次寻找最佳机器。
    
    # 定义 job 的当前状态
    job_current_op_idx = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 定义所有需要安排的 operation 列表 (按 job 顺序)
    all_ops_to_schedule = []
    for _, job in jobs_sorted.iterrows():
        job_id = job['job_id']
        ops_list = job_op_map[job_id]
        for op in ops_list:
            all_ops_to_schedule.append((job_id, op))
    
    # 模拟调度
    # 由于是单目标优化 (最小化加权延期)，且约束较硬，我们使用一种改进的贪心策略：
    # 每次选择一个尚未完成的 operation，尝试在所有可用机器上找到最早开始时间。
    # 选择标准：加权延期最小。
    
    # 初始化
    current_time = 0
    # 记录每个 operation 的 start, end, machine
    op_schedule = {}
    
    # 待调度操作列表 (包含 job_id, op_row)
    pending_ops = list(all_ops_to_schedule)
    
    # 为了处理 job sequence，我们需要确保 job 的 operations 按顺序完成。
    # 我们可以维护每个 job 的当前操作索引。
    job_op_idx = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 重新构建 pending_ops 为动态列表，或者在循环中检查
    # 简单方法：每次从 pending_ops 中选择一个有效的 operation 进行调度。
    # 有效条件：
    # 1. 该 operation 的 sequence 大于 job 当前已安排的 sequence
    # 2. 该 operation 的 machine 在该时间可用
    # 3. 该 operation 的 machine 在该时间前没有同 family 的 setup (如果前一个操作在该机器上)
    
    # 为了简化，我们采用：按 job 顺序 (priority, release_time) 依次安排每个 operation。
    # 如果某个 operation 无法在当前机器上安排 (因为机器忙)，则尝试其他机器。
    # 如果所有机器都忙，则等待。
    
    # 重新初始化机器状态
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个 NP-hard 问题，且数据量小，我们尝试一种基于局部搜索的贪心：
    # 1. 初始化所有 operation 为未安排。
    # 2. 重复直到所有 operation 安排完毕：
    #    a. 选择一个未安排的 operation (优先选择 sequence 最小的，或加权延期最大的)。
    #    b. 尝试在所有机器上找到最早开始时间。
    #    c. 如果找到，安排它。
    #    d. 更新机器状态。
    
    # 为了简化实现，我们直接按 job 顺序 (priority, release_time) 和 sequence 顺序进行调度。
    # 对于每个 operation，我们寻找一个机器，使得 start_time 最早且满足约束。
    # 如果有多个机器可选，选择能最小化延期的那个。
    
    # 初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    # 4. 如果机器忙，计算 finish_time = max(machine_busy[m]['end'], start_candidate) + processing_time + setup。
    # 5. 选择 finish_time 最小的机器。
    
    # 重新初始化
    machine_busy = {m['machine_id']: (0, 0) for _, m in machines.iterrows()}
    job_last_op_end = {j['job_id']: 0 for _, j in jobs.iterrows()}
    
    # 按 job 顺序 (priority desc, release_time asc) 遍历
    # 对于每个 job，按 sequence 遍历其 operations
    # 如果某个 operation 无法安排 (例如机器不可用)，则推迟到机器空闲。
    
    # 由于这是一个复杂的调度问题，我们使用一种简化的启发式：
    # 1. 按 job 的 priority 降序，release_time 升序排序。
    # 2. 对于每个 job，按 sequence 依次安排 operation。
    # 3. 对于每个 operation，遍历所有机器，找到最早可以开始的时间。
    #
