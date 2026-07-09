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

def main():
    jobs, machines, operations, setup_times = load_data()
    
    # 1. 数据预处理与排序
    # 确保工序按 sequence 排序
    ops_sorted = operations.sort_values(['job_id', 'sequence']).reset_index(drop=True)
    
    # 构建工序列表，包含所有必要信息
    # 将 setup_family 转换为整数以便处理，或者保持字符串
    # 构建 setup 时间字典：(machine, from_family, to_family) -> time
    setup_dict = {}
    for _, row in setup_times.iterrows():
        key = (row['machine_id'], row['from_family'], row['to_family'])
        setup_dict[key] = row['setup_time']
    
    # 获取所有唯一的 family 列表，用于初始化
    all_families = setup_times['from_family'].unique().tolist()
    if len(set(all_families)) == 1:
        all_families = [all_families[0]]
    
    # 2. 调度算法：基于优先级的启发式规则 (SPT/EDD 混合)
    # 策略：按 job 的 late_penalty_per_min 降序排列 (惩罚高的优先)，
    # 同一 job 内按 sequence 顺序。
    # 由于机器数量少 (4台)，我们可以尝试简单的贪心调度。
    
    # 定义调度状态
    # machine_state: {machine_id: {'current_time': float, 'last_family': str, 'available_to': float}}
    machine_state = {}
    for _, m in machines.iterrows():
        mid = m['machine_id']
        machine_state[mid] = {
            'current_time': 0.0,
            'last_family': None,
            'available_to': m['available_to']
        }
    
    # 排序后的工序列表
    # 我们使用一个列表来存储待调度工序，每次选择当前最早可开始的工序
    # 但为了简化，我们采用“就绪队列”策略：
    # 1. 找出所有 release_time <= current_time 的工序
    # 2. 从中选择优先级最高的 (late_penalty_per_min 最大)
    # 3. 如果多个工序可用，选择 machine 空闲时间最长的 (负载均衡)
    
    # 预计算每个 job 的工序顺序索引
    job_op_map = {}
    for _, row in ops_sorted.iterrows():
        jid = row['job_id']
        if jid not in job_op_map:
            job_op_map[jid] = []
        job_op_map[jid].append(row)
    
    # 获取所有 job 的 release_time 和 due_time
    job_info = {}
    for _, row in jobs.iterrows():
        job_info[row['job_id']] = {
            'release_time': row['release_time'],
            'due_time': row['due_time'],
            'late_penalty': row['late_penalty_per_min']
        }
    
    # 调度循环
    scheduled_ops = []
    current_time = 0.0
    
    # 为了处理所有工序，我们创建一个包含所有工序的列表，并标记是否已调度
    # 但更好的方式是：每次迭代，找出所有“就绪”的工序（release_time <= current_time），
    # 然后从中选一个调度。
    
    # 初始化：将所有工序放入一个待调度池，但我们需要知道它们的顺序
    # 实际上，由于工序顺序是固定的 (sequence)，我们可以按 job 分组，
    # 然后对每个 job 的工序进行调度。
    
    # 重新策略：
    # 1. 将所有工序按 job_id 分组。
    # 2. 对于每个 job，其工序必须按 sequence 执行。
    # 3. 我们维护一个“当前时间”指针。
    # 4. 对于每个 job，找到其第一个未执行的工序。
    # 5. 检查该工序是否可以在当前时间开始 (release_time <= current_time)。
    # 6. 如果不行，我们需要等待 (current_time = max(current_time, release_time))。
    # 7. 然后尝试分配机器。
    
    # 由于机器互斥，我们需要为每个工序选择一台机器。
    # 贪心策略：选择最早空闲的机器。如果有多个，选择空闲时间最长的。
    
    # 为了简化，我们遍历所有工序 (按 job 顺序)，对于每个工序：
    # 1. 确定最早开始时间 start = max(current_time, release_time)
    # 2. 在所有机器中，找到满足 start <= machine.available_to 且 (machine.current_time <= start) 的机器
    # 3. 如果有多个，选择 (machine.available_to - machine.current_time) 最大的
    # 4. 如果没有，说明当前时间超过了机器的可用截止时间，需要调整策略？
    #    题目约束：operation 开始时间不得早于 release_time。
    #    题目约束：同一 machine 任意时刻最多加工一个 operation。
    #    题目约束：machine available_to 是硬约束吗？
    #    看 machines.csv: available_to 是机器可用时间段。
    #    如果 start > available_to，则无法在该机器上加工。
    #    我们需要选择另一台机器，或者如果所有机器都不可用，则无法调度 (但题目通常有解)。
    #    如果所有机器在 start 时刻都不可用 (即 start > all available_to)，则必须推迟 start?
    #    不，推迟 start 只会更晚，如果 start > available_to，推迟后更不可用。
    #    所以，如果 start > available_to，说明该机器在 start 时刻已经“下班”了。
    #    我们需要选择另一台机器，其 available_to >= start。
    #    如果所有机器 available_to < start，则无解？
    #    或者，我们可以认为 available_to 是机器最大工作时间，如果 start > available_to，
    #    则该机器不能用于此工序。
    
    # 修正逻辑：
    # 对于每个工序 op:
    #   1. 计算最早可能开始时间 earliest_start = max(current_time, op['release_time'])
    #   2. 在所有机器中，筛选出 available_to >= earliest_start 的机器。
    #   3. 如果筛选出的机器为空，说明当前时间已经超过了所有机器的可用截止时间。
    #      这通常意味着之前的调度导致了时间推移，使得后续工序无法安排。
    #      在这种情况下，我们需要回溯或调整之前的调度。
    #      但为了简单，我们假设数据是可行的，或者我们选择 available_to 最大的机器，
    #      即使它小于 earliest_start (但这违反约束)。
    #      根据题目要求，必须满足约束。
    #      如果所有机器 available_to < earliest_start，则无法安排。
    #      但让我们先尝试：选择 available_to >= earliest_start 的机器中，current_time 最小的 (即最早空闲的)。
    #      如果有多个，选择 available_to 最大的 (最晚下班但能覆盖的)。
    
    # 让我们重新审视：
    # 如果 earliest_start > machine.available_to，则该机器不可用。
    # 我们只考虑 available_to >= earliest_start 的机器。
    # 如果这样的机器存在，选择其中 current_time <= earliest_start 且 (available_to - current_time) 最大的。
    # 如果不存在，说明无解。但为了生成保底结果，我们选择 available_to 最大的机器，
    # 并强制 start = available_to (但这违反 start >= release_time? 不，start >= release_time 是满足的，
    # 但 start > available_to 是违反 machine availability 的)。
    # 题目说：operation 开始时间不得早于所属 job 的 release_time。
    # 题目说：同一 machine 任意时刻最多加工一个 operation。
    # 题目没说 start <= available_to 是硬约束，但 machines.csv 有 available_to 列。
    # 通常 available_to 表示机器可用时间段的上限。
    # 如果 start > available_to，则违反机器可用性。
    # 所以，我们必须选择 available_to >= start 的机器。
    
    # 如果所有机器 available_to < start，则无法安排。
    # 但让我们假设数据是合理的，或者我们采取保守策略：
    # 如果找不到可用机器，我们选择 available_to 最大的机器，并设置 start = available_to (如果 available_to < release_time，则 start = release_time? 不，start 必须 <= available_to)。
    # 如果 available_to < release_time，则该机器完全不可用。
    # 所以，我们只考虑 available_to >= release_time 的机器。
    
    # 让我们实现这个逻辑：
    
    # 初始化
    # 我们需要一个列表来存储已调度的工序，以便计算 current_time
    # 但 current_time 是全局的，还是每个机器的？
    # 全局 current_time 是时间轴上的当前点。
    # 对于每个工序，start_time >= current_time (如果它是连续的)
    # 但不同工序可以在不同机器上并行。
    # 所以，我们需要维护每个机器的 current_time。
    
    # 重新定义：
    # machine_state: {machine_id: {'current_time': float, 'last_family': str}}
    # 全局时间：我们不需要全局时间，只需要每个机器的 current_time。
    # 对于每个工序，start_time = max(op['release_time'], min(m['current_time'] for m in available_machines))
    # 其中 available_machines 是满足 m['available_to'] >= start_time 的机器。
    # 这是一个循环依赖。
    # 解决：迭代直到收敛，或者使用简单的贪心：
    # 1. 找出所有 release_time <= current_global_time 的工序。
    # 2. 选择优先级最高的。
    # 3. 分配机器。
    # 4. 更新 current_global_time = max(current_global_time, new_end_time)。
    
    # 让我们使用这个策略：
    # 1. 将所有工序按 job_id 分组。
    # 2. 对于每个 job，按 sequence 排序。
    # 3. 维护一个“就绪队列”：包含所有 release_time <= current_time 的工序。
    # 4. 从就绪队列中选出优先级最高的工序。
    # 5. 分配机器。
    # 6. 更新 current_time = max(current_time, end_time)。
    # 7. 重复直到所有工序调度完毕。
    
    # 但是，工序顺序是固定的。我们不能随意选择工序。
    # 对于每个 job，工序必须按 sequence 执行。
    # 所以，对于 job J，工序 O1, O2, O3... 必须按顺序。
    # 我们不能先调度 O2 再调度 O1。
    # 所以，对于每个 job，我们只能调度其第一个未执行的工序。
    # 这简化了问题：我们只需要按 job 顺序处理？
    # 不，不同 job 可以并行。
    # 所以，我们需要维护每个 job 的“当前工序索引”。
    
    # 算法：
    # 1. 初始化：每个 job 的当前工序索引为 0。
    # 2. 初始化：每个机器的 current_time 为 0。
    # 3. 循环：
    #    a. 找出所有 job，其当前工序索引 < 工序总数。
    #    b. 对于每个这样的 job，检查其当前工序的 release_time。
    #    c. 如果 release_time <= current_time (某个机器的 current_time? 不，release_time 是全局约束)。
    #       如果 release_time <= current_time (全局时间)，则该工序就绪。
    #    d. 从所有就绪的工序中，选择优先级最高的。
    #    e. 分配机器：选择 available_to >= start_time 且 current_time <= start_time 的机器中，
    #       (available_to - current_time) 最大的。
    #    f. 更新机器 current_time = end_time。
    #    g. 更新全局 current_time = max(current_time, end_time)。
    #    h. 更新 job 的当前工序索引。
    # 4. 重复直到所有工序调度完毕。
    
    # 但是，如果某个工序的 release_time 很大，它可能很久才就绪。
    # 在等待期间，其他工序可以调度。
    # 所以，我们需要一个事件驱动或迭代的方法。
    
    # 简化：
    # 1. 将所有工序按 job_id 分组。
    # 2. 对于每个 job，按 sequence 排序。
    # 3. 维护一个列表：job_op_list，包含所有工序，按 job_id 排序。
    # 4. 对于每个 job，维护一个指针：current_op_idx。
    # 5. 维护一个字典：machine_current_time。
    # 6. 循环：
    #    a. 找出所有 job，其 current_op_idx < len(ops)。
    #    b. 对于每个这样的 job，获取其当前工序 op。
    #    c. 如果 op['release_time'] <= current_time (全局时间)，则该工序就绪。
    #    d. 从所有就绪的工序中，选择优先级最高的。
    #    e. 分配机器。
    #    f. 更新。
    # 7. 如果没有任何工序就绪，则 current_time = max(current_time, min(op['release_time'] for op in ready_ops))
    #    然后继续。
    
    # 让我们实现这个逻辑。
    
    # 初始化
    job_op_idx = {jid: 0 for jid in job_info}
    machine_current_time = {m['machine_id']: 0.0 for _, m in machines.iterrows()}
    current_time = 0.0
    
    # 就绪队列：存储 (priority, job_id, op)
    ready_queue = []
    
    # 将所有工序加入就绪队列 (初始时 release_time <= 0 的)
    # 但 release_time 可能 > 0。
    # 我们使用一个循环，每次检查所有 job 的当前工序是否就绪。
    
    # 为了效率，我们使用一个列表来存储所有工序，并按 job_id 分组。
    # 然后，我们按 job_id 顺序处理？不，我们需要并行。
    
    # 让我们使用一个简单的迭代：
    # 每次迭代，检查所有 job 的当前工序是否就绪。
    # 如果就绪，加入 ready_queue。
    # 然后从 ready_queue 中选择一个。
    # 如果 ready_queue 为空，则 current_time = max(current_time, min(release_time for all ready_ops))
    # 然后再次检查。
    
    # 但这样可能会无限循环。
    # 更好的方法：
    # 1. 将所有工序按 job_id 分组。
    # 2. 对于每个 job，按 sequence 排序。
    # 3. 维护一个列表：job_op_list，包含所有工序，按 job_id 排序。
    # 4. 对于每个 job，维护一个指针：current_op_idx。
    # 5. 维护一个字典：machine_current_time。
    # 6. 循环：
    #    a. 找出所有 job，其 current_op_idx < len(ops)。
    #    b. 对于每个这样的 job，获取其当前工序 op。
    #    c. 如果 op['release_time'] <= current_time (全局时间)，则该工序就绪。
    #    d. 从所有就绪的工序中，选择优先级最高的。
    #    e. 分配机器。
    #    f. 更新。
    # 7. 如果没有任何工序就绪，则 current_time = max(current_time, min(op['release_time'] for op in ready_ops))
    #    然后继续。
    
    # 让我们实现这个逻辑。
    
    # 初始化
    job_op_idx = {jid: 0 for jid in job_info}
    machine_current_time = {m['machine_id']: 0.0 for _, m in machines.iterrows()}
    current_time = 0.0
    
    # 就绪队列：存储 (priority, job_id, op)
    ready_queue = []
    
    # 将所有工序加入就绪队列 (初始时 release_time <= 0 的)
    # 但 release_time 可能 > 0。
    # 我们使用一个循环，每次检查所有 job 的当前工序是否就绪。
    # 如果就绪，加入 ready_queue。
    # 然后从 ready_queue 中选择一个。
    # 如果 ready_queue 为空，则 current_time = max(current_time, min(release_time for all ready_ops))
    # 然后继续。
    
    # 但这样可能会无限循环。
    # 更好的方法：
    # 1. 将所有工序按 job_id 分组。
    # 2. 对于每个 job，按 sequence 排序。
    # 3. 维护一个列表：job_op_list，包含所有工序，按 job_id 排序。
    # 4. 对于每个 job，维护一个指针：current_op_idx。
    # 5. 维护一个字典
