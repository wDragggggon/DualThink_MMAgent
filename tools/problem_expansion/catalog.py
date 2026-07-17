"""Declarative catalog for the compositional public problem generator."""

from __future__ import annotations


SCENES = [
    ("urban_transit", "城市交通", "城市交通部门需要依据运行数据改进线路、运力或服务安排。"),
    ("clinical_service", "医疗服务", "医疗机构需要利用记录数据支持诊疗资源和服务质量决策。"),
    ("smart_factory", "智能制造", "制造企业需要根据设备与生产数据提升产线效率和稳定性。"),
    ("renewable_energy", "新能源系统", "能源运营方需要利用监测数据安排供能并控制运行风险。"),
    ("logistics_hub", "物流枢纽", "物流中心需要根据订单与资源数据优化处理和配送流程。"),
    ("digital_education", "数字教育", "教育平台需要利用课程与学习数据改进资源配置和学习效果。"),
    ("financial_service", "金融服务", "金融机构需要依据交易和风险数据形成可复现的量化决策。"),
    ("environment_monitoring", "环境监测", "环境管理部门需要分析传感器与区域数据评估状态变化。"),
    ("ecommerce", "电子商务", "电商平台需要根据商品、用户和订单数据改进运营决策。"),
    ("precision_agriculture", "精准农业", "农业技术团队需要利用作物、气象和设备数据提高生产效率。"),
    ("telecom_network", "通信网络", "通信运营方需要依据网络和用户数据改善容量与服务可靠性。"),
    ("public_safety", "公共安全", "公共服务部门需要利用事件和资源数据制定透明的响应方案。"),
    ("construction", "工程建设", "工程团队需要根据测量、材料和进度数据控制质量与工期。"),
    ("sports_science", "运动科学", "运动团队需要分析训练与比赛数据支持评估和计划制定。"),
    ("tourism", "文旅运营", "文旅机构需要依据客流、设施和活动数据改善服务安排。"),
    ("aerospace", "航空航天", "工程团队需要利用任务和遥测数据完成可靠的计算与资源规划。"),
    ("ocean_observation", "海洋观测", "海洋研究团队需要处理观测序列和空间数据提取量化结论。"),
    ("digital_media", "数字内容", "内容平台需要分析文本、用户和传播数据改进检索与组织。"),
    ("pharma_research", "药物研发", "研发团队需要依据实验和候选方案数据进行量化筛选与分析。"),
    ("community_service", "社区服务", "社区管理者需要利用需求与资源数据制定公平可执行的服务方案。"),
]


SCHEMA_VARIANTS = [
    ("wide_table", "宽表结构", "每条记录占一行，属性分别存放在多个字段中。"),
    ("relational_split", "关系拆分结构", "同一记录的基础属性和补充属性分布在可通过主键连接的表中。"),
    ("long_table", "长表结构", "属性以主键、字段名和值三列保存，需要先还原记录。"),
    ("json_payload", "JSON 载荷结构", "每行包含主键和一个 JSON 字符串，需要解析后使用。"),
]


GENERIC_OBJECTIVES = [
    ("accuracy", "以结果准确性为首要目标，并报告可计算误差或质量指标。"),
    ("efficiency", "在满足结果要求的前提下控制计算规模，并说明算法复杂度或运行成本。"),
    ("robustness", "考虑缺失、噪声或边界输入，保证结果有限且处理过程稳定。"),
    ("balanced", "同时兼顾主要目标和次要质量指标，明确二者的取舍方式。"),
]


# Each direction intentionally has ten distinct algorithm/task families.
DIRECTIONS = {
    "mathematical_computing": {
        "name": "数学计算",
        "record_name": "cases",
        "output_fields": ["case_id", "result"],
        "families": [
            ("bisection_root", "二分法求根", "在给定区间内定位连续函数的实根并控制残差。"),
            ("finite_difference_derivative", "有限差分求导", "根据离散函数值估计指定位置的一阶导数。"),
            ("least_squares_line", "最小二乘拟合", "拟合线性关系并输出参数和残差指标。"),
            ("linear_system_solving", "线性方程组求解", "求解小规模线性方程组并检查代入残差。"),
            ("newton_monotone_root", "牛顿法求根", "使用初值迭代求解单调非线性方程。"),
            ("nonlinear_scalar_optimization", "一维非线性优化", "在有界区间内寻找标量目标函数的最优点。"),
            ("numerical_integration", "数值积分", "计算给定区间上的定积分并评估离散误差。"),
            ("polynomial_evaluation", "多项式稳定计算", "使用稳定方式计算多项式值及指定导数。"),
            ("piecewise_interpolation", "分段插值", "根据节点构造分段插值并计算查询点取值。"),
            ("power_eigenvalue", "幂法特征值", "估计矩阵的主特征值和对应归一化特征向量。"),
        ],
    },
    "statistics_probability": {
        "name": "统计与概率",
        "record_name": "observations",
        "output_fields": ["case_id", "result"],
        "families": [
            ("bayes_diagnostic", "贝叶斯后验推断", "根据先验和条件概率计算事件的后验概率。"),
            ("markov_stationary", "马尔可夫稳态", "计算有限状态转移过程的稳态分布。"),
            ("outlier_zscore", "稳健异常识别", "使用标准化或稳健统计量识别异常观测。"),
            ("pca_variance", "主成分方差分析", "计算协方差结构和主成分解释方差比例。"),
            ("probability_expectation", "离散分布期望", "根据概率质量函数计算期望、方差和事件 `X <= alpha` 的概率。"),
            ("queueing_mm1", "排队系统指标", "根据到达率和服务率计算稳定排队系统的主要指标。"),
            ("zero_sum_game_2x2", "二人零和博弈", "求解小规模零和博弈的混合策略和博弈值。"),
            ("confidence_interval", "置信区间估计", "根据样本和置信水平构造总体参数区间估计。"),
            ("hypothesis_test", "统计假设检验", "计算检验统计量和显著性结论并控制方向。"),
            ("bootstrap_interval", "Bootstrap 区间", "估计给定统计量的不确定性区间。"),
        ],
    },
    "tabular_machine_learning": {
        "name": "表格机器学习",
        "record_name": "samples",
        "output_fields": ["sample_id", "prediction"],
        "families": [
            ("binary_classification", "二分类预测", "学习二元目标并对未知样本输出概率或类别预测。"),
            ("multiclass_classification", "多分类预测", "学习多类别目标并输出每个样本的预测类别。"),
            ("nearest_centroid_clustering", "最近中心聚类", "根据数值特征形成簇并输出稳定的簇标签。"),
            ("tabular_regression", "表格回归", "处理数值和类别特征并预测连续目标。"),
            ("regularized_linear_model", "正则化线性模型", "通过正则化控制共线性并预测连续响应。"),
            ("knn_classification", "近邻分类", "根据带标签样本中数值特征的局部相似关系，为未知记录预测二元标签。"),
            ("svm_classification", "支持向量分类", "综合连续字段与类别字段，为未知记录预测多类别标签。"),
            ("gradient_boosting_regression", "梯度提升回归", "拟合特征与连续响应之间的非线性关系，并预测未知记录。"),
            ("isolation_anomaly", "孤立异常检测", "在无明确异常标签时输出样本异常分数。"),
            ("feature_selection_cv", "交叉验证特征选择", "比较特征子集并输出泛化性能更稳定的预测。"),
        ],
    },
    "time_series": {
        "name": "时间序列",
        "record_name": "series",
        "output_fields": ["series_id", "timestamp", "forecast"],
        "families": [
            ("forecast_inventory", "预测后库存决策", "预测未来需求并给出满足容量约束的基础库存决策。"),
            ("sequence_pattern_detection", "序列模式检测", "识别连续观测中的指定模式及其发生位置。"),
            ("time_series_forecasting", "多步时间序列预测", "利用历史趋势和季节性预测未来多个时间点。"),
            ("exponential_smoothing", "指数平滑预测", "重点适应近期水平与趋势变化，生成短期序列预测。"),
            ("autoregressive_forecast", "自回归预测", "利用连续历史观测之间的时间依赖，递推生成未来序列。"),
            ("seasonal_naive", "季节朴素基线", "依据历史中重复出现的周期模式，为未来时点生成预测。"),
            ("trend_seasonal_regression", "趋势季节回归", "显式构造趋势与周期特征完成预测。"),
            ("change_point_detection", "变化点检测", "定位均值或趋势发生显著改变的时间位置。"),
            ("rolling_anomaly", "滚动异常检测", "使用仅依赖历史窗口的统计量识别异常点。"),
            ("volatility_forecast", "波动率预测", "根据收益或变化序列估计未来波动水平。"),
        ],
    },
    "natural_language_processing": {
        "name": "自然语言处理",
        "record_name": "documents",
        "output_fields": ["record_id", "result"],
        "families": [
            ("cosine_text_retrieval", "余弦文本检索", "构造文本向量并为查询返回最相近文档。"),
            ("document_similarity", "文档相似度", "计算文档对的词项相似度并输出排序。"),
            ("edit_distance", "编辑距离", "计算文本对的最小编辑距离或归一化相似度。"),
            ("keyword_frequency", "关键词统计", "清洗分词后提取高频且有区分度的关键词。"),
            ("sentiment_lexicon", "词典情感评分", "依据正负情感词典的匹配次数计算文本极性分数。"),
            ("text_deduplication", "文本去重", "根据词项重叠或指纹识别近重复文本。"),
            ("text_topic_classification", "文本主题分类", "根据训练文本学习主题并预测未知记录。"),
            ("naive_bayes_text", "朴素贝叶斯文本分类", "根据带标签短文本预测未知记录的类别。"),
            ("ngram_language_score", "N-gram 语言评分", "估计字符或词 N-gram 概率并比较文本得分。"),
            ("dictionary_entity_extraction", "词典实体抽取", "依据实体词典和边界规则抽取标准化实体。"),
        ],
    },
    "graph_network": {
        "name": "图论与网络",
        "record_name": "edges",
        "output_fields": ["request_id", "result"],
        "families": [
            ("bipartite_matching_small", "二分图匹配", "在允许边上寻找满足唯一性的最大或最低成本匹配。"),
            ("cycle_graph_coloring", "图着色", "为相邻节点分配不同颜色并控制颜色数量。"),
            ("maximum_flow_small", "最大流", "在容量约束下计算源点到汇点的最大可行流。"),
            ("minimum_spanning_tree", "最小生成树", "选择连接全部节点且总权重最小的边集。"),
            ("shortest_path_network", "网络最短路", "为给定起终点计算最短距离并重建路径。"),
            ("min_cost_flow_network", "最小费用流", "在供需和容量约束下最小化网络运输费用。"),
            ("connected_components", "连通分量", "识别网络中的连通子图并输出节点归属。"),
            ("node_centrality", "节点中心性", "计算节点重要性指标并给出稳定排序。"),
            ("topological_sort", "拓扑排序", "对有向无环依赖关系给出合法执行顺序。"),
            ("label_propagation", "标签传播", "利用邻接结构传播少量已知标签。"),
        ],
    },
    "combinatorial_optimization": {
        "name": "组合优化",
        "record_name": "items",
        "output_fields": ["item_id", "decision"],
        "families": [
            ("assignment_matching", "指派优化", "在资格与容量限制下完成一对一或多对一指派。"),
            ("bin_packing_ffd", "装箱优化", "将物品放入有限容量容器并减少容器使用数。"),
            ("coin_change_dynamic_programming", "零钱兑换动态规划", "计算达到目标金额的最少元素数或方案数。"),
            ("facility_location", "设施选址", "选择开放设施并为需求点分配服务。"),
            ("knapsack_selection", "多约束背包", "在资源上限内选择总收益较高的项目组合。"),
            ("linear_program_vertex", "小规模线性规划", "在连续线性约束下优化目标函数。"),
            ("robust_scenario_optimization", "情景鲁棒选择", "在多个情景下选择表现稳定的组合。"),
            ("set_cover_small", "集合覆盖", "选择较少或低成本集合覆盖全部需求元素。"),
            ("traveling_salesman_exact", "小规模旅行商", "寻找访问全部节点并回到起点的最低成本回路。"),
            ("maximum_independent_set", "最大独立集", "选择互不冲突且总价值较高的节点集合。"),
        ],
    },
    "scheduling_resource": {
        "name": "调度与资源分配",
        "record_name": "operations",
        "output_fields": ["operation_id", "resource_id", "start_time", "end_time"],
        "families": [
            ("interval_scheduling", "区间调度", "选择最多个互不重叠的时间区间。"),
            ("jobshop_scheduling", "作业车间排程", "满足工序前后关系和机器互斥并控制完工时间。"),
            ("weighted_interval_scheduling", "带权区间调度", "选择互不冲突且总权重最大的区间集合。"),
            ("workforce_scheduling", "人员排班", "在可用性和覆盖需求下安排人员班次。"),
            ("flowshop_scheduling", "流水车间排程", "确定订单顺序以降低总完工时间。"),
            ("course_timetabling", "课程排课", "同时满足教师、教室和课程时间冲突约束。"),
            ("deadline_job_selection", "截止期任务选择", "在截止期前安排高价值任务并减少逾期。"),
            ("maintenance_scheduling", "维护窗口调度", "在设备可用窗口内安排维护并降低停机影响。"),
            ("project_critical_path", "项目关键路径", "根据活动依赖计算最早时间和关键活动。"),
            ("machine_assignment", "机器分配", "将任务分配到兼容机器并均衡负载。"),
        ],
    },
    "simulation": {
        "name": "仿真",
        "record_name": "scenarios",
        "output_fields": ["scenario_id", "metric"],
        "families": [
            ("series_parallel_reliability", "系统可靠性仿真", "估计串并联系统在元件随机失效下的可靠度。"),
            ("sir_reproduction_number", "传播过程仿真", "模拟易感、感染和恢复状态的离散传播过程。"),
            ("discrete_event_queue", "离散事件排队仿真", "模拟到达和服务事件并估计等待指标。"),
            ("inventory_monte_carlo", "库存蒙特卡洛", "模拟随机需求下的缺货和持有成本。"),
            ("traffic_simulation", "交通流仿真", "模拟时段流量变化并评估拥堵指标。"),
            ("random_walk", "随机游走", "模拟有限步随机游走并估计到达概率。"),
            ("diffusion_simulation", "扩散过程仿真", "在网络或网格上模拟状态扩散。"),
            ("risk_scenario_simulation", "风险情景仿真", "在相关随机因素下估计损失分布。"),
            ("service_capacity_simulation", "服务容量仿真", "比较不同资源配置下的服务水平。"),
            ("epidemic_monte_carlo", "随机流行病仿真", "通过重复随机传播估计峰值和持续时间。"),
        ],
    },
    "physical_modeling": {
        "name": "物理建模",
        "record_name": "cases",
        "output_fields": ["case_id", "result"],
        "families": [
            ("dc_circuit_analysis", "直流电路分析", "根据电阻和电源参数计算节点或支路电量。"),
            ("heat_conduction", "稳态热传导", "计算一维材料中的稳态温度分布或热流。"),
            ("projectile_motion", "抛体运动", "根据初速度和角度计算飞行时间、射程或最高点。"),
            ("spring_mass_energy", "弹簧质量系统", "计算弹性势能、速度或振动特征。"),
            ("bernoulli_flow", "伯努利流动", "根据截面与压力条件计算理想流体状态。"),
            ("thin_lens_optics", "薄透镜成像", "根据物距和焦距计算像距及放大率。"),
            ("radioactive_decay", "放射性衰变", "计算指数衰变过程中的剩余量和半衰期指标。"),
            ("torque_balance", "力矩平衡", "根据作用力和力臂判断静力平衡或未知力。"),
            ("orbital_velocity", "轨道速度", "根据中心质量和轨道半径计算圆轨道量。"),
            ("thermal_energy_balance", "热量守恒", "根据热容与温差计算混合或换热平衡状态。"),
        ],
    },
    "ode_control": {
        "name": "微分方程与控制",
        "record_name": "cases",
        "output_fields": ["case_id", "result"],
        "families": [
            ("logistic_population", "Logistic 动力学", "积分容量受限的增长方程并输出终值。"),
            ("runge_kutta_ode", "RK4 常微分方程", "求解 `dy/dt = parameter_a*y - parameter_b*y*y` 的一阶初值问题，并输出时间状态轨迹。"),
            ("euler_ode", "欧拉法积分", "求解 `dy/dt = -parameter_a*y + parameter_b` 的一阶初值问题，并输出时间状态轨迹。"),
            ("sir_ode", "SIR 微分方程", "积分传播动力系统并计算峰值状态。"),
            ("predator_prey", "捕食者猎物模型", "模拟耦合种群方程并提取周期指标。"),
            ("pid_step_response", "PID 阶跃响应", "根据控制参数模拟简单对象的闭环响应。"),
            ("state_space_simulation", "状态空间模拟", "按状态转移方程计算离散或连续系统响应。"),
            ("damped_oscillator", "阻尼振子", "积分二阶阻尼系统并计算衰减特征。"),
            ("chemical_kinetics", "反应动力学", "积分反应物浓度变化并保持非负。"),
            ("newton_cooling", "牛顿冷却", "根据环境温度和传热系数计算温度演化。"),
        ],
    },
    "signal_processing": {
        "name": "信号处理",
        "record_name": "samples",
        "output_fields": ["series_id", "result"],
        "families": [
            ("signal_moving_average", "移动平均滤波", "使用固定窗口平滑序列并处理边界。"),
            ("median_filter", "中值滤波", "抑制序列中的孤立脉冲异常，同时尽量保持局部变化趋势。"),
            ("fft_dominant_frequency", "主频识别", "从规则采样信号中识别能量最强的周期频率分量。"),
            ("discrete_convolution", "离散卷积", "计算输入序列与给定核的卷积结果。"),
            ("autocorrelation_signal", "信号自相关", "计算多阶滞后自相关并识别周期。"),
            ("peak_detection", "峰值检测", "在幅值和最小间距条件下定位峰值。"),
            ("lowpass_iir", "低通递归滤波", "使用一阶递归滤波器分离低频趋势。"),
            ("signal_resampling", "信号重采样", "在新时间网格上插值并保持顺序。"),
            ("snr_estimation", "信噪比估计", "根据参考或分段统计估计信号与噪声能量比。"),
            ("cross_correlation_lag", "互相关时延", "通过互相关寻找两个序列的最佳时间偏移。"),
        ],
    },
    "computational_geometry": {
        "name": "计算几何",
        "record_name": "points",
        "output_fields": ["case_id", "result"],
        "families": [
            ("convex_hull", "二维凸包", "计算点集凸包并按边界顺序输出顶点。"),
            ("point_in_polygon", "点在多边形内判定", "判断查询点与多边形的包含关系。"),
            ("closest_pair", "最近点对", "寻找欧氏距离最小的点对。"),
            ("polygon_area", "多边形面积", "根据有序顶点计算有向面积和周长。"),
            ("segment_intersection", "线段相交", "判断线段对是否相交并计算交点。"),
            ("circle_fit", "圆参数拟合", "根据含噪边界点估计圆心和半径。"),
            ("spatial_clustering", "空间点聚类", "依据坐标距离形成指定数量的空间簇。"),
            ("nearest_site", "最近设施归属", "将查询点分配给欧氏距离最近的候选设施。"),
            ("coordinate_transform", "坐标变换", "应用平移、旋转和缩放参数转换坐标。"),
            ("obstacle_path", "障碍环境路径", "在简单多边形障碍之间构造无碰撞折线路径。"),
        ],
    },
    "operations_planning": {
        "name": "规划与决策",
        "record_name": "plans",
        "output_fields": ["entity_id", "period", "decision"],
        "families": [
            ("production_planning", "多期生产规划", "在需求、产能和库存平衡下安排生产量。"),
            ("transportation_flow", "运输计划", "在供给和需求平衡下分配运输数量并降低成本。"),
            ("two_asset_portfolio", "双资产组合", "在收益和风险取舍下计算资产配置比例。"),
            ("vehicle_routing", "车辆路径规划", "为容量受限车辆安排客户访问顺序。"),
            ("blending_linear_program", "配料规划", "在成分上下限和成本约束下确定原料比例。"),
            ("energy_dispatch", "能源调度", "在逐期需求和机组容量下安排供能。"),
            ("warehouse_allocation", "仓储分配", "将货物分配到容量和成本不同的仓库。"),
            ("water_resource_allocation", "水资源配置", "在供水上限和最低需求下分配水量。"),
            ("eoq_inventory", "经济订货量", "根据需求和成本参数计算订货批量与补货周期。"),
            ("multi_period_budget", "多期预算配置", "在总预算和逐期上下限下分配资金。"),
        ],
    },
    "sequence_discrete": {
        "name": "离散算法与序列",
        "record_name": "cases",
        "output_fields": ["case_id", "result"],
        "families": [
            ("resource_allocation_dp", "资源分配动态规划", "在离散资源预算下组合各阶段收益。"),
            ("longest_increasing_subsequence", "最长递增子序列", "计算序列最长严格递增子序列长度或内容。"),
            ("matrix_chain_order", "矩阵链乘法", "为矩阵链确定标量乘法次数较少的合法括号方案。"),
            ("kmp_string_matching", "字符串模式匹配", "在线性时间内查找模式串出现位置。"),
            ("prefix_sum_queries", "前缀和区间查询", "预处理数值序列并回答多个区间聚合查询。"),
            ("sliding_window_extreme", "滑动窗口极值", "计算每个固定窗口的最大值或最小值。"),
            ("union_find_connectivity", "并查集连通性", "处理合并操作并回答动态连通查询。"),
            ("finite_horizon_game", "有限期博弈动态规划", "计算轮流选择过程的最优收益。"),
            ("subset_sum", "子集和判定", "判断是否存在元素子集达到目标和并重建方案。"),
            ("cellular_automaton", "元胞自动机演化", "依据局部规则模拟有限步离散状态演化。"),
        ],
    },
}


def family_count() -> int:
    return sum(len(spec["families"]) for spec in DIRECTIONS.values())


def validate_catalog() -> None:
    if len(DIRECTIONS) != 15:
        raise ValueError(f"expected 15 directions, found {len(DIRECTIONS)}")
    if family_count() != 150:
        raise ValueError(f"expected 150 families, found {family_count()}")
    family_ids = [family[0] for spec in DIRECTIONS.values() for family in spec["families"]]
    if len(family_ids) != len(set(family_ids)):
        raise ValueError("family ids must be globally unique")
    if len({scene[0] for scene in SCENES}) != len(SCENES):
        raise ValueError("scene ids must be unique")


validate_catalog()
