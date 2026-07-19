"""Difficulty assignments for the 150 public task families.

Difficulty is assigned from the reasoning and verification burden of each task
family, not from row count alone. Every family appears exactly once.
"""

from __future__ import annotations


DIFFICULTY_LABELS = {
    "easy": "简单",
    "normal": "普通",
    "hard": "困难",
}


CAPABILITY_BANDS = {
    "easy": {
        "target": "经过基础协议预热的几B级模型可以尝试独立完成",
        "definition": (
            "目标单一、输入关系直接、算法步骤标准，通常只需一次数据读取、"
            "一个主求解过程和直接可计算的结果核对。"
        ),
    },
    "normal": {
        "target": "经过针对性微调的几B级模型或约20B级模型可以尝试完成",
        "definition": (
            "需要处理数据表示、噪声或模型选择，并完成至少一项次级质量核对；"
            "错误通常来自实现细节、数据泄漏或不完整的边界处理。"
        ),
    },
    "hard": {
        "target": "上百B级或同等能力的前沿模型可以尝试完成",
        "definition": (
            "包含全局组合搜索、强耦合约束、动态系统或多阶段决策，并要求提供"
            "可行性、误差界、稳定性或最优性证据；程序可运行不等于任务完成。"
        ),
    },
}


# Quotas are balanced over directions as 3/3/4, 3/4/3, and 4/3/3.
# This gives exactly 50 easy, 50 normal, and 50 hard families while ensuring
# that every direction contains all three levels.
DIFFICULTY_BY_DIRECTION = {
    "mathematical_computing": {
        "easy": ["bisection_root", "numerical_integration", "polynomial_evaluation"],
        "normal": ["finite_difference_derivative", "least_squares_line", "linear_system_solving"],
        "hard": ["newton_monotone_root", "nonlinear_scalar_optimization", "piecewise_interpolation", "power_eigenvalue"],
    },
    "statistics_probability": {
        "easy": ["bayes_diagnostic", "probability_expectation", "confidence_interval"],
        "normal": ["outlier_zscore", "queueing_mm1", "hypothesis_test"],
        "hard": ["markov_stationary", "pca_variance", "zero_sum_game_2x2", "bootstrap_interval"],
    },
    "tabular_machine_learning": {
        "easy": ["binary_classification", "nearest_centroid_clustering", "knn_classification"],
        "normal": ["multiclass_classification", "tabular_regression", "regularized_linear_model"],
        "hard": ["svm_classification", "gradient_boosting_regression", "isolation_anomaly", "feature_selection_cv"],
    },
    "time_series": {
        "easy": ["sequence_pattern_detection", "seasonal_naive", "rolling_anomaly"],
        "normal": ["forecast_inventory", "exponential_smoothing", "change_point_detection"],
        "hard": ["time_series_forecasting", "autoregressive_forecast", "trend_seasonal_regression", "volatility_forecast"],
    },
    "natural_language_processing": {
        "easy": ["edit_distance", "keyword_frequency", "sentiment_lexicon"],
        "normal": ["document_similarity", "text_deduplication", "dictionary_entity_extraction"],
        "hard": ["cosine_text_retrieval", "text_topic_classification", "naive_bayes_text", "ngram_language_score"],
    },
    "graph_network": {
        "easy": ["connected_components", "topological_sort", "shortest_path_network"],
        "normal": ["minimum_spanning_tree", "node_centrality", "cycle_graph_coloring", "label_propagation"],
        "hard": ["bipartite_matching_small", "maximum_flow_small", "min_cost_flow_network"],
    },
    "combinatorial_optimization": {
        "easy": ["coin_change_dynamic_programming", "bin_packing_ffd", "assignment_matching"],
        "normal": ["knapsack_selection", "linear_program_vertex", "set_cover_small", "robust_scenario_optimization"],
        "hard": ["facility_location", "traveling_salesman_exact", "maximum_independent_set"],
    },
    "scheduling_resource": {
        "easy": ["interval_scheduling", "project_critical_path", "deadline_job_selection"],
        "normal": ["weighted_interval_scheduling", "machine_assignment", "workforce_scheduling", "maintenance_scheduling"],
        "hard": ["jobshop_scheduling", "flowshop_scheduling", "course_timetabling"],
    },
    "simulation": {
        "easy": ["series_parallel_reliability", "sir_reproduction_number", "random_walk"],
        "normal": ["discrete_event_queue", "inventory_monte_carlo", "traffic_simulation", "risk_scenario_simulation"],
        "hard": ["diffusion_simulation", "service_capacity_simulation", "epidemic_monte_carlo"],
    },
    "physical_modeling": {
        "easy": ["dc_circuit_analysis", "projectile_motion", "torque_balance"],
        "normal": ["heat_conduction", "spring_mass_energy", "thin_lens_optics", "radioactive_decay"],
        "hard": ["bernoulli_flow", "orbital_velocity", "thermal_energy_balance"],
    },
    "ode_control": {
        "easy": ["logistic_population", "euler_ode", "chemical_kinetics", "newton_cooling"],
        "normal": ["runge_kutta_ode", "sir_ode", "damped_oscillator"],
        "hard": ["predator_prey", "pid_step_response", "state_space_simulation"],
    },
    "signal_processing": {
        "easy": ["signal_moving_average", "median_filter", "discrete_convolution", "lowpass_iir"],
        "normal": ["fft_dominant_frequency", "peak_detection", "signal_resampling"],
        "hard": ["autocorrelation_signal", "snr_estimation", "cross_correlation_lag"],
    },
    "computational_geometry": {
        "easy": ["point_in_polygon", "polygon_area", "segment_intersection", "coordinate_transform"],
        "normal": ["convex_hull", "closest_pair", "nearest_site"],
        "hard": ["circle_fit", "spatial_clustering", "obstacle_path"],
    },
    "operations_planning": {
        "easy": ["transportation_flow", "two_asset_portfolio", "eoq_inventory", "production_planning"],
        "normal": ["blending_linear_program", "energy_dispatch", "warehouse_allocation"],
        "hard": ["vehicle_routing", "water_resource_allocation", "multi_period_budget"],
    },
    "sequence_discrete": {
        "easy": ["kmp_string_matching", "prefix_sum_queries", "sliding_window_extreme", "union_find_connectivity"],
        "normal": ["longest_increasing_subsequence", "subset_sum", "cellular_automaton"],
        "hard": ["resource_allocation_dp", "matrix_chain_order", "finite_horizon_game"],
    },
}


NORMAL_REQUIREMENT = (
    "除主结果外，还应给出至少一项可由公开输入复算的质量指标，"
    "并说明缺失、并列或边界情况的处理方式。"
)


HARD_REQUIREMENTS = {
    "mathematical_computing": "使用独立残差或误差界核对结果，并说明精度设置变化是否影响主要结论。",
    "statistics_probability": "报告不确定性或敏感性结果，并核对概率、权重和统计结论之间的一致性。",
    "tabular_machine_learning": "使用仅由训练记录拟合的验证方案与简单基线比较，并报告预测质量和稳定性。",
    "time_series": "采用保持时间顺序的回测并与朴素基线比较，不得使用未来真实值选择模型。",
    "natural_language_processing": "明确文本规范化、空文本与并列结果规则，并报告可复算的覆盖率或预测质量。",
    "graph_network": "逐项核对输出只使用允许边，并检查守恒、连通、唯一性或目标值等适用条件。",
    "combinatorial_optimization": "逐项报告可行性，并给出可复算的上界、下界或最优性差距；近似解必须明确说明。",
    "scheduling_resource": "逐项核对资源互斥、释放时间、先后关系和兼容性，并报告目标值及一个可复算下界。",
    "simulation": "使用固定种子分批重复计算，报告区间或批间波动，并说明重复次数是否足以支持结论。",
    "physical_modeling": "给出量纲核对和至少一个极限情形或守恒关系检查，说明异常参数的处理方式。",
    "ode_control": "使用步长缩小或独立离散方式检查数值稳定性，并核对状态约束、峰值和终值。",
    "signal_processing": "明确边界和采样规则，并从时域与频域中至少两个可复算量核对主要结论。",
    "computational_geometry": "显式处理共线、重合和边界退化情形，并使用公开容差检查几何关系。",
    "operations_planning": "逐期列出供需、容量、库存和预算余量，并报告目标值及可行性检查结果。",
    "sequence_discrete": "除目标值外重建一个具体解并复算其有效性，同时说明时间和空间复杂度。",
}


SCHEMA_IDS = ("wide_table", "relational_split", "long_table", "json_payload")
OBJECTIVE_IDS = ("accuracy", "efficiency", "robustness", "balanced")


def family_difficulty_map() -> dict[str, str]:
    result: dict[str, str] = {}
    for levels in DIFFICULTY_BY_DIRECTION.values():
        for difficulty, families in levels.items():
            for family in families:
                if family in result:
                    raise ValueError(f"duplicate difficulty assignment: {family}")
                result[family] = difficulty
    return result
