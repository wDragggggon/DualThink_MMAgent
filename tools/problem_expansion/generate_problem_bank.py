#!/usr/bin/env python3
"""Generate a deterministic, compositional public problem bank."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from .audit_problem_bank import audit_problem_bank, write_report
    from .catalog import DIRECTIONS, GENERIC_OBJECTIVES, SCENES, SCHEMA_VARIANTS, validate_catalog
    from .trajectory_scenarios import write_trajectory_plan
except ImportError:  # Support direct script execution.
    from audit_problem_bank import audit_problem_bank, write_report
    from catalog import DIRECTIONS, GENERIC_OBJECTIVES, SCENES, SCHEMA_VARIANTS, validate_catalog
    from trajectory_scenarios import write_trajectory_plan


DEFAULT_OUTPUT = Path("agentic_training/problems")
VALIDATION_RATIO = 0.05


SCENE_BY_ID = {scene[0]: scene for scene in SCENES}


# Prevent mechanically valid but implausible pairings such as optics in finance.
DIRECTION_SCENES = {
    "mathematical_computing": ["smart_factory", "renewable_energy", "construction", "aerospace", "ocean_observation", "pharma_research", "environment_monitoring", "sports_science"],
    "statistics_probability": ["clinical_service", "digital_education", "financial_service", "environment_monitoring", "ecommerce", "sports_science", "pharma_research", "community_service"],
    "tabular_machine_learning": ["clinical_service", "smart_factory", "digital_education", "financial_service", "ecommerce", "precision_agriculture", "telecom_network", "sports_science", "tourism", "pharma_research"],
    "time_series": ["urban_transit", "clinical_service", "smart_factory", "renewable_energy", "logistics_hub", "ecommerce", "environment_monitoring", "precision_agriculture", "telecom_network", "tourism"],
    "natural_language_processing": ["clinical_service", "digital_education", "financial_service", "ecommerce", "public_safety", "tourism", "digital_media", "community_service"],
    "graph_network": ["urban_transit", "smart_factory", "renewable_energy", "logistics_hub", "telecom_network", "public_safety", "construction", "aerospace", "ocean_observation", "community_service"],
    "combinatorial_optimization": ["urban_transit", "clinical_service", "smart_factory", "renewable_energy", "logistics_hub", "digital_education", "ecommerce", "precision_agriculture", "public_safety", "community_service"],
    "scheduling_resource": ["urban_transit", "clinical_service", "smart_factory", "logistics_hub", "digital_education", "public_safety", "construction", "tourism", "pharma_research", "community_service"],
    "simulation": ["urban_transit", "clinical_service", "smart_factory", "renewable_energy", "logistics_hub", "environment_monitoring", "public_safety", "sports_science", "aerospace", "community_service"],
    "physical_modeling": ["smart_factory", "renewable_energy", "environment_monitoring", "construction", "sports_science", "aerospace", "ocean_observation", "pharma_research"],
    "ode_control": ["clinical_service", "smart_factory", "renewable_energy", "environment_monitoring", "precision_agriculture", "aerospace", "ocean_observation", "pharma_research"],
    "signal_processing": ["clinical_service", "smart_factory", "renewable_energy", "environment_monitoring", "telecom_network", "public_safety", "sports_science", "aerospace", "ocean_observation"],
    "computational_geometry": ["urban_transit", "smart_factory", "logistics_hub", "precision_agriculture", "public_safety", "construction", "sports_science", "tourism", "aerospace", "ocean_observation"],
    "operations_planning": ["urban_transit", "clinical_service", "smart_factory", "renewable_energy", "logistics_hub", "financial_service", "ecommerce", "precision_agriculture", "community_service"],
    "sequence_discrete": ["smart_factory", "logistics_hub", "digital_education", "financial_service", "ecommerce", "telecom_network", "public_safety", "digital_media"],
}

MAX_COMBINATIONS = sum(
    len(scene_ids) * len(SCHEMA_VARIANTS) * len(GENERIC_OBJECTIVES) * len(DIRECTIONS[direction]["families"])
    for direction, scene_ids in DIRECTION_SCENES.items()
)


FIELD_DESCRIPTIONS = {
    "case_id": "独立计算案例标识。",
    "observation_id": "统计观测标识。",
    "sample_id": "样本或采样点标识。",
    "record_id": "输入记录标识。",
    "row_id": "时序行标识。",
    "edge_id": "网络边标识。",
    "item_id": "候选项目、物品或节点标识。",
    "operation_id": "待调度工序标识。",
    "scenario_id": "仿真参数情景标识。",
    "point_id": "二维点标识。",
    "lower": "搜索或积分区间下界。",
    "upper": "搜索或积分区间上界。",
    "initial": "迭代算法初值。",
    "coefficients": "按最高次项到常数项排列的多项式系数 JSON 数组。",
    "nodes": "自变量节点 JSON 数组，已按升序排列。",
    "values": "与 nodes 一一对应的观测值 JSON 数组。",
    "matrix": "数值矩阵的 JSON 二维数组。",
    "vector": "线性方程或初始向量的 JSON 数组。",
    "group": "观测所属实验组、互斥组或候选类别。",
    "feature_x": "第一个连续统计特征。",
    "feature_y": "第二个连续统计特征。",
    "outcome": "二元事件结果，1 表示事件发生。",
    "weight": "观测权重或物品重量。",
    "split": "公开数据用途；train 表示可拟合记录，predict 表示待输出记录。",
    "binary_target": "二分类目标；predict 行留空。",
    "class_target": "多分类目标；predict 行留空。",
    "numeric_target": "连续预测目标；predict 行留空。",
    "series_id": "独立时间序列或信号标识。",
    "timestamp": "递增时间索引。",
    "is_future": "是否属于待预测区间，1 表示未来。",
    "text": "待分析的中文文本。",
    "query": "检索或匹配查询。",
    "label": "公开训练标签；predict 行留空。",
    "topic": "公开训练主题；predict 行留空。",
    "source": "边的起点节点。",
    "target": "边的终点节点。",
    "capacity": "边、资源、容器或方案的容量上限。",
    "cost": "选择、使用或运输的单位成本。",
    "value": "数值观测、属性值或候选收益。",
    "resource_a": "第一类离散资源消耗。",
    "resource_b": "第二类离散资源消耗。",
    "covers": "该候选可覆盖的需求元素 JSON 数组。",
    "conflicts": "与当前候选互斥的 item_id；空值表示无显式互斥。",
    "job_id": "作业或活动标识。",
    "sequence": "工序顺序号或离散数值序列。",
    "compatible_resources": "可以执行该工序的资源标识 JSON 数组。",
    "duration": "不可抢占处理时长。",
    "release_time": "最早允许开始时间。",
    "due_time": "期望完成截止时间。",
    "priority": "任务优先级或逾期权重。",
    "arrival_rate": "单位时间平均到达率。",
    "service_rate": "单个服务资源的单位时间服务率。",
    "demand_mean": "随机需求均值。",
    "demand_std": "随机需求标准差。",
    "event_probability": "单次随机事件发生概率。",
    "impact": "事件发生时的损失或影响量。",
    "mass": "质量，单位 kg。",
    "length": "长度或力臂，单位 m。",
    "angle_deg": "角度，单位 degree。",
    "initial_velocity": "初速度，单位 m/s。",
    "force": "外力大小，单位 N。",
    "spring_constant": "弹簧劲度系数，单位 N/m。",
    "focal_length": "薄透镜焦距，单位 m。",
    "object_distance": "物距，单位 m。",
    "area_in": "入口横截面积，单位 m^2。",
    "area_out": "出口横截面积，单位 m^2。",
    "fluid_velocity": "入口流速，单位 m/s。",
    "voltage": "电压，单位 V。",
    "resistance": "电阻，单位 ohm。",
    "initial_state": "微分方程初始状态 JSON 数组。",
    "t_start": "积分起始时间。",
    "t_end": "积分终止时间。",
    "step_size": "数值积分步长。",
    "time": "采样时间或物理过程持续时间。",
    "sampling_rate": "每秒采样点数，单位 Hz。",
    "x": "二维横坐标。",
    "y": "二维纵坐标。",
    "x2": "线段第二端点横坐标。",
    "y2": "线段第二端点纵坐标。",
    "polygon_id": "多边形或障碍物标识。",
    "vertex_order": "顶点在多边形边界中的顺序。",
    "entity_id": "规划对象标识。",
    "period": "离散规划期。",
    "demand": "该对象在该期的需求量。",
    "unit_cost": "单位决策成本。",
    "unit_value": "单位决策收益。",
    "holding_cost": "单位期末库存成本。",
    "text_a": "主字符串。",
    "text_b": "模式串或比较字符串。",
    "rules": "离散演化规则 JSON 对象。",
}


PARAMETER_DESCRIPTIONS = {
    "alpha": "事件阈值或算法超参数；具体用途由当前任务目标说明。",
    "outcomes": "离散随机变量的全部可能取值，顺序与 probabilities 一一对应。",
    "probabilities": "outcomes 中各取值对应的概率质量，使用前应检查并归一化。",
    "event_definition": "需要计算概率的事件定义。",
    "positive_words": "计为正向情感的词语列表。",
    "negative_words": "计为负向情感的词语列表。",
    "text_column": "需要处理的文本字段名。",
    "target_column": "训练阶段使用的目标字段名。",
    "feature_columns": "参与计算或建模的输入字段列表。",
    "analysis_column": "执行统计分析的数值字段名。",
    "group_column": "区分比较组别的字段名。",
    "data_role": "公开数据字段在本任务中的计算关系。",
    "equation": "本任务采用的公开计算方程。",
    "equations": "本任务采用的公开方程组。",
    "objective": "需要优化的目标及方向。",
    "metric": "用于衡量结果质量的指标。",
    "result_metric": "结果中必须报告的量化指标。",
    "method": "题目指定或建议采用的计算方法。",
    "tolerance": "数值算法的停止容差。",
    "solver_tolerance": "数值求解器的停止容差。",
    "numeric_tolerance": "数值比较或约束检查使用的容差。",
    "max_iterations": "迭代算法允许的最大迭代次数。",
    "random_seed": "保证随机过程可复现的随机种子。",
    "confidence_level": "区间估计或检验使用的置信水平。",
    "threshold": "判定事件、类别或异常状态的阈值。",
    "window": "滚动计算或局部处理使用的窗口长度。",
    "window_size": "滚动计算或局部处理使用的窗口长度。",
    "history_window": "仅使用历史记录计算统计量的窗口长度。",
    "horizon": "需要模拟或预测的未来步数。",
    "top_k": "按得分返回的前 K 个结果数量。",
    "folds": "交叉验证的折数。",
    "train_split": "用于拟合模型的数据分区名称。",
    "prediction_split": "需要生成输出的数据分区名称。",
    "tie_break": "多个结果同分时使用的稳定选择规则。",
    "language": "输入文本采用的语言或语言区域标识。",
    "token_unit": "文本切分和计数时采用的基本单位。",
    "allow_preemption": "工序执行过程中是否允许中断后继续。",
    "boundary_included": "几何边界上的点是否视为位于区域内部。",
    "continuous_decisions": "决策变量是否允许取连续值。",
    "integer_decisions": "决策变量是否必须取整数。",
    "directed": "网络边是否具有方向。",
    "strict": "序列关系是否要求严格不等。",
    "unlimited_use": "每个候选元素是否允许重复使用。",
    "forecast_all_future_rows": "是否需要为所有未来记录生成预测。",
    "return_path": "结果中是否需要包含重建后的路径。",
    "return_reconstruction": "结果中是否需要给出一个可行解的具体重建。",
    "return_all_matches": "是否返回全部匹配位置。",
    "report_peak": "结果中是否需要报告峰值及其位置。",
    "nonnegative_states": "状态变量是否必须保持非负。",
    "enforce_nonnegative": "数值积分过程中是否强制状态保持非负。",
    "same_job_order_on_resources": "同一作业的工序是否必须在各资源上保持既定顺序。",
    "known_future_features": "预测时可以提前获得的未来特征字段。",
    "season_length": "时间序列中一个完整季节周期包含的步数。",
    "time_origin": "排程或仿真时间轴的起始时刻。",
    "unit_system": "物理量采用的单位制。",
    "index_base": "序列位置和查询区间采用的起始下标。",
    "epsilon": "浮点比较和几何边界判断使用的小正数容差。",
    "gravity": "计算中采用的重力加速度。",
    "gravitational_constant": "轨道计算中采用的万有引力常数。",
    "conductivity": "材料的导热系数。",
    "fluid_density": "流体密度。",
    "specific_heat": "材料或介质的比热容。",
    "central_mass": "轨道系统中心天体的质量。",
    "spring_constant": "弹簧的劲度系数。",
    "focal_length": "薄透镜的焦距。",
    "object_distance": "物体到透镜的距离。",
    "prior": "目标事件发生的先验概率。",
    "sensitivity": "条件为真时检测为阳性的概率。",
    "specificity": "条件为假时检测为阴性的概率。",
    "transition_matrix": "马尔可夫过程的状态转移概率矩阵。",
    "payoff_matrix": "零和博弈中行玩家的收益矩阵。",
    "covariance": "随机变量或资产收益之间的协方差矩阵。",
    "expected_returns": "各资产对应的期望收益率。",
    "risk_aversion": "目标函数中对风险惩罚的强度。",
    "precedence": "定义活动或工序先后关系的字段。",
    "comparison": "需要进行统计比较的组别组合。",
    "alternative": "统计检验采用的备择假设方向。",
    "stability_rule": "系统稳定运行必须满足的条件。",
    "minimum_average_quality": "混合方案需要达到的最低平均质量。",
    "minimum_service_ratio": "必须满足的最低需求服务比例。",
    "service_quantile": "库存或服务决策采用的需求分位数。",
    "smoothing_alpha": "平滑更新中新观测所占的权重。",
    "filter_alpha": "递推滤波中新观测所占的权重。",
    "ngram_order": "语言模型使用的连续字符或词项数量。",
    "distance_metric": "计算对象间距离时采用的度量。",
    "coordinates": "用于空间计算的坐标字段。",
    "candidate_coordinates": "候选设施或节点的坐标字段。",
    "depot": "路径规划中配送中心的坐标。",
    "rotation_deg": "坐标变换的旋转角度，单位为度。",
    "scale": "坐标变换的统一缩放比例。",
    "translation": "坐标变换使用的平移向量。",
}


PARAMETER_TOKEN_LABELS = {
    "absolute": "绝对", "active": "激活", "allocation": "分配", "alternative": "备择假设",
    "annual": "年度", "arrival": "到达", "average": "平均", "barrier": "边界",
    "base": "基础", "benefit": "收益", "bin": "容器", "boundary": "边界",
    "budget": "预算", "candidate": "候选", "capacity": "容量", "central": "中心",
    "cluster": "簇", "column": "字段", "columns": "字段列表", "component": "组件",
    "confidence": "置信", "constraint": "约束", "constraints": "约束列表", "contact": "接触",
    "cost": "成本", "count": "数量", "coverage": "覆盖", "customer": "客户",
    "decision": "决策", "definition": "定义", "demand": "需求", "density": "密度",
    "difference": "差分", "distance": "距离", "duration": "时长", "edge": "边",
    "event": "事件", "expected": "期望", "feature": "特征", "filter": "滤波",
    "fixed": "固定", "flow": "流量", "fraction": "比例", "frequency": "频率",
    "group": "分组", "holding": "持有", "initial": "初始", "input": "输入",
    "interval": "区间", "item": "项目", "lag": "滞后", "length": "长度",
    "limit": "上限", "loss": "损失", "machine": "机器", "maximum": "最大",
    "minimum": "最小", "model": "模型", "node": "节点", "normalization": "归一化",
    "objective": "目标", "operation": "操作", "order": "顺序", "output": "输出",
    "pair": "配对", "period": "周期", "population": "总体", "probability": "概率",
    "query": "查询", "rate": "比率", "recovery": "恢复", "reference": "参考",
    "resource": "资源", "result": "结果", "return": "返回内容", "risk": "风险",
    "scale": "尺度", "scenario": "情景", "segment": "分段", "selection": "选择",
    "service": "服务", "signal": "信号", "size": "规模", "smoothing": "平滑",
    "source": "源点", "specific": "特定", "stage": "阶段", "start": "起点",
    "state": "状态", "statistic": "统计量", "step": "步长", "supply": "供给",
    "target": "目标", "text": "文本", "time": "时间", "total": "总量",
    "translation": "平移", "unit": "单位", "upper": "上界", "value": "数值",
    "vector": "向量", "warehouse": "仓库", "weight": "权重",
}


def parameter_description(name: str, value: Any) -> str:
    if name in PARAMETER_DESCRIPTIONS:
        return PARAMETER_DESCRIPTIONS[name]
    if name.endswith("_column"):
        return "题目中承担相应用途的输入字段名。"
    if name.endswith("_columns"):
        return "题目中承担相应用途的输入字段列表。"
    if name.endswith("_candidates") or name.endswith("_options"):
        return "算法需要比较或选择的候选取值列表。"
    if name.endswith("_probability"):
        return "对应随机事件发生的概率，取值应位于 0 到 1。"
    if name.endswith("_rate") or name.endswith("_ratio") or name.endswith("_fraction"):
        return "对应过程使用的比率或比例参数。"
    if name.endswith("_threshold"):
        return "对应判定规则使用的阈值。"
    if name.endswith("_count") or name.endswith("_size"):
        return "对应对象、资源或结构的数量规模。"
    if name.endswith("_cost"):
        return "对应决策项的成本参数。"
    if name.endswith("_capacity"):
        return "对应资源或容器的容量上限。"
    if isinstance(value, bool):
        return "控制是否启用该公开规则的布尔开关。"
    if isinstance(value, list):
        return "该任务使用的一组公开候选值、字段或结构参数。"
    if isinstance(value, dict):
        return "该任务使用的公开映射关系。"
    return "该任务使用的公开计算参数，具体作用由参数名和任务目标共同确定。"


def stable_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def json_value(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


# These values are useful to the generator or evaluator but must never become
# model-visible task data. Public problem semantics live in the natural goal,
# input files, hard requirements and output contract instead.
INTERNAL_ONLY_CONFIG_KEYS = {
    "alpha_candidates",
    "bootstrap_samples",
    "c_candidates",
    "data_role",
    "expected_fraction",
    "feature_columns",
    "features",
    "folds",
    "iterations",
    "kernel",
    "lag_candidates",
    "max_estimators",
    "max_iterations",
    "method",
    "metric",
    "model",
    "neighbors",
    "normalize",
    "normalization",
    "objective",
    "operation",
    "quadrature",
    "random_seed",
    "regularization",
    "replications",
    "result_metric",
    "solver_tolerance",
    "standardize",
    "tolerance",
    "vectorizer",
    "verify",
}


# Several historical families differ only by the algorithm used to generate a
# teacher solution. Once methods are hidden, they are the same public problem
# family and must stay in the same split and overlap group.
PUBLIC_FAMILY_GROUPS = {
    "bisection_root": "scalar_root_solving",
    "newton_monotone_root": "scalar_root_solving",
    "binary_classification": "binary_tabular_prediction",
    "knn_classification": "binary_tabular_prediction",
    "multiclass_classification": "multiclass_tabular_prediction",
    "svm_classification": "multiclass_tabular_prediction",
    "tabular_regression": "tabular_continuous_prediction",
    "regularized_linear_model": "tabular_continuous_prediction",
    "gradient_boosting_regression": "tabular_continuous_prediction",
    "time_series_forecasting": "time_series_future_prediction",
    "exponential_smoothing": "time_series_future_prediction",
    "autoregressive_forecast": "time_series_future_prediction",
    "seasonal_naive": "time_series_future_prediction",
    "trend_seasonal_regression": "time_series_future_prediction",
    "text_topic_classification": "supervised_text_classification",
    "naive_bayes_text": "supervised_text_classification",
    "discrete_event_queue": "queue_delay_simulation",
    "traffic_simulation": "queue_delay_simulation",
    "runge_kutta_ode": "first_order_ode_trajectory",
    "euler_ode": "first_order_ode_trajectory",
    "signal_moving_average": "signal_smoothing",
    "median_filter": "signal_smoothing",
    "lowpass_iir": "signal_smoothing",
}


def public_family(family: str) -> str:
    return PUBLIC_FAMILY_GROUPS.get(family, family)


DIRECTION_PUBLIC_BASE_FIELDS = {
    "statistics_probability": {"case_id"},
    "tabular_machine_learning": {"split", "feature_a", "feature_b", "feature_c", "category"},
    "time_series": {"series_id", "timestamp", "value", "promotion", "external_index", "is_future"},
    "natural_language_processing": {"split"},
    "graph_network": {"source", "target"},
    "simulation": {
        "arrival_rate", "service_rate", "demand_mean", "demand_std",
        "capacity", "event_probability", "impact",
    },
    "scheduling_resource": {
        "job_id", "sequence", "compatible_resources", "duration",
        "release_time", "due_time", "priority",
    },
    "ode_control": {
        "initial_state", "t_start", "t_end", "step_size",
        "parameter_a", "parameter_b", "parameter_c", "setpoint",
    },
    "signal_processing": {"series_id", "time", "value", "sampling_rate"},
    "computational_geometry": {"case_id"},
    "operations_planning": {"entity_id", "period"},
}


FAMILY_PUBLIC_FIELD_OVERRIDES = {
    "bayes_diagnostic": {"case_id", "outcome"},
    "markov_stationary": {"case_id"},
    "probability_expectation": {"case_id"},
    "zero_sum_game_2x2": {"case_id"},
    "binary_classification": {"binary_target"},
    "knn_classification": {"binary_target"},
    "multiclass_classification": {"class_target"},
    "svm_classification": {"class_target"},
    "tabular_regression": {"numeric_target"},
    "regularized_linear_model": {"numeric_target"},
    "gradient_boosting_regression": {"numeric_target"},
    "feature_selection_cv": {"numeric_target"},
    "text_topic_classification": {"text", "topic"},
    "naive_bayes_text": {"text", "label"},
    "projectile_motion": {"initial_velocity", "angle_deg"},
    "spring_mass_energy": {"mass", "length", "spring_constant"},
    "thermal_energy_balance": {"mass", "temperature_left", "temperature_right"},
    "orbital_velocity": {"length"},
    "convex_hull": {"x", "y"},
    "point_in_polygon": {"x", "y", "polygon_id", "vertex_order", "query_x", "query_y"},
    "polygon_area": {"x", "y", "polygon_id", "vertex_order"},
    "nearest_site": {"x", "y", "query_x", "query_y"},
    "coordinate_transform": {"x", "y"},
    "obstacle_path": {"x", "y", "polygon_id", "vertex_order"},
    "longest_increasing_subsequence": {"sequence"},
    "matrix_chain_order": {"sequence"},
    "prefix_sum_queries": {"sequence"},
    "sliding_window_extreme": {"sequence"},
    "union_find_connectivity": {"sequence"},
    "finite_horizon_game": {"sequence"},
    "subset_sum": {"sequence", "target"},
    "cellular_automaton": {"sequence", "rules"},
    "linear_program_vertex": {"cost", "value", "weight", "resource_a", "resource_b"},
    "robust_scenario_optimization": {"cost", "value", "weight"},
}


def _setting_tokens(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set().union(*(_setting_tokens(item) for item in value.values()), set())
    if isinstance(value, (list, tuple, set)):
        return set().union(*(_setting_tokens(item) for item in value), set())
    if not isinstance(value, str):
        return set()
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", value))


def public_rows(
    direction: str,
    family: str,
    primary_key: str,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    available = set(rows[0])
    selected = {primary_key}
    selected.update(DIRECTION_PUBLIC_BASE_FIELDS.get(direction, set()))
    selected.update(FAMILY_PUBLIC_FIELD_OVERRIDES.get(family, set()))
    selected.update(_setting_tokens(FAMILY_SETTINGS[family]) & available)
    ordered = [field for field in rows[0] if field in selected]
    return [{field: row[field] for field in ordered} for row in rows]


def public_configuration(config: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in config.items()
        if key not in INTERNAL_ONLY_CONFIG_KEYS
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: json_value(row.get(field, "")) for field in fields})


def round_number(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


FAMILY_SETTINGS: dict[str, dict[str, Any]] = {
    # Mathematical computing
    "bisection_root": {"data_role": "coefficients define p(x); solve p(x)=0 on [lower, upper]", "result_metric": "root_and_absolute_residual"},
    "finite_difference_derivative": {"data_role": "coefficients define p(x); estimate p'(initial)", "difference_step": 0.0001},
    "least_squares_line": {"data_role": "nodes are x and values are y", "result_metric": "slope_intercept_rmse"},
    "linear_system_solving": {"data_role": "solve matrix multiplied by x equals vector", "result_metric": "solution_and_l2_residual"},
    "newton_monotone_root": {"data_role": "coefficients define p(x); start from initial", "result_metric": "root_iterations_residual"},
    "nonlinear_scalar_optimization": {"data_role": "coefficients define p(x); minimize on [lower, upper]", "result_metric": "argmin_and_minimum"},
    "numerical_integration": {"data_role": "coefficients define p(x); integrate on [lower, upper]", "quadrature": "composite_simpson"},
    "polynomial_evaluation": {"data_role": "coefficients define p(x); evaluate p(initial) and p'(initial)"},
    "piecewise_interpolation": {"data_role": "nodes and values are interpolation observations; query at initial", "method": "piecewise_linear"},
    "power_eigenvalue": {"data_role": "matrix is square; vector is the starting vector", "normalization": "l2"},
    # Statistics and probability
    "bayes_diagnostic": {"prior": 0.12, "sensitivity": 0.91, "specificity": 0.87, "result_metric": "posterior_given_positive"},
    "markov_stationary": {"transition_matrix": [[0.72, 0.18, 0.10], [0.20, 0.65, 0.15], [0.12, 0.28, 0.60]], "result_metric": "stationary_distribution"},
    "outlier_zscore": {"analysis_column": "value", "threshold": 2.5, "method": "median_and_mad"},
    "pca_variance": {"feature_columns": ["value", "feature_x", "feature_y"], "standardize": True},
    "probability_expectation": {
        "outcomes": [0, 1, 2, 3],
        "probabilities": [0.1, 0.25, 0.4, 0.25],
        "event_definition": "outcome <= alpha",
    },
    "queueing_mm1": {"arrival_column": "feature_x", "service_column": "weight", "stability_rule": "arrival_rate < service_rate"},
    "zero_sum_game_2x2": {"payoff_matrix": [[3.0, -1.0], [0.0, 2.0]], "result_metric": "mixed_strategies_and_game_value"},
    "confidence_interval": {"analysis_column": "value", "confidence_level": 0.95},
    "hypothesis_test": {"analysis_column": "value", "group_column": "group", "comparison": "A_vs_B", "alternative": "two_sided"},
    "bootstrap_interval": {"analysis_column": "value", "statistic": "median", "confidence_level": 0.95},
    # Tabular ML
    "binary_classification": {"target_column": "binary_target", "metric": "accuracy_and_log_loss"},
    "multiclass_classification": {"target_column": "class_target", "metric": "macro_f1"},
    "nearest_centroid_clustering": {"feature_columns": ["feature_a", "feature_b", "feature_c"], "cluster_count": 3},
    "tabular_regression": {"target_column": "numeric_target", "metric": "mae"},
    "regularized_linear_model": {"target_column": "numeric_target", "regularization": "ridge", "alpha_candidates": [0.1, 1.0, 10.0]},
    "knn_classification": {"target_column": "binary_target", "neighbors": [3, 5, 9], "metric": "accuracy"},
    "svm_classification": {"target_column": "class_target", "kernel": "rbf", "c_candidates": [0.5, 1.0, 2.0]},
    "gradient_boosting_regression": {"target_column": "numeric_target", "metric": "mae", "max_estimators": 100},
    "isolation_anomaly": {"feature_columns": ["feature_a", "feature_b", "feature_c"], "expected_fraction": 0.05},
    "feature_selection_cv": {"target_column": "numeric_target", "metric": "cross_validated_mae", "folds": 4},
    # Time series
    "forecast_inventory": {"target_column": "value", "decision": "order_quantity_by_series", "service_quantile": 0.9},
    "sequence_pattern_detection": {"target_column": "value", "pattern": "three_consecutive_increases"},
    "time_series_forecasting": {"target_column": "value", "metric": "mae", "forecast_all_future_rows": True},
    "exponential_smoothing": {"target_column": "value", "alpha_candidates": [0.2, 0.5, 0.8]},
    "autoregressive_forecast": {"target_column": "value", "lag_candidates": [3, 7, 12]},
    "seasonal_naive": {"target_column": "value", "metric": "mae"},
    "trend_seasonal_regression": {"target_column": "value", "features": ["linear_trend", "seasonal_sine_cosine"]},
    "change_point_detection": {"target_column": "value", "minimum_segment": 8},
    "rolling_anomaly": {"target_column": "value", "history_window": 12, "z_threshold": 3.0},
    "volatility_forecast": {"target_column": "value", "return_definition": "first_difference", "window": 10},
    # NLP
    "cosine_text_retrieval": {"text_column": "text", "query_column": "query", "vectorizer": "tfidf", "top_k": 5},
    "document_similarity": {"text_column": "text", "metric": "cosine_tfidf", "return_top_pairs": 10},
    "edit_distance": {"text_columns": ["text", "query"], "normalize": True},
    "keyword_frequency": {"text_column": "text", "top_k": 10, "minimum_length": 2},
    "sentiment_lexicon": {"text_column": "text", "positive_words": ["稳定", "高效", "清晰", "满意", "可靠"], "negative_words": ["延迟", "故障", "模糊", "不满", "拥堵"]},
    "text_deduplication": {"text_column": "text", "similarity_threshold": 0.8},
    "text_topic_classification": {"target_column": "topic", "metric": "macro_f1"},
    "naive_bayes_text": {"target_column": "label", "smoothing_alpha": 1.0},
    "ngram_language_score": {"text_column": "text", "ngram_order": 2, "smoothing_alpha": 1.0},
    "dictionary_entity_extraction": {"text_column": "text", "dictionary_column": "entity_dictionary", "longest_match": True},
    # Graph and networks
    "bipartite_matching_small": {"edge_filter": "source_partition != target_partition", "objective": "maximum_cardinality_then_minimum_weight"},
    "cycle_graph_coloring": {"objective": "minimum_color_count", "verify": "adjacent_nodes_have_different_colors"},
    "maximum_flow_small": {"edge_value": "capacity", "objective": "maximum_source_sink_flow"},
    "minimum_spanning_tree": {"edge_value": "weight", "objective": "minimum_total_weight"},
    "shortest_path_network": {"edge_value": "weight", "objective": "minimum_path_weight", "return_path": True},
    "min_cost_flow_network": {"edge_capacity": "capacity", "edge_cost": "cost", "required_flow": 8},
    "connected_components": {"edge_filter": "allowed == 1", "return": "component_id_per_node"},
    "node_centrality": {"metric": "degree_centrality", "return_top_k": 5},
    "topological_sort": {"edge_filter": "source numeric index < target numeric index", "tie_break": "node_id"},
    "label_propagation": {"seed_labels": {"N01": "A", "N02": "A", "N03": "B"}, "iterations": 20},
    # Combinatorial optimization
    "assignment_matching": {"left_entities": "item_id", "right_entities": "eligible_resources", "pair_cost": "cost", "resource_capacity": 3},
    "bin_packing_ffd": {"item_size": "weight", "bin_capacity": 40, "objective": "minimum_bins"},
    "coin_change_dynamic_programming": {"denomination": "cost", "objective": "minimum_number_of_coins", "unlimited_use": True},
    "facility_location": {"candidate_coordinates": ["x", "y"], "fixed_cost": "open_cost", "demand": "demand", "capacity": "service_capacity"},
    "knapsack_selection": {"objective_value": "value", "constraints": ["weight", "resource_a", "resource_b"]},
    "linear_program_vertex": {"decision_bounds": [0, 1], "objective_value": "value", "continuous_decisions": True},
    "robust_scenario_optimization": {"base_value": "value", "scenario_multipliers": [0.75, 1.0, 1.2], "objective": "maximize_worst_case_value"},
    "set_cover_small": {"coverage_column": "covers", "selection_cost": "cost", "universe": [f"U{i}" for i in range(1, 15)]},
    "traveling_salesman_exact": {"coordinates": ["x", "y"], "distance": "euclidean", "return_to_start": True},
    "maximum_independent_set": {"conflict_column": "conflicts", "node_value": "value", "objective": "maximum_total_value"},
    # Scheduling
    "interval_scheduling": {"interval": ["release_time", "due_time"], "objective": "maximum_selected_count"},
    "jobshop_scheduling": {"precedence": ["job_id", "sequence"], "machine_options": "compatible_resources", "objective": "makespan"},
    "weighted_interval_scheduling": {"interval": ["release_time", "due_time"], "weight": "priority", "objective": "maximum_weight"},
    "workforce_scheduling": {"coverage_periods": 24, "shift_length": 8, "minimum_coverage": [2, 2, 3, 3, 2, 1]},
    "flowshop_scheduling": {"precedence": ["job_id", "sequence"], "same_job_order_on_resources": True, "objective": "makespan"},
    "course_timetabling": {"rooms": 4, "time_slots": 12, "conflict_group": "job_id", "objective": "minimum_soft_penalty"},
    "deadline_job_selection": {"processing_time": "duration", "deadline": "due_time", "value": "priority"},
    "maintenance_scheduling": {"window": ["release_time", "due_time"], "duration": "duration", "objective": "minimum_weighted_downtime"},
    "project_critical_path": {"activity": "operation_id", "predecessor_order": ["job_id", "sequence"], "duration": "duration"},
    "machine_assignment": {"machine_options": "compatible_resources", "load": "duration", "objective": "minimum_maximum_load"},
    # Simulation
    "series_parallel_reliability": {"component_probability": "event_probability", "topology": "three_parallel_groups_in_series"},
    "sir_reproduction_number": {"transmission_rate": 0.28, "recovery_rate": 0.11, "population": 1000},
    "discrete_event_queue": {"arrival_rate": "arrival_rate", "service_rate": "service_rate", "servers": 2},
    "inventory_monte_carlo": {"demand_distribution": ["demand_mean", "demand_std"], "holding_cost": 1.0, "shortage_cost": 6.0},
    "traffic_simulation": {"arrival_rate": "arrival_rate", "road_capacity": "capacity", "metric": "mean_delay"},
    "random_walk": {"start": 0, "lower_barrier": -10, "upper_barrier": 10, "step_probability_up": 0.52},
    "diffusion_simulation": {"grid_size": 20, "diffusion_probability": 0.18, "initial_active_fraction": 0.05},
    "risk_scenario_simulation": {"event_probability": "event_probability", "loss": "impact", "metric": "mean_and_p95_loss"},
    "service_capacity_simulation": {"arrival_rate": "arrival_rate", "service_rate": "service_rate", "server_options": [1, 2, 3, 4]},
    "epidemic_monte_carlo": {"contact_probability": "event_probability", "recovery_probability": 0.12, "population": 400},
    # Physical modeling
    "dc_circuit_analysis": {"equation": "current = voltage / resistance", "result": "current_and_power"},
    "heat_conduction": {"equation": "heat_flux = conductivity * (temperature_left-temperature_right) / length", "conductivity": 16.0},
    "projectile_motion": {"model": "ideal_no_drag", "result": "flight_time_range_peak_height"},
    "spring_mass_energy": {"spring_constant": "spring_constant", "displacement": "length", "result": "elastic_energy_and_natural_frequency"},
    "bernoulli_flow": {"fluid_density": 1000.0, "inputs": ["area_in", "area_out", "fluid_velocity"], "result": "downstream_velocity_and_pressure_change"},
    "thin_lens_optics": {"focal_length": "focal_length", "object_distance": "object_distance", "result": "image_distance_and_magnification"},
    "radioactive_decay": {"equation": "remaining = mass * exp(-decay_rate*time)", "result": "remaining_and_half_life"},
    "torque_balance": {"force": "force", "lever_arm": "length", "result": "torque"},
    "orbital_velocity": {"central_mass": 5.972e24, "radius_scale": 1000000.0, "gravitational_constant": 6.6743e-11},
    "thermal_energy_balance": {"specific_heat": 4186.0, "result": "heat_and_equilibrium_temperature"},
    # ODE and control
    "logistic_population": {"equation": "dy/dt = parameter_a*y*(1-y/parameter_c)"},
    "runge_kutta_ode": {"equation": "dy/dt = parameter_a*y-parameter_b*y*y", "method": "rk4"},
    "euler_ode": {"equation": "dy/dt = -parameter_a*y+parameter_b", "method": "explicit_euler"},
    "sir_ode": {"equations": "dS=-a*S*I/N; dI=a*S*I/N-b*I; dR=b*I", "population": 1000.0},
    "predator_prey": {"equations": "dx=a*x-b*x*y; dy=-c*y+b*x*y"},
    "pid_step_response": {"plant": "dy/dt=(-y+u)/parameter_c", "kp": 1.2, "ki": 0.25, "kd": 0.05},
    "state_space_simulation": {"state_matrix": [[0.0, 1.0], [-1.0, -0.3]], "input_vector": [0.0, 1.0]},
    "damped_oscillator": {"equation": "x'' + parameter_a*x' + parameter_b*x = 0"},
    "chemical_kinetics": {"equation": "dc/dt = -parameter_a*c", "enforce_nonnegative": True},
    "newton_cooling": {"equation": "dT/dt = -parameter_a*(T-parameter_c)"},
    # Signal processing
    "signal_moving_average": {"operation": "centered_moving_average", "boundary": "shortened_window"},
    "median_filter": {"operation": "centered_median", "boundary": "shortened_window"},
    "fft_dominant_frequency": {"operation": "rfft", "exclude_dc": True},
    "discrete_convolution": {"kernel": [0.25, 0.5, 0.25], "mode": "same"},
    "autocorrelation_signal": {"maximum_lag": 40, "normalize": True},
    "peak_detection": {"threshold": 0.8, "minimum_distance": 5},
    "lowpass_iir": {"equation": "y[t]=alpha*x[t]+(1-alpha)*y[t-1]"},
    "signal_resampling": {"new_sampling_rate": 40, "method": "linear_interpolation"},
    "snr_estimation": {"signal_band": [0.0, 0.7], "noise_definition": "residual_from_moving_average"},
    "cross_correlation_lag": {"reference_series": "SIG01", "maximum_absolute_lag": 40},
    # Computational geometry
    "convex_hull": {"method": "monotone_chain", "collinear_policy": "keep_extreme_only"},
    "point_in_polygon": {"query_columns": ["query_x", "query_y"], "boundary": "inside"},
    "closest_pair": {"coordinates": ["x", "y"], "metric": "euclidean"},
    "polygon_area": {"group": "polygon_id", "order": "vertex_order", "result": "absolute_area_and_perimeter"},
    "segment_intersection": {"segment": ["x", "y", "x2", "y2"], "pairing": "consecutive_rows"},
    "circle_fit": {"coordinates": ["x", "y"], "method": "linear_least_squares"},
    "spatial_clustering": {"coordinates": ["x", "y"], "cluster_count": 3},
    "nearest_site": {"site_rows": "first_10_points", "queries": ["query_x", "query_y"]},
    "coordinate_transform": {"rotation_deg": 25.0, "scale": 1.2, "translation": [3.0, -2.0]},
    "obstacle_path": {"obstacles": "polygon_id_groups", "objective": "shortest_collision_free_polyline"},
    # Operations planning
    "production_planning": {"balance": "inventory[t]=inventory[t-1]+decision[t]-demand[t]", "objective": "production_plus_holding_cost"},
    "transportation_flow": {"supply": "supply", "demand": "demand", "unit_cost": "unit_cost"},
    "two_asset_portfolio": {"expected_returns": [0.06, 0.11], "covariance": [[0.02, 0.006], [0.006, 0.05]], "risk_aversion": 2.0},
    "vehicle_routing": {"coordinates": ["x", "y"], "customer_demand": "demand", "depot": [50.0, 50.0]},
    "blending_linear_program": {"quality_coefficients": [0.2, 0.5, 0.8], "minimum_average_quality": 0.55},
    "energy_dispatch": {"period_demand": "demand", "unit_capacity": "capacity", "unit_cost": "unit_cost"},
    "warehouse_allocation": {"warehouse_capacity": "capacity", "item_demand": "demand", "allocation_cost": "unit_cost"},
    "water_resource_allocation": {"available_water": "supply", "minimum_service_ratio": 0.9, "benefit": "unit_value"},
    "eoq_inventory": {"annual_demand": "demand", "ordering_cost": "unit_cost", "holding_cost": "holding_cost"},
    "multi_period_budget": {"period_cost": "unit_cost", "return": "unit_value", "minimum_per_period": 10},
    # Discrete algorithms and sequences
    "resource_allocation_dp": {"resource_costs": "sequence", "stage_values": "values", "budget": "capacity"},
    "longest_increasing_subsequence": {"strict": True, "return": "length_and_one_sequence"},
    "matrix_chain_order": {"dimensions": "absolute_nonzero_sequence_prefix", "return": "minimum_cost_and_parenthesization"},
    "kmp_string_matching": {"text": "text_a", "pattern": "text_b", "return_all_matches": True},
    "prefix_sum_queries": {"sequence": "sequence", "queries": [[0, 3], [2, 6], [1, -1]]},
    "sliding_window_extreme": {"sequence": "sequence", "window": 4, "return": "maximum_and_minimum"},
    "union_find_connectivity": {"operations": "pairs_from_consecutive_sequence_values", "node_modulus": 12},
    "finite_horizon_game": {"payoffs": "sequence", "move": "take_left_or_right", "players": 2},
    "subset_sum": {"numbers": "sequence", "target": "target", "return_reconstruction": True},
    "cellular_automaton": {"initial_state": "sequence_values_mod_2", "rule_column": "rules"},
}


def family_configuration(family: str, base: dict[str, Any]) -> dict[str, Any]:
    try:
        settings = FAMILY_SETTINGS[family]
    except KeyError as exc:
        raise KeyError(f"missing public configuration for family: {family}") from exc
    return {**base, **settings}


def validate_public_configuration() -> None:
    catalog_families = {
        family_id
        for spec in DIRECTIONS.values()
        for family_id, _, _ in spec["families"]
    }
    if set(FAMILY_SETTINGS) != catalog_families:
        missing = sorted(catalog_families - set(FAMILY_SETTINGS))
        extra = sorted(set(FAMILY_SETTINGS) - catalog_families)
        raise ValueError(f"family settings mismatch; missing={missing}, extra={extra}")
    if set(DIRECTION_SCENES) != set(DIRECTIONS):
        raise ValueError("direction-scene compatibility map does not match the catalog")
    known_scenes = set(SCENE_BY_ID)
    for direction, scene_ids in DIRECTION_SCENES.items():
        if len(scene_ids) < 4 or not set(scene_ids) <= known_scenes:
            raise ValueError(f"invalid compatible scenes for {direction}")


def build_records(direction: str, family: str, rng: random.Random) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Create compact public data with enough structure to support the direction."""
    if direction == "mathematical_computing":
        rows = []
        for index in range(12):
            matrix = [[round_number(rng.uniform(0.8, 5.0)) for _ in range(3)] for _ in range(3)]
            matrix[0][0] += 5.0
            matrix[1][1] += 5.0
            matrix[2][2] += 5.0
            nodes = [round_number(value, 3) for value in sorted(rng.uniform(-2, 2) for _ in range(6))]
            values = [round_number(0.7 * value * value - 1.3 * value + 2.0 + rng.gauss(0, 0.04)) for value in nodes]
            lower = round_number(rng.uniform(-3.0, -0.2))
            upper = round_number(rng.uniform(0.5, 4.0))
            initial = round_number(rng.uniform(max(lower, -1.0), min(upper, 1.0)))
            coefficients = [round_number(rng.uniform(-4, 4)) for _ in range(5)]
            if family == "bisection_root":
                root = rng.uniform(lower + 0.1, upper - 0.1)
                slope = rng.uniform(0.5, 3.0)
                coefficients = [round_number(slope), round_number(-slope * root)]
            elif family == "newton_monotone_root":
                root = rng.uniform(lower + 0.1, upper - 0.1)
                coefficients = [1.0, 0.0, 1.0, round_number(-(root ** 3 + root))]
            elif family == "nonlinear_scalar_optimization":
                optimum = rng.uniform(lower + 0.1, upper - 0.1)
                coefficients = [1.0, round_number(-2 * optimum), round_number(optimum * optimum + rng.uniform(0, 2))]
            elif family == "piecewise_interpolation":
                initial = round_number(rng.uniform(nodes[0], nodes[-1]))
            rows.append({
                "case_id": f"C{index + 1:03d}",
                "lower": lower,
                "upper": upper,
                "initial": initial,
                "coefficients": coefficients,
                "nodes": nodes,
                "values": values,
                "matrix": matrix,
                "vector": [round_number(rng.uniform(-8, 8)) for _ in range(3)],
            })
        return "case_id", rows, family_configuration(family, {"tolerance": 1e-6, "max_iterations": 200})

    if direction == "statistics_probability":
        rows = []
        for index in range(120):
            group = ["A", "B", "C"][index % 3]
            base = {"A": 10.0, "B": 11.2, "C": 9.4}[group]
            rows.append({
                "observation_id": f"O{index + 1:04d}",
                "case_id": f"C{index // 20 + 1:02d}",
                "group": group,
                "value": round_number(rng.gauss(base, 1.7)),
                "feature_x": round_number(rng.uniform(0, 1)),
                "feature_y": round_number(rng.uniform(-2, 2)),
                "outcome": int(rng.random() < 0.35 + 0.08 * (group == "B")),
                "weight": round_number(rng.uniform(0.5, 2.0)),
            })
        return "observation_id", rows, family_configuration(family, {"alpha": 0.05, "bootstrap_samples": 400, "random_seed": rng.randrange(1, 100000)})

    if direction == "tabular_machine_learning":
        rows = []
        for index in range(180):
            split = "train" if index < 140 else "predict"
            x1, x2 = rng.uniform(-3, 3), rng.uniform(-2, 4)
            category = ["north", "south", "central"][index % 3]
            score = 1.8 * x1 - 0.7 * x2 + 0.9 * (category == "south") + rng.gauss(0, 0.5)
            rows.append({
                "sample_id": f"S{index + 1:04d}",
                "split": split,
                "feature_a": round_number(x1),
                "feature_b": "" if index % 37 == 0 else round_number(x2),
                "feature_c": round_number(rng.uniform(0, 20)),
                "category": category,
                "binary_target": "" if split == "predict" else int(score > 0),
                "class_target": "" if split == "predict" else ["low", "mid", "high"][max(0, min(2, int((score + 4) // 3)))],
                "numeric_target": "" if split == "predict" else round_number(20 + 3.2 * x1 - 1.1 * x2 + rng.gauss(0, 0.8)),
            })
        return "sample_id", rows, family_configuration(family, {"train_split": "train", "prediction_split": "predict", "random_seed": rng.randrange(1, 100000)})

    if direction == "time_series":
        rows = []
        season = rng.choice([7, 12, 24])
        for series_index in range(3):
            level = rng.uniform(30, 90)
            for time_index in range(72):
                future = time_index >= 60
                value = level + 0.25 * time_index + 8 * math.sin(2 * math.pi * time_index / season) + rng.gauss(0, 1.8)
                rows.append({
                    "row_id": f"R{series_index + 1}_{time_index + 1:03d}",
                    "series_id": f"TS{series_index + 1:02d}",
                    "timestamp": time_index + 1,
                    "value": "" if future else round_number(value),
                    "promotion": int(time_index % 17 == 0),
                    "external_index": round_number(12 + 3 * math.cos(time_index / 8)),
                    "is_future": int(future),
                })
        return "row_id", rows, family_configuration(family, {"horizon": 12, "season_length": season, "known_future_features": ["promotion", "external_index"], "unit_order_cost": 4.0, "unit_shortage_cost": 11.0, "storage_capacity": 420})

    if direction == "natural_language_processing":
        positive = ["稳定", "高效", "清晰", "满意", "可靠"]
        negative = ["延迟", "故障", "模糊", "不满", "拥堵"]
        topics = ["设备", "服务", "价格", "环境"]
        rows = []
        for index in range(96):
            topic = topics[index % len(topics)]
            sentiment = "positive" if index % 2 == 0 else "negative"
            word = rng.choice(positive if sentiment == "positive" else negative)
            extra = rng.choice(["今天", "本周", "用户反馈", "现场记录"])
            text = f"{extra}显示{topic}相关表现{word}，编号{index % 13}。"
            rows.append({
                "record_id": f"D{index + 1:04d}",
                "split": "train" if index < 72 else "predict",
                "text": text,
                "query": f"查找与{topic}改进最相关的记录",
                "label": sentiment if index < 72 else "",
                "topic": topic if index < 72 else "",
                "entity_dictionary": "设备|服务|价格|环境",
            })
        return "record_id", rows, family_configuration(family, {"language": "zh-CN", "token_unit": "character_or_word", "top_k": 5})

    if direction == "graph_network":
        node_count = rng.randint(9, 13)
        rows = []
        edge_index = 1
        edges: set[tuple[int, int]] = set()
        for node in range(node_count - 1):
            edges.add((node, node + 1))
        while len(edges) < node_count * 2:
            left, right = rng.sample(range(node_count), 2)
            if left != right:
                edges.add((min(left, right), max(left, right)))
        for left, right in sorted(edges):
            rows.append({
                "edge_id": f"E{edge_index:03d}",
                "source": f"N{left + 1:02d}",
                "target": f"N{right + 1:02d}",
                "weight": rng.randint(1, 20),
                "capacity": rng.randint(3, 30),
                "cost": rng.randint(1, 12),
                "allowed": int(rng.random() > 0.08),
                "source_partition": "left" if left % 2 == 0 else "right",
                "target_partition": "left" if right % 2 == 0 else "right",
            })
            edge_index += 1
        directed = family in {"topological_sort", "maximum_flow_small", "min_cost_flow_network"}
        return "edge_id", rows, family_configuration(family, {"source_node": "N01", "target_node": f"N{node_count:02d}", "directed": directed, "request_id": "REQ001", "node_count": node_count})

    if direction == "combinatorial_optimization":
        rows = []
        for index in range(24):
            rows.append({
                "item_id": f"I{index + 1:03d}",
                "cost": rng.randint(4, 35),
                "value": rng.randint(8, 60),
                "weight": rng.randint(2, 18),
                "resource_a": rng.randint(1, 12),
                "resource_b": rng.randint(1, 9),
                "group": f"G{index % 6 + 1}",
                "covers": [f"U{(index + offset) % 14 + 1}" for offset in range(1, 1 + rng.randint(2, 5))],
                "conflicts": f"I{index:03d}" if index > 0 and index % 7 == 0 else "",
                "x": round_number(rng.uniform(0, 100)),
                "y": round_number(rng.uniform(0, 100)),
                "demand": rng.randint(2, 18),
                "service_capacity": rng.randint(15, 55),
                "open_cost": rng.randint(20, 90),
                "eligible_resources": [f"R{(index + offset) % 8 + 1}" for offset in range(2)],
            })
        return "item_id", rows, family_configuration(family, {"budget": rng.randint(160, 230), "weight_capacity": rng.randint(70, 100), "resource_a_capacity": 90, "resource_b_capacity": 70, "target_amount": rng.randint(35, 75), "vehicle_capacity": 45, "depot": [50.0, 50.0]})

    if direction == "scheduling_resource":
        rows = []
        operation_index = 1
        for job_index in range(10):
            release = rng.randint(0, 8)
            due = release + rng.randint(18, 35)
            for sequence in range(1, rng.randint(2, 4)):
                rows.append({
                    "operation_id": f"O{operation_index:03d}",
                    "job_id": f"J{job_index + 1:02d}",
                    "sequence": sequence,
                    "compatible_resources": [f"M{(job_index + sequence) % 4 + 1}", f"M{(job_index + sequence + 1) % 4 + 1}"],
                    "duration": rng.randint(2, 9),
                    "release_time": release,
                    "due_time": due,
                    "priority": rng.randint(1, 5),
                })
                operation_index += 1
        return "operation_id", rows, family_configuration(family, {"resource_count": 4, "time_origin": 0, "allow_preemption": False})

    if direction == "simulation":
        rows = []
        for index in range(30):
            rows.append({
                "scenario_id": f"SC{index + 1:03d}",
                "arrival_rate": round_number(rng.uniform(2, 12)),
                "service_rate": round_number(rng.uniform(8, 16)),
                "demand_mean": round_number(rng.uniform(20, 80)),
                "demand_std": round_number(rng.uniform(2, 14)),
                "capacity": rng.randint(35, 100),
                "event_probability": round_number(rng.uniform(0.03, 0.3)),
                "impact": round_number(rng.uniform(1, 20)),
            })
        return "scenario_id", rows, family_configuration(family, {"replications": 300, "horizon": 120, "random_seed": rng.randrange(1, 100000)})

    if direction == "physical_modeling":
        rows = []
        for index in range(18):
            rows.append({
                "case_id": f"P{index + 1:03d}",
                "mass": round_number(rng.uniform(0.2, 15)),
                "length": round_number(rng.uniform(0.1, 8)),
                "angle_deg": round_number(rng.uniform(5, 75)),
                "initial_velocity": round_number(rng.uniform(2, 40)),
                "force": round_number(rng.uniform(2, 100)),
                "spring_constant": round_number(rng.uniform(10, 80)),
                "focal_length": round_number(rng.uniform(0.05, 0.5)),
                "object_distance": round_number(rng.uniform(0.6, 4.0)),
                "area_in": round_number(rng.uniform(0.01, 0.08)),
                "area_out": round_number(rng.uniform(0.005, 0.009)),
                "fluid_velocity": round_number(rng.uniform(0.2, 3.0)),
                "voltage": round_number(rng.uniform(3, 48)),
                "resistance": round_number(rng.uniform(1, 30)),
                "temperature_left": round_number(rng.uniform(40, 120)),
                "temperature_right": round_number(rng.uniform(0, 35)),
                "decay_rate": round_number(rng.uniform(0.01, 0.3)),
                "time": round_number(rng.uniform(1, 30)),
            })
        return "case_id", rows, family_configuration(family, {"gravity": 9.80665, "unit_system": "SI", "numeric_tolerance": 1e-6})

    if direction == "ode_control":
        rows = []
        for index in range(15):
            rows.append({
                "case_id": f"ODE{index + 1:03d}",
                "initial_state": [round_number(rng.uniform(0.2, 8)), round_number(rng.uniform(0, 2))],
                "t_start": 0.0,
                "t_end": round_number(rng.uniform(8, 25)),
                "step_size": rng.choice([0.02, 0.05, 0.1]),
                "parameter_a": round_number(rng.uniform(0.05, 1.2)),
                "parameter_b": round_number(rng.uniform(0.01, 0.8)),
                "parameter_c": round_number(rng.uniform(0.1, 3.0)),
                "setpoint": round_number(rng.uniform(1, 10)),
            })
        return "case_id", rows, family_configuration(family, {"solver_tolerance": 1e-6, "nonnegative_states": True, "report_peak": True})

    if direction == "signal_processing":
        rows = []
        sampling_rate = rng.choice([50, 80, 100])
        frequencies = rng.sample([2, 3, 5, 7, 9, 11], 3)
        for series_index, frequency in enumerate(frequencies):
            for sample_index in range(160):
                time = sample_index / sampling_rate
                value = math.sin(2 * math.pi * frequency * time) + 0.35 * math.sin(2 * math.pi * (frequency + 4) * time)
                value += rng.gauss(0, 0.12)
                if sample_index % 53 == 0:
                    value += rng.uniform(1.5, 2.5)
                rows.append({
                    "sample_id": f"SG{series_index + 1}_{sample_index + 1:04d}",
                    "series_id": f"SIG{series_index + 1:02d}",
                    "time": round_number(time, 6),
                    "value": round_number(value, 6),
                    "sampling_rate": sampling_rate,
                })
        return "sample_id", rows, family_configuration(family, {"window_size": 7, "filter_alpha": 0.18, "peak_min_distance": 5})

    if direction == "computational_geometry":
        rows = []
        for index in range(45):
            angle = 2 * math.pi * index / 45
            radius = rng.uniform(5, 14)
            rows.append({
                "point_id": f"PT{index + 1:03d}",
                "case_id": f"G{index // 15 + 1}",
                "x": round_number(radius * math.cos(angle) + rng.gauss(0, 0.5)),
                "y": round_number(radius * math.sin(angle) + rng.gauss(0, 0.5)),
                "polygon_id": f"PG{index // 9 + 1}",
                "vertex_order": index % 9,
                "query_x": round_number(rng.uniform(-10, 10)),
                "query_y": round_number(rng.uniform(-10, 10)),
                "x2": round_number(rng.uniform(-14, 14)),
                "y2": round_number(rng.uniform(-14, 14)),
            })
        return "point_id", rows, family_configuration(family, {"distance_metric": "euclidean", "boundary_included": True, "epsilon": 1e-9, "start": [-12.0, -12.0], "goal": [12.0, 12.0]})

    if direction == "operations_planning":
        rows = []
        for entity_index in range(12):
            for period in range(1, 7):
                rows.append({
                    "record_id": f"PL{entity_index + 1:02d}_{period:02d}",
                    "entity_id": f"E{entity_index + 1:02d}",
                    "period": period,
                    "demand": rng.randint(12, 60),
                    "capacity": rng.randint(30, 85),
                    "unit_cost": round_number(rng.uniform(2, 15)),
                    "unit_value": round_number(rng.uniform(12, 35)),
                    "holding_cost": round_number(rng.uniform(0.2, 2.0)),
                    "scenario": ["base", "high", "low"][entity_index % 3],
                    "x": round_number(rng.uniform(0, 100)),
                    "y": round_number(rng.uniform(0, 100)),
                    "supply": rng.randint(20, 80),
                })
        return "record_id", rows, family_configuration(family, {"total_budget": rng.randint(1600, 2600), "initial_inventory": rng.randint(20, 80), "integer_decisions": True, "vehicle_capacity": 90, "minimum_service_ratio": 0.9})

    if direction == "sequence_discrete":
        rows = []
        for index in range(28):
            sequence = [rng.randint(-5, 25) for _ in range(rng.randint(8, 16))]
            rows.append({
                "case_id": f"Q{index + 1:03d}",
                "sequence": sequence,
                "text_a": "".join(rng.choice("ABCDE") for _ in range(12)),
                "text_b": "".join(rng.choice("ABCDE") for _ in range(5)),
                "target": rng.randint(12, 45),
                "capacity": rng.randint(15, 55),
                "values": [rng.randint(2, 20) for _ in range(len(sequence))],
                "rules": {"birth": [3], "survive": [2, 3], "steps": rng.randint(3, 8)},
            })
        return "case_id", rows, family_configuration(family, {"index_base": 0, "return_reconstruction": True, "tie_break": "lexicographic"})

    raise KeyError(f"unsupported direction: {direction}")


def split_rows(primary_key: str, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fields = [field for field in rows[0] if field != primary_key]
    midpoint = max(1, len(fields) // 2)
    left_fields = [primary_key, *fields[:midpoint]]
    right_fields = [primary_key, *fields[midpoint:]]
    left = [{field: row[field] for field in left_fields} for row in rows]
    right = [{field: row[field] for field in right_fields} for row in rows]
    return left, right


def evaluate_polynomial(coefficients: list[float], value: float) -> float:
    result = 0.0
    for coefficient in coefficients:
        result = result * value + coefficient
    return result


def validate_generated_records(
    family: str,
    primary_key: str,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> None:
    if not rows:
        raise ValueError(f"{family} generated no records")
    keys = [row[primary_key] for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{family} generated duplicate {primary_key} values")
    if family == "bisection_root":
        for row in rows:
            left = evaluate_polynomial(row["coefficients"], row["lower"])
            right = evaluate_polynomial(row["coefficients"], row["upper"])
            if left * right > 0:
                raise ValueError("bisection case does not bracket a root")
    if family in {
        "binary_classification", "multiclass_classification", "tabular_regression",
        "regularized_linear_model", "knn_classification", "svm_classification",
        "gradient_boosting_regression", "feature_selection_cv",
    }:
        target = config["target_column"]
        if not any(row["split"] == "train" and row[target] != "" for row in rows):
            raise ValueError(f"{family} has no labeled training rows")
        if not any(row["split"] == "predict" and row[target] == "" for row in rows):
            raise ValueError(f"{family} has no unlabeled prediction rows")
    if family in {
        "forecast_inventory", "time_series_forecasting", "exponential_smoothing",
        "autoregressive_forecast", "seasonal_naive", "trend_seasonal_regression",
        "volatility_forecast",
    }:
        if not any(row["is_future"] == 0 and row["value"] != "" for row in rows):
            raise ValueError(f"{family} has no observed history")
        if not any(row["is_future"] == 1 and row["value"] == "" for row in rows):
            raise ValueError(f"{family} has no forecast horizon")


def materialize_data(
    data_dir: Path,
    record_name: str,
    primary_key: str,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    schema_id: str,
) -> tuple[list[dict[str, str]], dict[str, str]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    input_files: list[dict[str, str]] = []
    data_dictionary = {primary_key: FIELD_DESCRIPTIONS.get(primary_key, "每条公开输入记录的唯一标识。")}
    for field in rows[0]:
        if field != primary_key:
            data_dictionary[field] = FIELD_DESCRIPTIONS.get(
                field,
                f"公开输入属性 `{field}`；具体计算规则由 config.csv 给出。",
            )

    if schema_id == "wide_table":
        filename = f"{record_name}.csv"
        write_csv(data_dir / filename, rows)
        fields = "、".join(rows[0])
        input_files.append({
            "path": f"test/data/{filename}",
            "description": f"公开宽表数据，每行一条记录；字段为 {fields}。",
        })
    elif schema_id == "relational_split":
        base_rows, detail_rows = split_rows(primary_key, rows)
        base_name = f"{record_name}_base.csv"
        detail_name = f"{record_name}_details.csv"
        write_csv(data_dir / base_name, base_rows)
        write_csv(data_dir / detail_name, detail_rows)
        base_fields = "、".join(base_rows[0])
        detail_fields = "、".join(detail_rows[0])
        input_files.extend([
            {
                "path": f"test/data/{base_name}",
                "description": f"公开基础属性表，以 `{primary_key}` 唯一标识；字段为 {base_fields}。",
            },
            {
                "path": f"test/data/{detail_name}",
                "description": f"公开补充属性表，通过 `{primary_key}` 与基础表一对一连接；字段为 {detail_fields}。",
            },
        ])
    elif schema_id == "long_table":
        long_rows = []
        for row in rows:
            for field, value in row.items():
                if field != primary_key:
                    long_rows.append({primary_key: row[primary_key], "field": field, "value": json_value(value)})
        filename = f"{record_name}_long.csv"
        write_csv(data_dir / filename, long_rows)
        restored_fields = "、".join(field for field in rows[0] if field != primary_key)
        input_files.append({
            "path": f"test/data/{filename}",
            "description": (
                f"公开长表数据，列为 {primary_key}、field、value；"
                f"field 可取 {restored_fields}，需按 `{primary_key}` 还原记录。"
            ),
        })
        data_dictionary.update({"field": "原始属性名称。", "value": "原始属性值；列表或对象使用 JSON 字符串。"})
    elif schema_id == "json_payload":
        payload_rows = []
        for row in rows:
            payload = {field: value for field, value in row.items() if field != primary_key}
            payload_rows.append({primary_key: row[primary_key], "payload_json": payload})
        filename = f"{record_name}_payload.csv"
        write_csv(data_dir / filename, payload_rows)
        payload_fields = "、".join(field for field in rows[0] if field != primary_key)
        input_files.append({
            "path": f"test/data/{filename}",
            "description": (
                f"公开记录表，列为 {primary_key}、payload_json；"
                f"payload_json 包含 {payload_fields}。"
            ),
        })
        data_dictionary["payload_json"] = "包含该记录其余公开属性的 JSON 字符串。"
    else:
        raise KeyError(schema_id)

    if config:
        config_rows = [{"parameter": key, "value": json_value(value)} for key, value in config.items()]
        write_csv(data_dir / "config.csv", config_rows)
        parameter_names = "、".join(str(key) for key in config)
        input_files.append({
            "path": "test/data/config.csv",
            "description": f"公开问题参数表，列为 parameter、value；参数项为 {parameter_names}。",
        })
        data_dictionary.update({"parameter": "公开参数名称。", "value": "公开参数取值。"})
    return input_files, data_dictionary


OUTPUT_VALUE_FIELDS = {
    "result", "prediction", "forecast", "decision", "metric",
    "resource_id", "start_time", "end_time",
}


def output_key_fields(output_fields: list[str]) -> list[str]:
    keys: list[str] = []
    for field in output_fields:
        if field in OUTPUT_VALUE_FIELDS:
            break
        keys.append(field)
    return keys or [output_fields[0]]


def direction_constraints(direction: str, output_fields: list[str]) -> list[str]:
    key_fields = output_key_fields(output_fields)
    key_text = "、".join(f"`{field}`" for field in key_fields)
    common = [
        f"结果文件必须完整覆盖题目要求的 {key_text} 主键，且不得出现重复主键。",
        "数值结果不得包含 NaN 或无穷值；无法计算的边界情况必须在报告中明确说明。",
    ]
    extra = {
        "mathematical_computing": "必须报告可计算的残差、误差界或收敛状态。",
        "statistics_probability": "概率必须位于 0 到 1；分布权重在适用时应归一化。",
        "tabular_machine_learning": "预处理只能由公开训练记录拟合，标识字段不得直接作为预测特征。",
        "time_series": "预测每个时点时不得使用该时点之后的真实观测值。",
        "natural_language_processing": "文本清洗规则必须一致，并保留输入记录标识与输出的对应关系。",
        "graph_network": "输出路径、流、匹配或边集必须只使用公开网络中存在且允许的边。",
        "combinatorial_optimization": "离散决策必须满足预算、容量、覆盖与冲突等公开硬约束。",
        "scheduling_resource": "资源占用不得重叠，并满足释放时间、工序先后关系和兼容性。",
        "simulation": "使用固定随机种子并报告重复次数，使估计结果可复现。",
        "physical_modeling": "统一采用公开指定单位制，并在公式中保持量纲一致。",
        "ode_control": "时间点必须单调，步长为正；要求非负的状态不得出现明显负值。",
        "signal_processing": "保持每个序列的采样顺序，滤波或窗口边界规则必须明确。",
        "computational_geometry": "使用公开容差处理共线、重合和边界点，输出坐标顺序必须明确。",
        "operations_planning": "逐期资源、库存、供需平衡和整数条件必须全部满足。",
        "sequence_discrete": "输出索引基准和并列解规则必须与公开配置一致。",
    }
    return [*common, extra[direction]]


def objective_constraint(objective: str) -> str:
    return {
        "accuracy": "优先降低公开可计算误差；报告至少一个残差、预测误差或目标值。",
        "efficiency": "在满足正确性与硬约束后控制计算规模；报告运行时间或复杂度分析。",
        "robustness": "必须显式处理缺失值、边界输入或数值噪声，并检查输出稳定性。",
        "balanced": "同时报告主要目标和次要质量指标，并说明采用的取舍或权重。",
    }[objective]


SPARSE_TIME_SERIES_FAMILIES = {
    "sequence_pattern_detection", "change_point_detection", "rolling_anomaly",
}


def artifact_check_contract(
    direction: str,
    family: str,
    output_fields: list[str],
    rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    key_fields = output_key_fields(output_fields)

    candidates = rows
    if rows and "split" in rows[0] and any(str(row["split"]) == "predict" for row in rows):
        candidates = [row for row in rows if str(row["split"]) == "predict"]
    if (
        rows and "is_future" in rows[0]
        and family not in SPARSE_TIME_SERIES_FAMILIES
        and any(int(row["is_future"]) == 1 for row in rows)
    ):
        candidates = [row for row in rows if int(row["is_future"]) == 1]

    expected_keys: list[list[Any]] = []
    exact_coverage = family not in SPARSE_TIME_SERIES_FAMILIES
    if candidates and all(field in candidates[0] for field in key_fields):
        expected_keys = sorted({tuple(row[field] for field in key_fields) for row in candidates})
        expected_keys = [list(key) for key in expected_keys]
    elif all(field in config for field in key_fields):
        expected_keys = [[config[field] for field in key_fields]]
    else:
        exact_coverage = False

    artifact: dict[str, Any] = {
        "path": "submission/results.csv",
        "key_fields": key_fields,
        "unique": True,
        "exact_coverage": exact_coverage,
    }
    if expected_keys and exact_coverage:
        artifact["expected_keys"] = expected_keys

    if direction == "scheduling_resource":
        artifact["columns"] = {
            "start_time": {"type": "number", "minimum": 0},
            "end_time": {"type": "number", "minimum": 0},
        }
        artifact["relations"] = [
            {"left": "end_time", "operator": ">=", "right": "start_time"},
        ]
    elif direction == "time_series" and family not in SPARSE_TIME_SERIES_FAMILIES:
        artifact["columns"] = {"forecast": {"type": "number"}}
    elif direction == "operations_planning" and config.get("integer_decisions") is True:
        artifact["columns"] = {"decision": {"type": "integer", "minimum": 0}}

    return {
        "version": 1,
        "artifacts": [artifact],
    }


def all_families() -> list[dict[str, Any]]:
    families = []
    for direction_index, (direction_id, spec) in enumerate(DIRECTIONS.items()):
        for family_index, (family_id, label, operation) in enumerate(spec["families"]):
            families.append({
                "direction": direction_id,
                "direction_name": spec["name"],
                "direction_index": direction_index,
                "record_name": spec["record_name"],
                "output_fields": list(spec["output_fields"]),
                "family": family_id,
                "family_label": label,
                "operation": operation,
                "family_index": family_index,
                "global_family_index": len(families),
            })
    return families


def family_combinations(family: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Order each family so early variants cover every axis before deeper expansion."""
    combinations: list[dict[str, Any]] = []
    used: set[tuple[str, str, str]] = set()
    family_index = family["global_family_index"]
    compatible_scenes = [SCENE_BY_ID[scene_id] for scene_id in DIRECTION_SCENES[family["direction"]]]
    for variant in range(4):
        scene = compatible_scenes[(family_index * 3 + variant * 7) % len(compatible_scenes)]
        schema = SCHEMA_VARIANTS[variant]
        objective = GENERIC_OBJECTIVES[(family_index + variant) % len(GENERIC_OBJECTIVES)]
        key = (scene[0], schema[0], objective[0])
        used.add(key)
        combinations.append({"scene": scene, "schema": schema, "objective": objective})

    remainder = []
    for scene, schema, objective in itertools.product(compatible_scenes, SCHEMA_VARIANTS, GENERIC_OBJECTIVES):
        if (scene[0], schema[0], objective[0]) not in used:
            remainder.append({"scene": scene, "schema": schema, "objective": objective})
    random.Random(stable_seed(seed, family["family"], "combination_order")).shuffle(remainder)
    return combinations + remainder


def assign_dataset_splits(
    selected: list[dict[str, Any]],
    seed: int,
    validation_ratio: float = VALIDATION_RATIO,
) -> list[dict[str, Any]]:
    """Create a small in-distribution validation split without holding out families."""
    assigned = [dict(item, split="train") for item in selected]
    family_counts = Counter(item["family"] for item in assigned)
    eligible_families = {
        family for family, count in family_counts.items() if count >= 2
    }
    validation_target = min(
        round(len(assigned) * validation_ratio),
        len(eligible_families),
    )
    if validation_target <= 0:
        return assigned

    directions = sorted({item["direction"] for item in assigned})
    base_quota, remainder = divmod(validation_target, len(directions))
    direction_order = sorted(
        directions,
        key=lambda direction: stable_seed(seed, "validation_direction", direction),
    )
    quotas = {
        direction: base_quota + int(index < remainder)
        for index, direction in enumerate(direction_order)
    }

    used_families: set[str] = set()
    selected_indexes: set[int] = set()
    schema_counts: Counter[str] = Counter()
    objective_counts: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()

    def candidate_key(index: int) -> tuple[int, int, int]:
        item = assigned[index]
        schema = item["schema"][0]
        objective = item["objective"][0]
        scene = item["scene"][0]
        novelty = (
            8 * int(schema_counts[schema] == 0)
            + 8 * int(objective_counts[objective] == 0)
            + 2 * int(scene_counts[scene] == 0)
        )
        balance = -(
            schema_counts[schema]
            + objective_counts[objective]
            + scene_counts[scene]
        )
        tie_break = -stable_seed(
            seed,
            "validation_item",
            item["family"],
            item["variant_rank"],
        )
        return novelty, balance, tie_break

    def choose(indexes: list[int], count: int) -> None:
        for _ in range(count):
            candidates = [
                index for index in indexes
                if index not in selected_indexes
                and assigned[index]["family"] in eligible_families
                and assigned[index]["family"] not in used_families
            ]
            if not candidates:
                return
            chosen = max(candidates, key=candidate_key)
            item = assigned[chosen]
            selected_indexes.add(chosen)
            used_families.add(item["family"])
            schema_counts[item["schema"][0]] += 1
            objective_counts[item["objective"][0]] += 1
            scene_counts[item["scene"][0]] += 1

    for direction in direction_order:
        direction_indexes = [
            index for index, item in enumerate(assigned)
            if item["direction"] == direction
        ]
        choose(direction_indexes, quotas[direction])
    if len(selected_indexes) < validation_target:
        choose(list(range(len(assigned))), validation_target - len(selected_indexes))
    if len(selected_indexes) != validation_target:
        raise ValueError(
            f"could only assign {len(selected_indexes)} of "
            f"{validation_target} validation tasks"
        )
    for index in selected_indexes:
        assigned[index]["split"] = "valid"
    return assigned


def select_combinations(count: int, seed: int) -> list[dict[str, Any]]:
    families = all_families()
    pools = [family_combinations(family, seed) for family in families]
    selected: list[dict[str, Any]] = []
    rank = 0
    while len(selected) < count:
        progressed = False
        for family, pool in zip(families, pools):
            if len(selected) >= count:
                break
            if rank >= len(pool):
                continue
            combination = dict(pool[rank])
            combination.update(family)
            combination["variant_rank"] = rank
            selected.append(combination)
            progressed = True
        if not progressed:
            raise ValueError(f"could only construct {len(selected)} unique combinations")
        rank += 1
    return assign_dataset_splits(selected, seed)


def read_seed_families(output_root: Path) -> tuple[list[str], dict[str, str]]:
    manifest_path = output_root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded = manifest.get("seed_families")
        if isinstance(recorded, list):
            return sorted(set(recorded)), dict(manifest.get("seed_sources", {}))
    path = output_root / "problems.jsonl"
    if not path.is_file():
        return [], {}
    families: list[str] = []
    sources: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        family = item.get("task_family") or item.get("family")
        if family:
            families.append(family)
            if item.get("source_problem_id"):
                sources[family] = item["source_problem_id"]
    return sorted(set(families)), sources


def build_problem(
    task_dir: Path,
    problem_id: str,
    item: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    scene_id, scene_name, scene_background = item["scene"]
    schema_id, schema_name, _schema_description = item["schema"]
    objective_id, _objective_text = item["objective"]
    signature_source = f"{item['family']}|{scene_id}|{schema_id}|{objective_id}"
    signature = hashlib.sha256(signature_source.encode("utf-8")).hexdigest()[:16]
    rng = random.Random(stable_seed(seed, signature))
    primary_key, rows, config = build_records(item["direction"], item["family"], rng)
    validate_generated_records(item["family"], primary_key, rows, config)
    rows = public_rows(item["direction"], item["family"], primary_key, rows)
    visible_config = public_configuration(config)
    input_files, data_dictionary = materialize_data(
        task_dir / "test" / "data",
        item["record_name"],
        primary_key,
        rows,
        visible_config,
        schema_id,
    )
    parameter_dictionary = {
        name: parameter_description(name, value)
        for name, value in visible_config.items()
    }

    title = f"{scene_name}公开数据求解任务"
    problem_text = f"{scene_background}请根据提供的公开输入完成可复现的计算任务。"
    task = item["operation"]
    output_fields = item["output_fields"]
    required_outputs = [
        {
            "path": "submission/results.csv",
            "fields": output_fields,
            "description": "任务结果，必须使用规定字段并完整覆盖要求的主键。",
        },
        {
            "path": "submission/report.md",
            "description": "简要说明所做工作、运行结果和约束满足情况。",
        },
    ]
    problem = {
        "problem_id": problem_id,
        "title": title,
        "language": "zh-CN",
        "background": scene_background,
        "problem": problem_text,
        "goal": task,
        "task": task,
        "input_files": input_files,
        "data_dictionary": data_dictionary,
        "parameter_dictionary": parameter_dictionary,
        "constraints": direction_constraints(item["direction"], output_fields),
        "requirements": direction_constraints(item["direction"], output_fields),
        "required_outputs": required_outputs,
        "submission_directory": "submission",
        "notes": [
            "所有结论都必须由公开输入文件和可复现代码得到。",
            "若存在并列可行解，应遵循 config.csv 中的规则或在报告中说明稳定的选择规则。",
        ],
    }
    test_dir = task_dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    (test_dir / "test.json").write_text(
        json.dumps(problem, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    runtime_dir = task_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    (runtime_dir / "artifact_checks.json").write_text(
        json.dumps(
            artifact_check_contract(
                item["direction"], item["family"], output_fields, rows, config,
            ),
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    manifest_entry = {
        "problem_id": problem_id,
        "title": title,
        "direction": item["direction"],
        "direction_name": item["direction_name"],
        "family": item["family"],
        "public_family": public_family(item["family"]),
        "family_label": item["family_label"],
        "scene": scene_id,
        "scene_name": scene_name,
        "schema": schema_id,
        "schema_name": schema_name,
        "objective": objective_id,
        "split": item["split"],
        "combination_signature": signature,
        "variant_rank": item["variant_rank"],
        "test_path": f"tasks/{problem_id}/test/test.json",
    }
    return problem, manifest_entry


def write_manifest(
    staging: Path,
    entries: list[dict[str, Any]],
    seed: int,
    seed_families: list[str],
    seed_sources: dict[str, str],
) -> None:
    split_counts = Counter(entry["split"] for entry in entries)
    manifest = {
        "version": "1.0",
        "generator": "tools/problem_expansion/generate_problem_bank.py",
        "seed": seed,
        "problem_count": len(entries),
        "direction_count": len({entry["direction"] for entry in entries}),
        "family_count": len({entry["family"] for entry in entries}),
        "split_counts": dict(sorted(split_counts.items())),
        "combination_axes": ["algorithm_or_task_family", "scene", "data_schema", "objective_or_constraint"],
        "seed_families": seed_families,
        "seed_sources": seed_sources,
        "problems": entries,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (staging / "problems.jsonl").open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def generate(output_root: Path, count: int, seed: int, overwrite: bool) -> dict[str, Any]:
    validate_catalog()
    validate_public_configuration()
    if count < 150:
        raise ValueError("count must be at least 150 so every family is represented")
    if count > MAX_COMBINATIONS:
        raise ValueError(f"count exceeds the {MAX_COMBINATIONS} unique combinations available")
    output_root = output_root.resolve()
    seed_families, seed_sources = read_seed_families(output_root)
    catalog_families = {item["family"] for item in all_families()}
    unknown_seed_families = sorted(set(seed_families) - catalog_families)
    if unknown_seed_families:
        raise ValueError(f"catalog does not preserve seed families: {unknown_seed_families}")

    staging = output_root.parent / f".{output_root.name}.build-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        selected = select_combinations(count, seed)
        entries = []
        for index, item in enumerate(selected, start=1):
            problem_id = f"TASK_{index:04d}"
            _, entry = build_problem(staging / "tasks" / problem_id, problem_id, item, seed)
            entry["seed_family"] = entry["family"] in seed_families
            if entry["family"] in seed_sources:
                entry["seed_source_problem_id"] = seed_sources[entry["family"]]
            entries.append(entry)
        write_manifest(staging, entries, seed, seed_families, seed_sources)
        write_trajectory_plan(staging, entries, seed)
        report = audit_problem_bank(
            staging,
            expected_count=count,
            min_directions=15,
            min_families=150,
        )
        write_report(staging, report)
        if report["status"] != "passed":
            raise RuntimeError(
                "generated bank failed audit; inspect "
                f"{staging / 'EXPANSION_AUDIT.md'} before retrying"
            )
        if output_root.exists():
            if not overwrite:
                raise FileExistsError(f"output exists; pass --overwrite to replace it: {output_root}")
            shutil.rmtree(output_root)
        staging.rename(output_root)
        return report
    except Exception:
        # Keep a failed staging build for diagnosis; it never replaces the active bank.
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = generate(args.output_root, args.count, args.seed, args.overwrite)
    print(json.dumps({
        "status": report["status"],
        "output_root": str(args.output_root.resolve()),
        "problem_count": report["problem_count"],
        "direction_count": report["direction_count"],
        "family_count": report["family_count"],
        "unique_combinations": report["unique_combination_count"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
