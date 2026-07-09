#!/usr/bin/env python3
"""Build SFT-1 local next-action samples for online TCD cold start.

The generator intentionally produces local, stage-level samples:

input  = problem + short previous state + latest observation
output = the next action for one stage, using <qthink>, <dthink>, <code>,
         <verify>, or <report>.

The 1000 expanded problems are virtual variants of the 60 existing LAO tasks.
They reuse source data paths instead of copying CSV files 1000 times.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CATEGORIES = [
    "predict_then_optimize",
    "tabular_ml",
    "combinatorial_optimization",
    "routing_network",
    "scheduling_resource",
]

STAGES = [
    "task_understanding",
    "data_schema_code",
    "preprocess_code",
    "model_or_optimize_code",
    "verify_success",
    "repair_runtime_error",
    "repair_format_or_constraint",
    "final_report",
]

STAGE_PROMPT = """你是本地化 AutoML + 运筹优化 Agent 的一个阶段性执行单元。
你会收到：问题、当前阶段、已有步骤摘要、最新观测。
你的任务是只输出当前阶段的下一步动作，不要重写完整历史。

可用标签：
- <qthink>：1-2 句，概括当前状态和下一步意图。
- <dthink>：只包含 plan 和 config。plan 说明下一步做什么；config 用简洁自然语言描述算法配置、参数大小、代码运行配置。
- <code>：只放 Python 代码；代码必须能在题目根目录下运行，读取 test/data，写入 submission。
- <verify>：分点检查上一步代码结果、解题目标、输出文件、字段、指标偏差和硬约束。
- <report>：只有在已有执行证据时才总结方法、结果、约束、局限和复现方式。

禁止事项：
- 不要假设 benchmark/private 可见。
- 不要凭空宣称代码已成功执行。
- 不要猜测不存在的列名；需要时先读取真实 columns。
- 不要输出与当前阶段无关的完整解题长文。
"""

VARIANT_FOCUS = {
    "predict_then_optimize": [
        "优先保证预测文件和订货计划的字段完全正确",
        "在利润目标之外重点检查预算和库容硬约束",
        "采用稳健基线模型，避免因为复杂模型导致不可运行",
        "预测后决策要同时说明预测误差和约束满足情况",
    ],
    "tabular_ml": [
        "重点保证训练和测试特征处理流程一致",
        "优先避免数据泄漏和把标识列作为直接预测特征",
        "先用稳健的 sklearn Pipeline 建立可运行基线",
        "输出预测分数时必须保持 sample_id 对齐",
    ],
    "combinatorial_optimization": [
        "先构造可行解，再逐步改进目标值",
        "所有二进制选择变量必须输出为 0 或 1",
        "必须单独检查预算、人力、空间、风险和强制选择约束",
        "允许启发式搜索，但报告中要说明可行性验证方式",
    ],
    "routing_network": [
        "路径必须覆盖客户且从 DEPOT 出发并返回 DEPOT",
        "先保证容量、覆盖和路线时间可行，再优化距离成本",
        "使用贪心或局部搜索时要显式检查重复访问和漏访问",
        "时间窗违规需要在验证中计数或说明惩罚",
    ],
    "scheduling_resource": [
        "先按工序顺序和机器互斥构造可行排程",
        "每道 operation 必须有 start_time 和 end_time",
        "检查 release_time、sequence、machine overlap 和 setup_time",
        "优化目标可以用加权延误和完工时间作为启发式排序依据",
    ],
}

SCENARIO_COMPONENTS = {
    "predict_then_optimize": {
        "domains": [
            "社区便利店", "校园食堂", "连锁药房", "自动售货机", "冷链仓库", "电商前置仓", "运动场馆卖品部", "医院耗材库",
            "机场零售柜台", "工厂备件库", "书店库存", "咖啡门店", "节庆临时摊位", "宠物用品店", "生鲜配送站", "影院卖品区",
            "办公用品仓", "烘焙门店", "家居门店", "校园超市",
        ],
        "objectives": [
            "需求预测与补货决策", "短周期销量预测与订货优化", "安全库存与采购计划", "促销期备货决策",
            "多 SKU 需求预测与预算分配", "库存周转与缺货风险控制", "未来需求估计与容量约束补货", "服务水平约束下的订购计划",
        ],
        "contexts": [
            "历史销量受到节假日、促销和温度影响，运营方希望提前规划未来 14 天库存。",
            "不同 SKU 的利润和占用空间差异明显，需要在预算有限时决定优先补货对象。",
            "管理者更关心可执行的订货数量，而不是单纯追求预测误差最低。",
            "业务要求预测结果和补货计划都必须能被下游系统直接读取。",
            "库存不足会造成服务损失，库存过高会带来持有成本和容量压力。",
        ],
        "methods": [
            "随机森林回归 + 利润率贪心补货", "滚动均值/季节特征基线 + 安全库存系数", "梯度提升回归 + 预算约束排序",
            "岭回归/线性基线 + 缺货风险缓冲", "分组历史均值 + 整数化订货", "交叉验证回归模型 + 约束后处理",
            "分 SKU 需求聚合 + 贪心资源分配", "稳健低复杂度模型 + 可行性优先修正",
        ],
        "validations": [
            "预测行数必须与 future_context 完全一致", "order_qty 必须为非负整数", "预算和库容必须逐项计算",
            "forecast.csv 字段必须严格匹配 required_outputs", "不能读取 benchmark/private 中的未来真实销量",
            "预测值需要裁剪到非负范围", "订货量不能超过 max_order_per_item", "报告需同时说明预测误差和优化约束",
        ],
    },
    "tabular_ml": {
        "domains": [
            "客户流失", "设备故障", "贷款违约", "课程通过率", "会员复购", "房源成交", "广告点击", "病人复诊",
            "员工离职", "车辆理赔", "用户活跃", "订单取消", "能耗异常", "作物产量等级", "产品退货", "物流延误",
            "信用评分", "门店客流", "工单超时", "质量缺陷",
        ],
        "objectives": [
            "表格特征预测", "分类/回归建模", "风险评分建模", "样本预测打分", "结构化数据建模",
            "特征清洗与预测输出", "泛化预测基线", "可解释表格模型",
        ],
        "contexts": [
            "训练集包含数值变量、类别变量和部分缺失值，需要对测试样本输出预测分数。",
            "业务侧更重视稳定可复现的处理流程，训练和测试必须使用同一套特征工程。",
            "数据中存在 ID 字段，不能把标识符当作直接预测特征。",
            "模型需要在不知道隐藏标签的情况下生成可提交的 predictions.csv。",
            "部分类别在测试集中可能未出现在训练集中，编码器需要能处理未知类别。",
        ],
        "methods": [
            "sklearn Pipeline + 随机森林", "OneHotEncoder + 逻辑回归/岭回归基线", "缺失值填补 + ExtraTrees",
            "分层验证 + 概率输出", "数值/类别分流预处理 + 集成模型", "轻量模型基线 + 泄漏检查",
            "交叉验证选择模型 + 统一预测管道", "稳健预处理 + 校准预测分数",
        ],
        "validations": [
            "prediction_score 行数必须等于 test_features 行数", "sample_id 必须保持原始顺序和对齐",
            "训练目标列不能进入测试特征", "sample_id 不得作为直接预测特征", "类别变量必须编码且允许未知类别",
            "缺失值处理必须同时作用于训练和测试", "分类任务应输出可排序分数", "报告需说明验证指标和特征处理",
        ],
    },
    "combinatorial_optimization": {
        "domains": [
            "研发项目组合", "公益项目筛选", "广告投放包选择", "设备采购组合", "课程资源配置", "门店改造方案",
            "云资源套餐选择", "供应商组合", "展会展位选择", "城市微更新项目", "数据采集任务", "促销活动组合",
            "安全巡检任务", "内容推荐位选择", "招聘候选池", "实验方案选择", "维修工单打包", "能源改造项目",
            "仓储货位升级", "会员权益包",
        ],
        "objectives": [
            "0-1 组合选择", "预算约束下的价值最大化", "多资源约束项目筛选", "风险受限组合优化",
            "覆盖约束下的方案选择", "收益/成本权衡选择", "强制项约束的子集优化", "可行优先的组合决策",
        ],
        "contexts": [
            "候选项具有成本、工时、空间、风险和收益，管理方需要选择一个可执行子集。",
            "部分候选项是必须选择项，其他项目需要在资源约束下补充选择。",
            "方案不能只看收益，还要满足平均风险和覆盖组别要求。",
            "资源上限较紧，先构造可行解比追求复杂全局最优更重要。",
            "提交文件必须明确每个 item_id 是否被选择。",
        ],
        "methods": [
            "must_choose 初始化 + 单位资源收益贪心", "0-1 整数规划思想 + 启发式替代", "局部交换搜索 + 约束检查",
            "收益/风险比排序 + 可行性过滤", "分组覆盖优先 + 预算内扩展", "随机重启贪心 + 最优可行解保留",
            "多资源归一化评分 + 子集选择", "先满足硬约束再提高 expected_value",
        ],
        "validations": [
            "selected 字段必须只包含 0/1", "must_choose=1 的项目必须被选中", "cost/labor/space 均不能超限",
            "平均 risk_score 不能超过 max_avg_risk", "覆盖组别数必须达到 min_groups_covered",
            "选择数量不能超过 max_items_selected", "报告需给出总价值和约束违反数", "不可行解不能因目标值高而提交",
        ],
    },
    "routing_network": {
        "domains": [
            "城市配送", "上门维修", "医疗样本收集", "社区巡检", "校园快递", "冷链配送", "设备点检", "图书流转",
            "餐饮外送", "垃圾分类清运", "应急物资投送", "公交接驳", "无人车补给", "商圈补货", "农产品收运",
            "展会物料配送", "仓间调拨", "药品配送", "网点巡访", "售后服务路线",
        ],
        "objectives": [
            "车辆路径规划", "容量约束路线设计", "时间窗路径优化", "多车辆配送成本最小化", "客户覆盖与路线可行性",
            "网络路径构造", "DEPOT 往返路线安排", "成本约束下的访问序列设计",
        ],
        "contexts": [
            "所有客户节点都需要被服务，车辆从 DEPOT 出发并最终返回 DEPOT。",
            "车辆数量和容量有限，路线还受到最大行驶时间限制。",
            "部分客户存在服务时间窗，需要在验证阶段显式统计违规。",
            "业务侧接受启发式路线，但不能接受漏服务、重复服务或路线不闭合。",
            "边表提供节点间距离和行驶时间，需要基于这些信息构造 routes.csv。",
        ],
        "methods": [
            "最近邻构造 + 容量检查", "节约算法思想 + 贪心合并", "按极角 sweep 分组 + 路线内排序",
            "多车顺序插入启发式", "局部 2-opt 改进 + 可行性检查", "时间窗优先排序 + 车辆分配",
            "最短边优先构造 + 漏点补救", "覆盖优先路线生成 + 成本后评估",
        ],
        "validations": [
            "每条路线必须以 DEPOT 开始并以 DEPOT 结束", "每个客户必须且只能服务一次",
            "单车需求不能超过 capacity", "路线时间不能超过 max_route_time", "时间窗违规需要统计",
            "routes.csv 必须包含 vehicle_id/sequence/node_id", "遗漏客户比距离偏大更严重", "报告需说明覆盖率和约束检查",
        ],
    },
    "scheduling_resource": {
        "domains": [
            "工厂订单", "实验设备预约", "维修任务", "云计算作业", "印刷车间", "手术室资源", "质检流程",
            "物流分拣线", "课程机房", "包装产线", "数据标注批次", "餐厨备餐", "售后工单", "芯片测试",
            "零件加工", "仓库拣选波次", "内容审核队列", "充电桩维护", "机器人工作站", "检测实验室",
        ],
        "objectives": [
            "资源约束排程", "多机器工序调度", "交期驱动排程", "加权延误最小化", "机器互斥下的开始时间安排",
            "工序顺序约束计划", "setup_time 感知排程", "可行优先生产计划",
        ],
        "contexts": [
            "每个 job 包含多个 operation，必须按 sequence 顺序加工。",
            "同一机器同一时刻最多处理一个 operation，且机器有可用时间范围。",
            "不同 setup_family 之间切换会产生 setup_time，需要在排程时考虑。",
            "订单有 release_time 和 due_time，目标是降低加权延误和完工时间。",
            "提交结果必须给出每道工序的机器、开始时间和结束时间。",
        ],
        "methods": [
            "EDD 最早交期优先 + 最早可行插入", "SPT 短加工时间优先 + 机器互斥检查", "release_time 驱动列表调度",
            "setup_family 分组排序 + 局部调整", "加权交期规则 + 贪心排程", "逐 job 顺序构造 + 冲突检测",
            "瓶颈机器优先 + 可行时间推进", "基线列表调度 + 延误后评估",
        ],
        "validations": [
            "同一 job 的 operation 必须满足 sequence 先后", "同一 machine 不能有时间重叠",
            "start_time 不能早于 release_time", "end_time 必须等于 start_time 加 processing/setup 影响后的完成时间",
            "schedule.csv 字段必须完整", "所有 operation 必须被排程一次", "报告需给出完工时间和总延误", "不可行排程不能提交",
        ],
    },
}

ERROR_OBS = {
    "predict_then_optimize": [
        "obs: KeyError: 'sales'；代码使用了不存在的目标列，真实目标列在题面中是 sales_qty。",
        "obs: order_plan.csv 已生成，但 order_qty 出现小数，违反非负整数订货约束。",
        "obs: forecast.csv 缺少字段 predicted_sales_qty，测评器无法读取预测结果。",
    ],
    "tabular_ml": [
        "obs: ValueError: could not convert string to float: 'central'；类别变量没有编码。",
        "obs: predictions.csv 已生成，但 prediction_score 行数与 test_features.csv 不一致。",
        "obs: 代码把 sample_id 放进了训练特征，违反题目约束。",
    ],
    "combinatorial_optimization": [
        "obs: KeyError: 'selected'；selection.csv 缺少 selected 字段。",
        "obs: 选择方案违反 budget 或 labor_limit，当前结果不可提交。",
        "obs: must_choose=1 的项目没有全部被选中。",
    ],
    "routing_network": [
        "obs: routes.csv 中部分路线没有以 DEPOT 开始和结束。",
        "obs: 有客户节点被重复服务，另有客户节点遗漏。",
        "obs: 单车需求超过 capacity，需要重新分配客户。",
    ],
    "scheduling_resource": [
        "obs: schedule.csv 缺少 end_time 字段。",
        "obs: 同一 machine 上存在加工时间重叠。",
        "obs: 某些 job 的 operation 没有按 sequence 顺序排程。",
    ],
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def csv_signature(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = sum(1 for _ in reader)
    return {"path": str(path), "rows": rows, "columns": header}


def problem_schema(problem_root: Path, test: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for file_info in test.get("input_files", []):
        rel = file_info["path"]
        fp = problem_root / rel
        sig = csv_signature(fp)
        sig["description"] = file_info.get("description", "")
        sig["relative_path"] = rel
        out.append(sig)
    return out


def pick(seq: list[str], idx: int, salt: int = 0) -> str:
    return seq[(idx * 17 + salt * 7) % len(seq)]


def pick_seeded(seq: list[str], category_id: str, idx: int, salt: int = 0) -> str:
    seed_text = f"{category_id}:{idx}:{salt}"
    seed = int(hashlib.sha1(seed_text.encode("utf-8")).hexdigest()[:8], 16)
    return seq[seed % len(seq)]


def infer_target_name(problem: dict[str, Any], default: str = "target") -> str:
    for key, value in problem.get("data_dictionary", {}).items():
        if "目标" in value or "target" in value.lower():
            return key
    task = problem.get("task", "")
    for token in ["sales_qty", "churn"]:
        if token in task:
            return token
    return default


def variant_profile(category_id: str, problem: dict[str, Any], variant_index: int) -> dict[str, str]:
    comp = SCENARIO_COMPONENTS[category_id]
    domain = pick_seeded(comp["domains"], category_id, variant_index, 1)
    objective = pick_seeded(comp["objectives"], category_id, variant_index, 2)
    context = pick_seeded(comp["contexts"], category_id, variant_index, 3)
    method = pick_seeded(comp["methods"], category_id, variant_index, 4)
    validation = pick_seeded(comp["validations"], category_id, variant_index, 5)
    target = infer_target_name(problem, "target")

    if category_id == "predict_then_optimize":
        task = (
            f"基于 sales_history.csv 学习 {target} 的需求规律，对 future_context.csv 中未来规划期的每个 item_id 输出需求预测；"
            "再结合 items.csv 与 constraints.csv，在预算、容量和单品上限下生成 order_plan.csv，使预期收益尽量高且缺货风险较低。"
        )
    elif category_id == "tabular_ml":
        task = (
            f"根据 train.csv 学习目标字段 {target} 的预测规律，对 test_features.csv 中每个 sample_id 输出 prediction_score；"
            "训练和测试必须使用一致的数据清洗、缺失值处理和类别编码流程。"
        )
    elif category_id == "combinatorial_optimization":
        task = (
            "从 items.csv 的候选项中选择一个子集，使 expected_value 总和尽可能大；"
            "同时满足 constraints.csv 给出的预算、人力、空间、风险、覆盖组别、强制选择和选择数量约束，并输出 selection.csv。"
        )
    elif category_id == "routing_network":
        task = (
            "根据 nodes.csv、edges.csv 与 vehicles.csv 设计车辆访问序列；"
            "所有客户节点必须被覆盖，路线从 DEPOT 出发并返回 DEPOT，在容量、时间窗和最大路线时间约束下尽量降低行驶成本。"
        )
    else:
        task = (
            "根据 jobs.csv、operations.csv、machines.csv 和 setup_times.csv 为所有 operation 安排机器与开始/结束时间；"
            "满足工序顺序、机器互斥、释放时间和 setup 切换约束，尽量降低加权延误和最大完工时间。"
        )

    return {
        "scenario_domain": domain,
        "scenario_objective": objective,
        "scenario_context": context,
        "method_hint": method,
        "validation_focus": validation,
        "title": f"{domain}：{objective}",
        "background": context,
        "task": task,
        "focus": f"{validation}；建议方法方向：{method}",
    }


def compact_problem_text(problem: dict[str, Any], source_data_root: str, profile: dict[str, str]) -> str:
    files = "\n".join(
        f"- {f['path']}: {f.get('description', '')}" for f in problem.get("input_files", [])
    )
    constraints = "\n".join(f"- {x}" for x in problem.get("constraints", []))
    outputs = "\n".join(
        f"- {o['path']}: {', '.join(o.get('fields', [])) if o.get('fields') else o.get('description', '')}"
        for o in problem.get("required_outputs", [])
    )
    return textwrap.dedent(
        f"""\
        题目：{profile['title']}
        背景：{profile['background']}
        任务：{profile['task']}
        本变体重点：{profile['focus']}
        建议方法方向：{profile['method_hint']}
        题目根目录：{source_data_root}
        可见输入文件：
        {files}
        硬约束：
        {constraints}
        必须生成的输出：
        {outputs}
        """
    ).strip()


def schema_summary(schema: list[dict[str, Any]]) -> str:
    lines = []
    for item in schema:
        cols = ", ".join(item["columns"])
        lines.append(f"- {item['relative_path']}: {item['rows']} 行，字段 [{cols}]")
    return "\n".join(lines)


def required_output_summary(problem: dict[str, Any]) -> str:
    lines = []
    for out in problem.get("required_outputs", []):
        fields = out.get("fields")
        if fields:
            lines.append(f"- {out['path']} 字段：{', '.join(fields)}")
        else:
            lines.append(f"- {out['path']}：{out.get('description', '')}")
    return "\n".join(lines)


def qthink(text: str) -> str:
    return f"<qthink>{text}</qthink>"


def dthink(plan: str, config: str) -> str:
    return (
        "<dthink>\n"
        f"plan: {plan}\n"
        f"config: {config}\n"
        "</dthink>"
    )


def code_block(code: str) -> str:
    return "<code>\n" + textwrap.dedent(code).strip() + "\n</code>"


def verify_block(text: str) -> str:
    return "<verify>\n" + text.strip() + "\n</verify>"


def report_block(text: str) -> str:
    return "<report>\n" + text.strip() + "\n</report>"


def schema_code() -> str:
    return """
    from pathlib import Path
    import pandas as pd

    root = Path("test/data")
    for path in sorted(root.glob("*.csv")):
        df = pd.read_csv(path)
        print(f"[SCHEMA] {path.name}: shape={df.shape}")
        print(list(df.columns))
        print(df.head(3).to_string(index=False))
        print("missing_rate=", df.isna().mean().round(3).to_dict())
    """


def predict_then_optimize_code() -> str:
    return """
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    data_dir = Path("test/data")
    out_dir = Path("submission")
    out_dir.mkdir(exist_ok=True)

    hist = pd.read_csv(data_dir / "sales_history.csv")
    items = pd.read_csv(data_dir / "items.csv")
    future = pd.read_csv(data_dir / "future_context.csv")
    cons = pd.read_csv(data_dir / "constraints.csv").iloc[0]

    target = "sales_qty"
    id_cols = ["date", "item_id"]
    features = [c for c in future.columns if c in hist.columns and c not in [target]]
    X = hist[features].copy()
    y = hist[target].clip(lower=0)
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    model = Pipeline([("prep", prep), ("rf", RandomForestRegressor(n_estimators=120, random_state=7, n_jobs=-1))])
    tr, va = train_test_split(hist, test_size=0.2, random_state=7)
    model.fit(tr[features], tr[target])
    val_pred = np.maximum(model.predict(va[features]), 0)
    print("validation_MAE", mean_absolute_error(va[target], val_pred))

    pred = np.maximum(model.predict(future[features]), 0)
    forecast = future[["date", "item_id"]].copy()
    forecast["predicted_sales_qty"] = pred
    forecast.to_csv(out_dir / "forecast.csv", index=False)

    demand = forecast.groupby("item_id")["predicted_sales_qty"].sum().reset_index(name="pred_demand")
    plan = items.merge(demand, on="item_id", how="left").fillna({"pred_demand": 0})
    max_order = int(cons["max_order_per_item"])
    plan["need"] = (plan["pred_demand"] - plan["current_stock"]).clip(lower=0)
    plan["score"] = (plan["unit_price"] - plan["unit_cost"]) / plan["unit_cost"].clip(lower=1e-6)
    order = {row.item_id: 0 for row in plan.itertuples()}
    budget_left = float(cons["budget"])
    space_cap = float(cons["storage_capacity"])
    current_space = float((items["current_stock"] * items["stock_space"]).sum())
    for row in plan.sort_values("score", ascending=False).itertuples():
        cap_qty = min(max_order, int(np.ceil(row.need)))
        for _ in range(cap_qty):
            if budget_left >= row.unit_cost and current_space + row.stock_space <= space_cap:
                order[row.item_id] += 1
                budget_left -= row.unit_cost
                current_space += row.stock_space
    order_plan = pd.DataFrame({"item_id": list(order.keys()), "order_qty": list(order.values())})
    order_plan["order_qty"] = order_plan["order_qty"].astype(int).clip(lower=0)
    order_plan.to_csv(out_dir / "order_plan.csv", index=False)

    report = [
        "# 建模报告",
        f"验证集 MAE: {mean_absolute_error(va[target], val_pred):.4f}",
        f"预算使用: {float((order_plan.merge(items, on='item_id')['order_qty'] * order_plan.merge(items, on='item_id')['unit_cost']).sum()):.2f}",
        f"库容使用: {current_space:.2f}",
        "方法: 随机森林预测未来需求，并用利润率排序的贪心方法生成整数订货计划。"
    ]
    (out_dir / "report.md").write_text("\\n".join(report), encoding="utf-8")
    """


def tabular_ml_code() -> str:
    return """
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    data_dir = Path("test/data")
    out_dir = Path("submission")
    out_dir.mkdir(exist_ok=True)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test_features.csv")

    target = [c for c in train.columns if c not in test.columns][0]
    id_col = "sample_id" if "sample_id" in test.columns else test.columns[0]
    features = [c for c in test.columns if c != id_col]
    X, y = train[features].copy(), train[target]
    task_is_classification = y.nunique() <= 20 and set(y.dropna().unique()).issubset(set(range(20)))

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in features if c not in num_cols]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    estimator = RandomForestClassifier(n_estimators=160, random_state=11, n_jobs=-1) if task_is_classification else RandomForestRegressor(n_estimators=160, random_state=11, n_jobs=-1)
    model = Pipeline([("prep", prep), ("model", estimator)])
    tr_idx, va_idx = train_test_split(np.arange(len(train)), test_size=0.2, random_state=11, stratify=y if task_is_classification else None)
    model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    if task_is_classification and hasattr(model.named_steps["model"], "predict_proba"):
        val_score = model.predict_proba(X.iloc[va_idx])[:, -1]
        metric = roc_auc_score(y.iloc[va_idx], val_score)
        pred = model.predict_proba(test[features])[:, -1]
        metric_name = "AUC"
    else:
        val_score = model.predict(X.iloc[va_idx])
        metric = mean_absolute_error(y.iloc[va_idx], val_score)
        pred = model.predict(test[features])
        metric_name = "MAE"
    print(metric_name, metric)

    sub = pd.DataFrame({id_col: test[id_col], "prediction_score": pred})
    sub.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "report.md").write_text(f"# 建模报告\\n{metric_name}: {metric:.4f}\\n使用 sklearn Pipeline 保证训练和测试处理一致。\\n", encoding="utf-8")
    """


def combinatorial_code() -> str:
    return """
    from pathlib import Path
    import pandas as pd

    data_dir = Path("test/data")
    out_dir = Path("submission")
    out_dir.mkdir(exist_ok=True)
    items = pd.read_csv(data_dir / "items.csv")
    cons = pd.read_csv(data_dir / "constraints.csv").iloc[0]

    selected = set(items.loc[items.get("must_choose", 0) == 1, "item_id"])

    def feasible(chosen):
        df = items[items["item_id"].isin(chosen)]
        if df.empty:
            return True
        checks = [
            df["cost"].sum() <= cons["budget"],
            df["labor_hours"].sum() <= cons["labor_limit"],
            df["space_units"].sum() <= cons["space_limit"],
            df["risk_score"].mean() <= cons["max_avg_risk"],
            len(set(df["group"])) >= int(cons["min_groups_covered"]),
            len(df) <= int(cons["max_items_selected"]),
        ]
        return all(bool(x) for x in checks)

    candidates = items[~items["item_id"].isin(selected)].copy()
    candidates["ratio"] = candidates["expected_value"] / candidates[["cost", "labor_hours", "space_units"]].sum(axis=1).clip(lower=1e-6)
    for row in candidates.sort_values("ratio", ascending=False).itertuples():
        trial = selected | {row.item_id}
        if feasible(trial):
            selected = trial

    out = items[["item_id"]].copy()
    out["selected"] = out["item_id"].isin(selected).astype(int)
    out.to_csv(out_dir / "selection.csv", index=False)
    chosen = items.merge(out, on="item_id").query("selected == 1")
    value = chosen["expected_value"].sum()
    violations = 0 if feasible(set(chosen["item_id"])) else 1
    (out_dir / "report.md").write_text(
        f"# 组合优化报告\\n总价值: {value:.2f}\\n约束违反数: {violations}\\n方法: 先选 must_choose，再按单位资源收益贪心扩展可行解。\\n",
        encoding="utf-8"
    )
    """


def routing_code() -> str:
    return """
    from pathlib import Path
    import pandas as pd

    data_dir = Path("test/data")
    out_dir = Path("submission")
    out_dir.mkdir(exist_ok=True)
    nodes = pd.read_csv(data_dir / "nodes.csv")
    edges = pd.read_csv(data_dir / "edges.csv")
    vehicles = pd.read_csv(data_dir / "vehicles.csv")

    depot = "DEPOT"
    customers = [n for n in nodes["node_id"].tolist() if n != depot]
    demand = dict(zip(nodes["node_id"], nodes["demand"]))
    dist = {(r.from_node, r.to_node): r.distance for r in edges.itertuples()}
    time = {(r.from_node, r.to_node): r.travel_time for r in edges.itertuples()}

    unserved = set(customers)
    rows = []
    for v in vehicles.itertuples():
        cap_left = float(v.capacity)
        route = [depot]
        current = depot
        elapsed = 0.0
        while unserved:
            feasible = [c for c in unserved if demand[c] <= cap_left and (current, c) in dist]
            if not feasible:
                break
            nxt = min(feasible, key=lambda c: dist[(current, c)])
            back_time = time.get((nxt, depot), 0)
            if elapsed + time[(current, nxt)] + back_time > float(v.max_route_time):
                break
            route.append(nxt)
            unserved.remove(nxt)
            cap_left -= float(demand[nxt])
            elapsed += float(time[(current, nxt)])
            current = nxt
        route.append(depot)
        for seq, node in enumerate(route):
            rows.append({"vehicle_id": v.vehicle_id, "sequence": seq, "node_id": node})
        if not unserved:
            break

    routes = pd.DataFrame(rows)
    routes.to_csv(out_dir / "routes.csv", index=False)
    covered = set(routes["node_id"]) - {depot}
    missing = sorted(set(customers) - covered)
    (out_dir / "report.md").write_text(
        f"# 路径规划报告\\n覆盖客户数: {len(covered)}/{len(customers)}\\n遗漏客户: {missing}\\n方法: 按车辆容量和路线时间约束进行最近邻构造。\\n",
        encoding="utf-8"
    )
    """


def scheduling_code() -> str:
    return """
    from pathlib import Path
    import pandas as pd

    data_dir = Path("test/data")
    out_dir = Path("submission")
    out_dir.mkdir(exist_ok=True)
    machines = pd.read_csv(data_dir / "machines.csv")
    jobs = pd.read_csv(data_dir / "jobs.csv")
    ops = pd.read_csv(data_dir / "operations.csv")
    setup = pd.read_csv(data_dir / "setup_times.csv")

    machine_available = dict(zip(machines["machine_id"], machines["available_from"]))
    job_available = dict(zip(jobs["job_id"], jobs["release_time"]))
    last_family = {m: None for m in machine_available}
    setup_lookup = {(r.machine_id, r.from_family, r.to_family): r.setup_time for r in setup.itertuples()}
    job_due = dict(zip(jobs["job_id"], jobs["due_time"]))
    job_penalty = dict(zip(jobs["job_id"], jobs["late_penalty_per_min"]))

    rows = []
    ordered_jobs = jobs.sort_values(["due_time", "release_time"])["job_id"].tolist()
    for job_id in ordered_jobs:
        for op in ops[ops["job_id"] == job_id].sort_values("sequence").itertuples():
            m = op.machine_id
            prev_family = last_family.get(m)
            setup_time = 0 if prev_family is None else setup_lookup.get((m, prev_family, op.setup_family), 0)
            start = max(float(machine_available[m]) + setup_time, float(job_available[job_id]))
            end = start + float(op.processing_time)
            rows.append({"job_id": job_id, "operation_id": op.operation_id, "machine_id": m, "start_time": start, "end_time": end})
            machine_available[m] = end
            job_available[job_id] = end
            last_family[m] = op.setup_family

    schedule = pd.DataFrame(rows)
    schedule.to_csv(out_dir / "schedule.csv", index=False)
    completion = schedule.groupby("job_id")["end_time"].max()
    total_late = sum(max(0.0, completion[j] - job_due[j]) * job_penalty[j] for j in completion.index)
    (out_dir / "report.md").write_text(
        f"# 排程报告\\n总加权延误: {total_late:.2f}\\n最大完工时间: {schedule['end_time'].max():.2f}\\n方法: 按交期排序，并逐工序分配到指定机器的最早可行时间。\\n",
        encoding="utf-8"
    )
    """


CATEGORY_CODE = {
    "predict_then_optimize": predict_then_optimize_code,
    "tabular_ml": tabular_ml_code,
    "combinatorial_optimization": combinatorial_code,
    "routing_network": routing_code,
    "scheduling_resource": scheduling_code,
}


def config_for_category(category: str, method_hint: str, stage: str) -> str:
    if stage == "task_understanding":
        return f"方法方向参考 {method_hint}；先采用本地可运行基线，固定随机种子，单次代码运行控制在 60 秒内。"
    if stage == "data_schema_code":
        return "使用 pandas 读取 test/data 下所有 CSV；每个文件展示 shape、字段、前 3 行和缺失率；不训练模型，不生成最终提交。"
    if stage == "preprocess_code":
        if category in {"predict_then_optimize", "tabular_ml"}:
            return "数值列使用中位数填补，类别列使用众数填补和 OneHotEncoder；训练/测试共用同一套 Pipeline，随机种子固定。"
        if category == "combinatorial_optimization":
            return "用 pandas 保留 item_id、资源消耗、收益和约束字段；二进制选择列固定为 0/1；先做可行性检查再优化。"
        if category == "routing_network":
            return "用 pandas 构造节点需求表、边距离表和车辆容量表；DEPOT 固定为起终点；先保证覆盖和容量可行。"
        return "用 pandas 按 job_id 和 sequence 排序工序；机器可用时间和 job release_time 作为初始时间；显式保留 setup_family。"
    if stage == "model_or_optimize_code":
        if category == "predict_then_optimize":
            return "需求预测使用随机森林回归，树数量约 120，验证集比例 20%，随机种子 7；订货优化使用非负整数贪心，预算和库容逐步扣减。"
        if category == "tabular_ml":
            return "表格模型使用随机森林分类/回归，树数量约 160，验证集比例 20%，随机种子 11；类别变量用 OneHotEncoder 处理未知类别。"
        if category == "combinatorial_optimization":
            return "先选 must_choose 项，再按单位资源收益贪心扩展；每次加入候选项前检查预算、人力、空间、风险、覆盖和数量上限。"
        if category == "routing_network":
            return "路线构造使用最近邻启发式；逐车分配客户，容量和最大路线时间作为硬过滤；每条路线都补 DEPOT 起点和终点。"
        return "排程使用最早交期优先的列表调度；每道工序安排在机器和 job 均可用的最早时间；setup_time 按相邻工序族加入。"
    if stage.startswith("repair_"):
        return "只做局部修复；先打印真实字段或当前输出字段；保持原输出文件名不变；修复后再次生成 submission 并打印关键检查结果。"
    return f"方法方向参考 {method_hint}；配置保持简单可复现，优先满足格式和硬约束。"


def repair_code(category: str, error_index: int) -> str:
    if category == "tabular_ml":
        return """
        from pathlib import Path
        import pandas as pd

        data_dir = Path("test/data")
        train = pd.read_csv(data_dir / "train.csv")
        test = pd.read_csv(data_dir / "test_features.csv")
        print("train_columns", list(train.columns))
        print("test_columns", list(test.columns))

        target = [c for c in train.columns if c not in test.columns][0]
        id_col = "sample_id" if "sample_id" in test.columns else test.columns[0]
        feature_cols = [c for c in test.columns if c != id_col]
        categorical_cols = [c for c in feature_cols if train[c].dtype == "object"]
        numeric_cols = [c for c in feature_cols if c not in categorical_cols]
        print("target", target)
        print("numeric_cols", numeric_cols)
        print("categorical_cols", categorical_cols)
        """
    if category == "predict_then_optimize":
        return """
        import pandas as pd
        from pathlib import Path

        data_dir = Path("test/data")
        out_dir = Path("submission")
        out_dir.mkdir(exist_ok=True)
        hist = pd.read_csv(data_dir / "sales_history.csv")
        future = pd.read_csv(data_dir / "future_context.csv")
        print("history columns:", list(hist.columns))
        target = "sales_qty"
        assert target in hist.columns, "题面目标列 sales_qty 不存在，需要重新检查数据。"
        forecast = future[["date", "item_id"]].copy()
        baseline = hist.groupby("item_id")[target].mean().rename("predicted_sales_qty")
        forecast = forecast.merge(baseline, on="item_id", how="left")
        forecast["predicted_sales_qty"] = forecast["predicted_sales_qty"].fillna(hist[target].mean()).clip(lower=0)
        forecast.to_csv(out_dir / "forecast.csv", index=False)
        print("forecast columns:", list(forecast.columns))
        """
    if category == "combinatorial_optimization":
        return """
        import pandas as pd
        from pathlib import Path

        data_dir = Path("test/data")
        out_dir = Path("submission")
        out_dir.mkdir(exist_ok=True)
        items = pd.read_csv(data_dir / "items.csv")
        output = items[["item_id"]].copy()
        output["selected"] = items.get("must_choose", 0).astype(int).clip(0, 1)
        output.to_csv(out_dir / "selection.csv", index=False)
        print("selection columns:", list(output.columns))
        print("selected unique:", sorted(output["selected"].unique()))
        """
    if category == "routing_network":
        return """
        import pandas as pd
        from pathlib import Path

        data_dir = Path("test/data")
        out_dir = Path("submission")
        out_dir.mkdir(exist_ok=True)
        nodes = pd.read_csv(data_dir / "nodes.csv")
        vehicles = pd.read_csv(data_dir / "vehicles.csv")
        depot = "DEPOT"
        customers = [x for x in nodes["node_id"].tolist() if x != depot]
        rows = []
        vehicle_id = vehicles.iloc[0]["vehicle_id"]
        route = [depot] + customers + [depot]
        for seq, node in enumerate(route):
            rows.append({"vehicle_id": vehicle_id, "sequence": seq, "node_id": node})
        routes = pd.DataFrame(rows)
        routes.to_csv(out_dir / "routes.csv", index=False)
        print("route starts and ends with", route[0], route[-1])
        """
    return """
    import pandas as pd
    from pathlib import Path

    data_dir = Path("test/data")
    out_dir = Path("submission")
    out_dir.mkdir(exist_ok=True)
    ops = pd.read_csv(data_dir / "operations.csv")
    jobs = pd.read_csv(data_dir / "jobs.csv")
    release = dict(zip(jobs["job_id"], jobs["release_time"]))
    rows = []
    job_time = {j: release[j] for j in release}
    for op in ops.sort_values(["job_id", "sequence"]).itertuples():
        start = float(job_time[op.job_id])
        end = start + float(op.processing_time)
        rows.append({"job_id": op.job_id, "operation_id": op.operation_id, "machine_id": op.machine_id, "start_time": start, "end_time": end})
        job_time[op.job_id] = end
    schedule = pd.DataFrame(rows)
    schedule.to_csv(out_dir / "schedule.csv", index=False)
    print("schedule columns:", list(schedule.columns))
    """


def stage_input(
    expanded_problem: dict[str, Any],
    problem_text: str,
    stage: str,
    existing_steps: str,
    latest_obs: str,
    schema: list[dict[str, Any]],
) -> str:
    return textwrap.dedent(
        f"""\
        [PROBLEM]
        {problem_text}

        [EXISTING_STEPS]
        当前阶段：{stage}
        已知数据结构：
        {schema_summary(schema) if schema else "尚未读取数据表结构。"}
        已有步骤摘要：{existing_steps}
        最新观测：{latest_obs}
        """
    ).strip()


def make_outputs(
    category: str,
    problem: dict[str, Any],
    schema: list[dict[str, Any]],
    expanded_problem: dict[str, Any],
) -> dict[str, str]:
    output_summary = required_output_summary(problem)
    constraints = "；".join(problem.get("constraints", [])[:3])
    method_hint = expanded_problem.get("method_hint", "稳健可运行基线")
    validation_focus = expanded_problem.get("validation_focus", "检查输出格式和硬约束")
    objective = expanded_problem.get("scenario_objective", "完成题目要求的建模与提交")
    return {
        "task_understanding": "\n".join(
            [
                qthink("当前刚接收题目，必须先把任务类型、可见数据、硬约束和提交文件理清楚。下一步不直接求最优，而是先确定可运行的解题路线。"),
                dthink(
                    "识别这是本地数据驱动的建模/优化任务，先列出输入文件、目标、约束和交付物。",
                    config_for_category(category, method_hint, "task_understanding"),
                ),
            ]
        ),
        "data_schema_code": "\n".join(
            [
                qthink("当前需要确认真实文件、字段、缺失值和样例行，避免后续代码猜列名。"),
                dthink(
                    "先遍历 test/data 下的 CSV，打印 shape、columns、head 和缺失率。",
                    config_for_category(category, method_hint, "data_schema_code"),
                ),
                code_block(schema_code()),
            ]
        ),
        "preprocess_code": "\n".join(
            [
                qthink("数据结构已经确认，下一步要建立稳健的数据读取和预处理骨架。"),
                dthink(
                    "按任务类型区分目标列、ID 列、数值列和类别列，并保证训练/测试或输入/输出处理一致。",
                    config_for_category(category, method_hint, "preprocess_code"),
                ),
                code_block(CATEGORY_CODE[category]()),
            ]
        ),
        "model_or_optimize_code": "\n".join(
            [
                qthink("已有数据读取和预处理思路，现在需要生成完整可运行的基线解法并写入 submission。"),
                dthink(
                    "用稳定可运行的模型或启发式先产出合法提交，再用验证逻辑检查格式和硬约束。",
                    config_for_category(category, method_hint, "model_or_optimize_code"),
                ),
                code_block(CATEGORY_CODE[category]()),
            ]
        ),
        "verify_success": verify_block(
            textwrap.dedent(
                f"""\
                1. 代码结果：上一轮观测为 Execution Success，说明 solution.py 没有直接崩溃；仍需以实际 submission 文件和字段为准判断是否完成。
                2. 解题目标：本题目标是{objective}，验证时要确认输出没有偏离该目标，不能只生成无关统计或空文件。
                3. 输出文件：检查必需输出是否齐全：{output_summary}
                4. 字段与行数：检查 CSV 字段是否严格匹配 required_outputs；预测类任务还要检查行数、ID 对齐、预测值是否有限且范围合理。
                5. 硬约束：检查关键约束是否满足：{constraints}
                6. 验证重点：重点关注 {validation_focus}。
                7. 结论：若文件、字段、目标和硬约束均通过，可以进入 <report>；否则下一步应进入修复阶段并说明失败项。
                """
            )
        ),
        "repair_runtime_error": "\n".join(
            [
                qthink("最新观测显示代码运行失败，当前阶段应先定位具体错误来源，而不是重写无关算法。"),
                dthink(
                    "根据报错信息最小化修复：优先检查真实列名、字段类型、类别编码、输出字段和文件路径。",
                    config_for_category(category, method_hint, "repair_runtime_error"),
                ),
                code_block(repair_code(category, 0)),
            ]
        ),
        "repair_format_or_constraint": "\n".join(
            [
                qthink("代码可能已经能运行，但提交格式或硬约束仍有风险，需要针对测评器要求修正。"),
                dthink(
                    "不要改变题目目标，先保证 required_outputs 字段齐全、类型正确、约束可验证。",
                    config_for_category(category, method_hint, "repair_format_or_constraint"),
                ),
                code_block(repair_code(category, 1)),
            ]
        ),
        "final_report": report_block(
            textwrap.dedent(
                f"""\
                # 阶段性建模报告
                已基于可见的 test/data 数据完成一版可运行基线，并生成题目要求的 submission 文件。

                ## 方法摘要
                采用稳健优先的冷启动策略：先读取真实字段并处理缺失/类别/约束，再使用可复现的 sklearn 模型或启发式优化方法生成结果。

                ## 结果与验证
                已检查必需输出：{output_summary}
                已检查关键约束：{constraints}

                ## 局限性
                当前方案优先保证可运行、格式正确和硬约束可行，目标函数值仍可通过更强模型、局部搜索、参数调优或专用求解器继续改进。

                ## 复现方式
                在题目根目录运行生成的 Python 代码，代码只读取 test/data，不依赖 benchmark/private。
                """
            )
        ),
    }


def existing_steps_for_stage(stage: str, category: str) -> str:
    if stage == "task_understanding":
        return "无。当前是第一步。"
    if stage == "data_schema_code":
        return "已完成初步任务理解：需要先确认真实数据 schema，再进入建模或优化。"
    if stage == "preprocess_code":
        return "已读取数据表结构，知道输入文件、主要字段、缺失值和必需输出。"
    if stage == "model_or_optimize_code":
        return "已完成数据检查和预处理设计，需要生成可运行基线并写入 submission。"
    if stage == "verify_success":
        return "已有一版 solution.py 执行结束，并尝试生成 submission 文件。"
    if stage == "repair_runtime_error":
        return "上一轮已生成代码，但执行器返回报错。需要根据 obs 做局部修复。"
    if stage == "repair_format_or_constraint":
        return "上一轮代码基本能运行，但验证器发现格式或硬约束不满足。"
    return "代码已执行并通过基础文件/字段/约束检查，现在需要生成基于证据的报告。"


def latest_obs_for_stage(stage: str, category: str, variant_index: int, schema: list[dict[str, Any]]) -> str:
    if stage == "task_understanding":
        return "尚未执行代码。"
    if stage == "data_schema_code":
        return "尚未读取数据。"
    if stage == "preprocess_code":
        return "数据检查完成，已获得真实 columns。"
    if stage == "model_or_optimize_code":
        return "预处理策略已确定，尚未生成最终 submission。"
    if stage == "verify_success":
        return "obs: Execution Success；submission 目录中已有候选输出文件，需要进行验证。"
    if stage in {"repair_runtime_error", "repair_format_or_constraint"}:
        errors = ERROR_OBS[category]
        return errors[(variant_index + (0 if stage == "repair_runtime_error" else 1)) % len(errors)]
    return "obs: 验证器确认必需文件存在，字段匹配，未发现硬约束严重违规。"


def build_expanded_problem(
    idx: int,
    source_problem: dict[str, Any],
    category_id: str,
    source_root: Path,
    variant_index: int,
    schema: list[dict[str, Any]],
) -> dict[str, Any]:
    profile = variant_profile(category_id, source_problem, variant_index)
    expanded_id = f"OTCD_{idx:04d}"
    source_id = source_problem["problem_id"]
    problem_text = compact_problem_text(source_problem, str(source_root), profile)
    return {
        "expanded_problem_id": expanded_id,
        "source_problem_id": source_id,
        "category_id": category_id,
        "category_name": source_problem.get("category_name", ""),
        "title": f"{profile['title']}｜online TCD 冷启动变体 {variant_index + 1}",
        "variant_focus": profile["focus"],
        "scenario_domain": profile["scenario_domain"],
        "scenario_objective": profile["scenario_objective"],
        "scenario_context": profile["scenario_context"],
        "method_hint": profile["method_hint"],
        "validation_focus": profile["validation_focus"],
        "source_problem_root": str(source_root),
        "model_visible_files": ["test/test.json", "test/data/*"],
        "problem_text": problem_text,
        "data_schema": schema,
        "required_outputs": source_problem.get("required_outputs", []),
        "constraints": source_problem.get("constraints", []),
        "source_hash": stable_hash(problem_text + str(variant_index)),
    }


def make_sample(
    sample_id: str,
    expanded_problem: dict[str, Any],
    source_problem: dict[str, Any],
    stage: str,
    output: str,
    schema: list[dict[str, Any]],
    variant_index: int,
) -> dict[str, Any]:
    category = expanded_problem["category_id"]
    existing = existing_steps_for_stage(stage, category)
    obs = latest_obs_for_stage(stage, category, variant_index, schema)
    inp = stage_input(expanded_problem, expanded_problem["problem_text"], stage, existing, obs, schema)
    return {
        "sample_id": sample_id,
        "expanded_problem_id": expanded_problem["expanded_problem_id"],
        "source_problem_id": expanded_problem["source_problem_id"],
        "category_id": category,
        "stage": stage,
        "input": inp,
        "output": output,
        "messages": [
            {"role": "system", "content": STAGE_PROMPT},
            {"role": "user", "content": inp},
            {"role": "assistant", "content": output},
        ],
        "metadata": {
            "format": "problem+prompt+existing_steps -> next_action",
            "teacher_style": "gpt5.5_simulated_stage_trace",
            "student_target": "qwen3.5_4b_cold_start",
            "online_tcd_phase": "sft1",
            "uses_private_benchmark": False,
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_source_tasks(source_root: Path) -> dict[str, list[dict[str, Any]]]:
    manifest = read_json(source_root / "TASK_MANIFEST.json")
    tasks_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in manifest["problems"]:
        pid = item["problem_id"]
        test_path = source_root / "problems" / pid / "test" / "test.json"
        test = read_json(test_path)
        test["category_id"] = item["category_id"]
        test["category_name"] = item["category_name"]
        tasks_by_cat[item["category_id"]].append(test)
    return tasks_by_cat


def split_samples(samples: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_problem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        by_problem[s["expanded_problem_id"]].append(s)
    pids = sorted(by_problem)
    rng.shuffle(pids)
    n = len(pids)
    train_pids = set(pids[: int(n * 0.9)])
    valid_pids = set(pids[int(n * 0.9) : int(n * 0.95)])
    test_pids = set(pids[int(n * 0.95) :])
    splits = {"train": [], "valid": [], "test": []}
    for pid, rows in by_problem.items():
        if pid in train_pids:
            splits["train"].extend(rows)
        elif pid in valid_pids:
            splits["valid"].extend(rows)
        elif pid in test_pids:
            splits["test"].extend(rows)
    return splits


def build_dataset(args: argparse.Namespace) -> None:
    source_root = Path(args.source_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "splits").mkdir(exist_ok=True)
    (output_root / "prompts").mkdir(exist_ok=True)
    (output_root / "by_stage").mkdir(exist_ok=True)
    (output_root / "by_category").mkdir(exist_ok=True)
    (output_root / "tag_subsets").mkdir(exist_ok=True)

    tasks_by_cat = load_source_tasks(source_root)
    per_cat = args.problem_count // len(CATEGORIES)
    remainder = args.problem_count % len(CATEGORIES)
    target_counts = {cat: per_cat + (1 if i < remainder else 0) for i, cat in enumerate(CATEGORIES)}

    expanded: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    problem_idx = 1
    sample_idx = 1
    for cat in CATEGORIES:
        sources = tasks_by_cat[cat]
        for local_idx in range(target_counts[cat]):
            source = sources[local_idx % len(sources)]
            source_pid = source["problem_id"]
            source_problem_root = source_root / "problems" / source_pid
            schema = problem_schema(source_problem_root, source)
            expanded_problem = build_expanded_problem(
                problem_idx,
                source,
                cat,
                source_problem_root,
                local_idx,
                schema,
            )
            expanded.append(expanded_problem)
            outputs = make_outputs(cat, source, schema, expanded_problem)
            for stage in STAGES:
                sample_id = f"SFT1_{sample_idx:06d}"
                samples.append(
                    make_sample(
                        sample_id,
                        expanded_problem,
                        source,
                        stage,
                        outputs[stage],
                        schema,
                        local_idx,
                    )
                )
                sample_idx += 1
            problem_idx += 1

    splits = split_samples(samples, args.seed)
    write_jsonl(output_root / "expanded_problems.jsonl", expanded)
    write_jsonl(output_root / "sft1_samples.jsonl", samples)
    for name, rows in splits.items():
        write_jsonl(output_root / "splits" / f"{name}.jsonl", rows)

    by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tag_subsets: dict[str, list[dict[str, Any]]] = {
        "reasoning_qthink_dthink": [],
        "code_action": [],
        "verify_action": [],
        "report_action": [],
        "repair_action": [],
    }
    for row in samples:
        by_stage[row["stage"]].append(row)
        by_category[row["category_id"]].append(row)
        output = row["output"]
        output_head = output.lstrip()
        if "<qthink>" in output and "<dthink>" in output and "<code>" not in output:
            tag_subsets["reasoning_qthink_dthink"].append(row)
        if "<code>" in output:
            tag_subsets["code_action"].append(row)
        if output_head.startswith("<verify>"):
            tag_subsets["verify_action"].append(row)
        if output_head.startswith("<report>"):
            tag_subsets["report_action"].append(row)
        if row["stage"].startswith("repair_"):
            tag_subsets["repair_action"].append(row)
    for stage, rows in by_stage.items():
        write_jsonl(output_root / "by_stage" / f"{stage}.jsonl", rows)
    for category, rows in by_category.items():
        write_jsonl(output_root / "by_category" / f"{category}.jsonl", rows)
    for name, rows in tag_subsets.items():
        write_jsonl(output_root / "tag_subsets" / f"{name}.jsonl", rows)

    (output_root / "prompts" / "sft1_stage_prompt.md").write_text(STAGE_PROMPT, encoding="utf-8")

    manifest = {
        "name": "online_tcd_sft1_cold_start",
        "language": "zh-CN",
        "source_dataset": str(source_root),
        "expanded_problem_count": len(expanded),
        "sample_count": len(samples),
        "samples_per_problem": len(STAGES),
        "stage_order": STAGES,
        "category_counts": Counter(p["category_id"] for p in expanded),
        "sample_category_counts": Counter(s["category_id"] for s in samples),
        "sample_stage_counts": Counter(s["stage"] for s in samples),
        "splits": {name: len(rows) for name, rows in splits.items()},
        "by_stage_files": {stage: len(rows) for stage, rows in by_stage.items()},
        "by_category_files": {category: len(rows) for category, rows in by_category.items()},
        "tag_subset_files": {name: len(rows) for name, rows in tag_subsets.items()},
        "format": {
            "input": "problem + existing_steps + latest_obs",
            "output": "next action using one or more of <qthink>, <dthink>, <code>, <verify>, <report>",
        },
        "notes": [
            "1000 个问题为基于 60 道 LAO 题的虚拟扩展变体，不复制源 CSV。",
            "样本面向 SFT-1 冷启动，重点训练阶段性下一步动作、可运行代码、验证和修错。",
            "不使用 benchmark/private 数据。",
        ],
    }
    write_json(output_root / "MANIFEST.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build online TCD SFT-1 cold-start dataset")
    parser.add_argument("--source-root", default="data/local_automl_or_tasks")
    parser.add_argument("--output-root", default="data/online_tcd_sft1")
    parser.add_argument("--problem-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260708)
    return parser


def main() -> int:
    build_dataset(build_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
