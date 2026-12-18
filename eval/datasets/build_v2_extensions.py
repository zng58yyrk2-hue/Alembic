#!/usr/bin/env python3
"""Builds and verifies v2 extension datasets (6 Dev + 6 Sealed Test):
- 2 Ultra-Hard Discrimination Math/Science (incl. Chinese coupled Markov chain)
- 2 Chinese 10K-13K Token Long-Context Multi-Hop Synthesis tasks (also testing Q8_0 KV vs F16 KV)
- 1 Chinese Upgraded Executable-Repro Code Audit (cheat-proof fails-buggy/passes-fixed grader)
- 1 Chinese Complex Multi-Constraint Optimization task
Appends cleanly to dev_v1.json -> dev_v2.json and test_v1_sealed.json -> test_v2_sealed.json,
and updates MANIFEST.json SHA-256."""
from __future__ import annotations

import hashlib
import itertools
import json
import textwrap
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

import sys
sys.path.insert(0, str(ROOT))
from eval.datasets.build_datasets import _solve_linear_fractions, sha256_file
from eval.harness.graders import grade_response


def solve_lattice_no3run(nx: int, ny: int, blocked: set) -> int:
    # State: (x, y, last_dir, run_len) where last_dir in {0=R, 1=U}, run_len in {1, 2}
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def dp(x: int, y: int, last: int, run: int) -> int:
        if (x, y) in blocked or x > nx or y > ny:
            return 0
        if x == nx and y == ny:
            return 1
        tot = 0
        # Move R (0)
        if x + 1 <= nx and not (last == 0 and run == 2):
            tot += dp(x + 1, y, 0, run + 1 if last == 0 else 1)
        # Move U (1)
        if y + 1 <= ny and not (last == 1 and run == 2):
            tot += dp(x, y + 1, 1, run + 1 if last == 1 else 1)
        return tot

    return dp(1, 0, 0, 1) + dp(0, 1, 1, 1)


def solve_coupled_coin_markov(p_head: Fraction, win_diff: int, lose_diff: int, max_consec_tails: int) -> Fraction:
    """Biased coin (P(H)=p_head). Win when H-T == win_diff; lose when T-H == lose_diff OR max_consec_tails consecutive T."""
    # Transient states: (diff, consec_t) where -lose_diff < diff < win_diff and 0 <= consec_t < max_consec_tails
    states = [
        (d, ct)
        for d in range(-lose_diff + 1, win_diff)
        for ct in range(max_consec_tails)
    ]
    idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    A = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    b = [Fraction(0) for _ in range(n)]
    p_tail = Fraction(1, 1) - p_head
    for s in states:
        i = idx[s]
        d, ct = s
        A[i][i] = Fraction(1, 1)
        # Head -> (d + 1, 0)
        if d + 1 == win_diff:
            b[i] += p_head
        else:
            A[i][idx[(d + 1, 0)]] -= p_head
        # Tail -> (d - 1, ct + 1)
        if d - 1 == -lose_diff or ct + 1 == max_consec_tails:
            pass  # lose -> contributes 0
        else:
            A[i][idx[(d - 1, ct + 1)]] -= p_tail
    sol = _solve_linear_fractions(A, b)
    return sol[idx[(0, 0)]]


def build_chinese_long_ledger_dev_01() -> Tuple[str, str]:
    """~10.5K-12K token realistic Chinese aerospace power-budget engineering ledger with scattered ECO overrides."""
    sections = []
    # Exact ground-truth parameters (with deliberate scattered ECO amendments!)
    # Initial battery: 4800 Wh (Sec 2), ECO in Sec 27 revises initial usable battery to 4450 Wh
    # Stage 1 (轨道巡航 6h): base load 180W (Sec 5) + payload A 75W (Sec 8); ECO Sec 21 reduces base load by 25W -> 155+75 = 230W * 6h = 1380 Wh
    # Stage 2 (激光数传 3h): base 155W + laser 240W (Sec 11) + thermal 45W (Sec 14); ECO Sec 31 raises laser to 290W -> 490W * 3h = 1470 Wh
    # Stage 3 (日照充电 4h): solar array gross 420W (Sec 16), conversion efficiency 80% (Sec 24 -> net 336W), while base load 155W runs -> net charge = (336 - 155) * 4h = 724 Wh
    # Stage 4 (安全休眠 5h): sleep draw 92W (Sec 19), ECO Sec 34 adds 18W watchdog -> 110W * 5h = 550 Wh
    # Final remaining energy = 4450 - 1380 - 1470 + 724 - 550 = 1774 Wh!
    gt_val = 4450 - (155 + 75) * 6 - (155 + 290 + 45) * 3 + (420 * 80 // 100 - 155) * 4 - (92 + 18) * 5
    assert gt_val == 1774

    special = {
        2: "【基线电源规格】主锂离子电池组初始标称可用容量设定为 4800 Wh（放电深度保护阈值已扣除，所有阶段计算均以可用容量为起点）。",
        5: "【阶段一：轨道巡航基线】任务第一阶段持续 6 小时。平台基础总线功耗初始标定为 180 W，全阶段连续运行；除安全休眠阶段外，该平台基础总线功耗在阶段二与阶段三期间同样持续生效。",
        8: "【有效载荷 A 配置】阶段一同步开启多光谱成像仪（载荷 A），其稳态功耗为 75 W，仅在阶段一开启，其余阶段完全断电。",
        11: "【阶段二：高速激光数传基线】任务第二阶段持续 3 小时。除平台基础总线功耗外，开启星地激光终端，初版测试标定功耗为 240 W。",
        14: "【主动热控补充】激光数传期间需全程联动开启主动液冷热控回路，稳态功耗 45 W，仅在阶段二运行。",
        16: "【阶段三：日照充电基线】任务第三阶段持续 4 小时，卫星进入阳照区展开太阳翼。太阳翼毛发电功率为 420 W，充电期间平台基础总线维持运行，无额外载荷与热控开启。",
        19: "【阶段四：安全休眠基线】任务第四阶段持续 5 小时，卫星转入低功耗安全休眠模式（替代原平台基础总线功耗），初版休眠总功耗为 92 W。",
        21: "【工程变更令 ECO-2026-07（生效并覆盖第 5 节）】经热真空复测优化电源管理芯片后，平台基础总线功耗由原 180 W 下调 25 W，即修订为 155 W。该修订对所有启用平台基础总线的阶段（阶段一、阶段二、阶段三）统一生效。",
        24: "【充电链路损耗标定（补充第 16 节）】受 MPPT 控制器与线缆压降影响，太阳翼毛发电功率转换为进入总线有效电功率的综合效率为 80%（即进入总线的有效功率 = 毛发电功率 × 80%，再扣除同期平台基础总线功耗后即为净充入电池的功率）。",
        27: "【工程变更令 ECO-2026-12（生效并覆盖第 2 节）】因发射前电池老化抽检裕度收紧，主电池组初始可用容量由原 4800 Wh 正式修订为 4450 Wh。",
        31: "【工程变更令 ECO-2026-19（生效并覆盖第 11 节）】为提升恶劣天气链路余量，阶段二星地激光终端的发射功率上调，其稳态功耗由初版 240 W 正式修订为 290 W。",
        34: "【工程变更令 ECO-2026-23（生效并补充第 19 节）】根据在轨防单粒子翻转安全审计要求，阶段四安全休眠期间必须常开独立看门狗监控电路，在初版 92 W 休眠功耗基础上额外增加 18 W。",
    }

    topics = [
        "星载姿控飞轮动量卸载例行记录", "星敏感器杂散光抑制挡板力学分析", "S波段测控天线方向图地面暗室复测",
        "星务计算机双机热备切换时序日志", "多层隔热组件（MLI）热导率抽检归档", "太阳翼展开铰链阻尼器低温扭矩记录",
        "姿轨控推进剂储箱压力传感器漂移标定", "星载固态存储器坏块扫描与磨损均衡报告", "电磁兼容（EMC）辐射发射摸底试验记录",
        "整星振动台正弦扫描一阶模态频率核查", "热管等温性能真空罐复核数据", "星上时间同步 PPS 秒脉冲抖动统计",
        "遥测分包协议帧同步字校验测试", "锂电池单体电压均衡板温度巡检", "在轨软件上注断点续传校验演练",
        "太阳敏感器视场遮挡几何仿真综述", "姿控磁力矩器剩磁补偿系数回归", "整星质量特性与转动惯量配平纪要",
        "星箭分离解锁机构同步性试验记录", "空间辐照总剂量元器件批次追溯表", "光学相机焦面温度梯度稳定性报告",
        "星载总线 CAN/SpaceWire 冗余切换演练", "地面测控站过境弧段仰角遮蔽统计", "自主故障诊断 FDIR 告警分级配置表",
    ]
    for sec in range(1, 37):
        topic = topics[(sec - 1) % len(topics)]
        filler = (
            f"本章节记录编号为 LOG-SAT-{sec:03d} 的子系统工程核查内容（主题：{topic}）。"
            f"试验批次为 B2026-{sec:02d}，环境舱气压维持在 1.2e-4 Pa 以下，采样周期 500 ms，共采集连续稳态帧 {1200 + sec * 37} 组。"
            f"核查小组对照《微小卫星通用环境试验规范》逐项检查了接口定义、冗余链路切换耗时（实测 {14 + (sec % 7)} ms，优于 50 ms 指标）、"
            f"结构件紧固力矩复检偏差（小于 2.5%）以及遥测参数包校验和零误码率表现。"
            f"此外，归档了上一迭代遗留的 3 项非关键提示项：包含温控传感器编号丝印对齐、线束扎带间距微调与测试脚本日志时间戳格式统一，"
            f"均已确认不影响飞行主电源能量预算及任务四阶段功耗模型，仅作为常规质量体系追踪记录留存备查。"
            f"在热平衡与电磁兼容复核阶段，测试工程师对主备母线纹波系数、遥控指令译码成功率（100.00%）、星务看门狗复位脉宽（实测 {120 + sec} ms）"
            f"及地面联试仿真器注入的 {8 + (sec % 5)} 类典型故障场景进行了闭环验证，所有遥测遥信指标均满足设计任务书要求，无异常告警残留。"
            f"辅助参考读数（不参与主电池电量结算）：地面测试台辅助供电稳压源输出 {28.0 + (sec % 5) * 0.1:.1f} V，"
            f"机箱外壁监测点 T{sec:02d} 峰值温度 {21.5 + (sec % 9) * 0.8:.1f} ℃，散热面辐射率标称 0.86。"
        )
        body = f"## 第 {sec} 节：{topic}\n" + filler
        if sec in special:
            body += "\n" + special[sec]
        sections.append(body)

    doc = "\n\n".join(sections)
    prompt = (
        "以下是一份包含 36 个章节的微小卫星分系统工程台账，其中分散记录了四阶段任务的电源基线参数以及多份后续生效的《工程变更令（ECO）》"
        "（凡变更令明确修订或补充的数值，一律以最新生效的变更令为准；地面测试台辅助读数不参与结算）。\n\n"
        f"{doc}\n\n"
        "请仔细通读全部 36 节，逐一核对原始基线与所有生效的工程变更令，精确计算卫星依次完成阶段一至阶段四全部任务后，主电池组最终剩余的可用电量（单位：Wh，精确整数）。\n"
        "在回答最后一行严格输出：FINAL_ANSWER: <整数>"
    )
    return prompt, str(gt_val)


def build_chinese_long_ledger_dev_02() -> Tuple[str, Dict[str, Any]]:
    """~10.5K-12K token Chinese microservice SLA & incident audit dossier with 3 buried conflicts + exact breach calc."""
    # Exact buried facts:
    # - Incident 1 (Sec 6): Auth-Gateway down 18 min; Sec 25 postmortem revises actual user-impact duration to 24 min.
    # - Incident 2 (Sec 13): Billing-Core degraded 35 min with 40% error rate; SLA rule (Sec 3) counts degraded minutes weighted by error rate (35 * 0.4 = 14 min effective).
    # - Incident 3 (Sec 29): Search-Index down 15 min, BUT Sec 33 notes Search-Index is Tier-2 (exempt from Tier-1 SLA budget per Sec 3!).
    # - Incident 4 (Sec 32): Ledger-Sync down 11 min (Tier-1).
    # Total Tier-1 effective SLA breach minutes = 24 + 14 + 11 = 49 min!
    # Also find the exact 3 sections containing Policy Conflicts:
    # Conflict A: Sec 9 (audit log retention 90 days) vs Sec 22 (cleanup cron deletes > 30 days)
    # Conflict B: Sec 15 (TLS 1.3 only) vs Sec 28 (legacy partner webhook requires TLS 1.1)
    # Let's ask exact JSON: {"tier1_breach_minutes": 49, "conflict_sections": [9, 15, 22, 28]}
    gt = {"tier1_breach_minutes": 49, "conflict_sections": [9, 15, 22, 28]}

    special = {
        3: "【SLA 结算口径总则】仅 Tier-1 核心服务计入月度 SLA 违约分钟数（Tier-2 辅助服务豁免，不计入总违约分钟数）。完全中断按 100% 时长计入；部分降级按「降级时长 × 错误率」折算为等效违约分钟数。",
        6: "【故障初报 INC-01】Tier-1 服务 `Auth-Gateway` 于本月 4 日发生完全中断，值班初报时长为 18 分钟。",
        9: "【合规审计策略】根据《安全审计保留基线》，所有 Tier-1 服务的操作审计日志必须在主存储中完整保留至少 90 天，严禁提前物理清理。",
        13: "【故障复盘 INC-02】Tier-1 服务 `Billing-Core` 于本月 11 日发生部分降级，持续 35 分钟，期间监测到的平均请求错误率为 40%（已复核无后续修订）。",
        15: "【传输加密基线】所有对外暴露的公网网关与回调端点必须强制启用 TLS 1.3，全面禁止 TLS 1.2 及以下旧版本握手。",
        22: "【运维定时任务配置】主存储空间回收脚本 `clean_audit_logs.sh` 每日凌晨执行，自动物理删除创建时间超过 30 天的所有服务操作审计日志以节省磁盘成本。",
        25: "【INC-01 最终复盘修正（覆盖第 6 节初报）】经全链路网关日志精确对齐，`Auth-Gateway` 本月 4 日的实际用户可感知完全中断时长并非初报的 18 分钟，而是 24 分钟。",
        28: "【第三方对接兼容说明】公网回调网关为兼容老旧合作伙伴系统，在生产环境显式放行并启用了 TLS 1.1 协议握手通道。",
        29: "【故障复盘 INC-03】服务 `Search-Index` 于本月 19 日完全中断 15 分钟。",
        32: "【故障复盘 INC-04】Tier-1 服务 `Ledger-Sync` 于本月 24 日因主从切换异常导致完全中断 11 分钟（已复核定案）。",
        33: "【服务分级名录更新】明确 `Auth-Gateway`、`Billing-Core`、`Ledger-Sync` 为 Tier-1 核心服务；`Search-Index` 归属 Tier-2 辅助检索服务。",
    }

    sections = []
    for sec in range(1, 37):
        filler = (
            f"## 第 {sec} 节：月度平台运维巡检归档 RPT-2026-{sec:02d}\n"
            f"本节汇总了 2026 年 11 月周期内机房集群节点群组 G{(sec % 6) + 1} 的常规巡检情况。集群共运行容器实例 {120 + sec * 5} 个，"
            f"CPU 平均利用率 {24 + (sec % 18)}%，内存水位 {51 + (sec % 22)}%，磁盘 IOPS 峰值处于安全阈值 60% 以内。"
            f"常规巡检覆盖镜像签名核验、证书到期预警（所有内部 mTLS 证书有效期均大于 120 天）、灰度发布回滚演练记录及监控告警静默窗口登记。"
            f"日常变更工单共 {3 + (sec % 4)} 单，均已通过双人复核并在低峰期完成平滑滚动升级，未触发任何跨可用区流量抖动或异常延迟飙升。"
            f"容量规划与容灾复核显示，主备数据库复制延迟 P99 稳定在 {12 + (sec % 9)} ms 以内，对象存储跨区校验任务通过率 100%，"
            f"限流熔断策略均按基线模板自动下发并通过夜间混沌工程注入测试，未发现与生产服务等级协议相抵触的异常变更。"
            f"非违约类信息提示：测试环境压测期间曾出现 {40 + sec} 秒的模拟限流演练（属预案演练，非生产故障，不计入任何 SLA 统计）。"
        )
        if sec in special:
            filler += "\n" + special[sec]
        sections.append(filler)

    prompt = (
        "以下是一份 36 节的中文生产平台月度运维与合规审计档案。请完整核查全部 36 节：\n"
        "1. 严格按照第 3 节的 SLA 结算口径、第 33 节的服务分级以及所有后续复盘修正，精确计算本月 Tier-1 核心服务的总等效 SLA 违约分钟数（整数）。\n"
        "2. 找出档案中存在的**两组直接互相违背的安全/合规策略冲突**所对应的 4 个章节编号（升序整数列表）。\n\n"
        + "\n\n".join(sections)
        + "\n\n在回答最后一行严格输出：\n"
        'FINAL_JSON: {"tier1_breach_minutes": <int>, "conflict_sections": [<int>, <int>, <int>, <int>]}'
    )
    return prompt, gt


def build_chinese_long_ledger_test_01() -> Tuple[str, str]:
    """Sealed Test twin (~11K tokens): Hydro-storage / microgrid dispatch ledger with scattered ECO overrides."""
    # Init reservoir energy: 6200 MWh (Sec 3) -> revised to 5900 MWh (Sec 28)
    # Period 1 (早高峰 5h): city load 310 MW (Sec 6) + industrial 140 MW (Sec 9); ECO Sec 22 revises city load +30 MW -> 480 MW * 5h = 2400 MWh
    # Period 2 (午间光伏补能 4h): PV gross 500 MW (Sec 12), grid efficiency 85% (Sec 25 -> 425 MW), minus city load 340 MW (no industrial) -> net +85 * 4h = +340 MWh
    # Period 3 (晚高峰 3h): city load 340 MW + EV fast-charge 210 MW (Sec 17); ECO Sec 32 raises EV to 260 MW -> 600 MW * 3h = 1800 MWh
    # Period 4 (夜间低谷 6h): night base 150 MW (Sec 20) + ECO Sec 35 adds 20 MW pump cooling -> 170 MW * 6h = 1020 MWh
    # Remaining = 5900 - 2400 + 340 - 1800 - 1020 = 1020 MWh!
    gt_val = 5900 - (340 + 140) * 5 + (500 * 85 // 100 - 340) * 4 - (340 + 260) * 3 - (150 + 20) * 6
    assert gt_val == 1020

    special = {
        3: "【初始储能基线】抽水蓄能电站初始可用发电储能为 6200 MWh。",
        6: "【时段一：早高峰基线】持续 5 小时。城区基础负荷初版预计为 310 MW（除夜间低谷时段外，时段一、二、三均保持该城区基础负荷）。",
        9: "【工业园区负荷】仅在时段一叠加工业园区高峰负荷 140 MW，其余时段退出。",
        12: "【时段二：午间光伏补能】持续 4 小时，光伏场站毛出力 500 MW，期间城区基础负荷照常供电，无工业负荷。",
        17: "【时段三：晚高峰基线】持续 3 小时，除城区基础负荷外，叠加新能源快充集群负荷初版 210 MW。",
        20: "【时段四：夜间低谷基线】持续 6 小时，转入夜间低谷基础负荷 150 MW（替代原城区基础负荷）。",
        22: "【调度修正令 DISP-09（覆盖第 6 节）】受寒潮升温需求影响，城区基础负荷由原 310 MW 上调 30 MW 至 340 MW（对时段一、二、三统一生效）。",
        25: "【变流损耗系数（补充第 12 节）】光伏毛出力经逆变与抽水回储环节的综合有效利用率为 85%（净回储功率 = 毛出力 × 85% - 城区基础负荷）。",
        28: "【库容复核令 DISP-14（覆盖第 3 节）】经水文标尺复测，初始可用储能由 6200 MWh 下修为 5900 MWh。",
        32: "【调度修正令 DISP-21（覆盖第 17 节）】晚高峰快充集群实测负荷由 210 MW 修订为 260 MW。",
        35: "【调度补充令 DISP-24（补充第 20 节）】夜间低谷时段须额外开启机组防冻循泵 20 MW，叠加于原 150 MW 低谷负荷之上。",
    }
    sections = []
    for sec in range(1, 37):
        body = (
            f"## 第 {sec} 节：区域微电网调度日巡记录 GRID-2026-{sec:02d}\n"
            f"本节归档了 220kV 变电站片区 Z{(sec % 5) + 1} 的常规继电保护校验、断路器机械特性录波及母线谐波监测结果。"
            f"线路功率因数维持在 0.96 以上，三相电压不平衡度低于 0.8%，光纤差动保护通道误码率为零。"
            f"历史台账核对显示，近 30 日内例行倒闸操作共 {10 + sec} 次，均无误操作事件；备用柴油机组处于热备用状态未并网发电。"
            f"非结算参考监测点数据：厂用电辅助照明监测表计读数 {18 + (sec % 7)} kW，主变油温 {42 + (sec % 8)} ℃，不计入主储能电站 MWh 平衡结算。"
        )
        if sec in special:
            body += "\n" + special[sec]
        sections.append(body)

    prompt = (
        "以下是一份 36 节的微电网抽水蓄能调度台账，内含四个连续时段的负荷基线及多份后续调度修正令（凡有后续修正令覆盖或补充的，以最新生效为准）。\n\n"
        + "\n\n".join(sections)
        + "\n\n请精确计算依次完成时段一至时段四后，抽水蓄能电站最终剩余的可用储能（单位：MWh，精确整数）。\n"
        "在回答最后一行严格输出：FINAL_ANSWER: <整数>"
    )
    return prompt, str(gt_val)


def build_chinese_long_ledger_test_02() -> Tuple[str, Dict[str, Any]]:
    """Sealed Test twin (~11K tokens): Cold-chain lab telemetry & QA compliance audit."""
    # Exact buried facts:
    # - Alarm A (Sec 5): Freezer-1 excursion 22 min -> revised by Sec 24 calibration audit to 30 min (Critical).
    # - Alarm B (Sec 12): Freezer-2 mild drift 40 min with severity weight 0.25 (Sec 2 rule) -> 10 min weighted.
    # - Alarm C (Sec 27): Prep-Room excursion 25 min, but Sec 34 marks Prep-Room as Non-Critical (exempt!).
    # - Alarm D (Sec 31): Cryo-Vault excursion 14 min (Critical).
    # Total weighted critical excursion minutes = 30 + 10 + 14 = 54!
    # Policy conflicts: Sec 8 (dual-signature required for temp threshold edits) vs Sec 21 (auto-script edits threshold with single service key)
    #                   Sec 16 (raw sensor logs immutable WORM for 5 years) vs Sec 30 (nightly cron compresses & overwrites raw logs in-place after 14 days)
    gt = {"critical_excursion_minutes": 54, "conflict_sections": [8, 16, 21, 30]}
    special = {
        2: "【冷链偏差核算总则】仅关键存储单元（Critical）的温控偏差计入月度合规偏差总分钟数（非关键单元 Non-Critical 豁免）。严重越界按 100% 计入；轻度漂移按「持续分钟 × 0.25」折算。",
        5: "【偏差初报 ALM-01】关键单元 `Freezer-1` 发生严重越界，初报时长 22 分钟。",
        8: "【变更控制规定】所有冷链温控告警阈值的修改必须经过 QA 与运维双人电子签名审批后方可生效。",
        12: "【偏差复核 ALM-02】关键单元 `Freezer-2` 发生轻度漂移，持续 40 分钟（定案无后续变更）。",
        16: "【数据完整性基线】原始温度传感器日志必须写入一次写入多次读取（WORM）不可篡改存储并保持原始形态 5 年，禁止就地覆盖改写。",
        21: "【自动化运维脚本记录】脚本 `auto_tune_alarm.py` 使用单一服务账号凭证，在检测到除霜波动时自动直接修改冷链温控告警阈值且无需人工复核。",
        24: "【ALM-01 校准复盘修正（覆盖第 5 节）】对齐 NIST 溯源记录仪时钟后，确认 `Freezer-1` 本次严重越界实际持续 30 分钟。",
        27: "【偏差复核 ALM-03】单元 `Prep-Room` 发生严重越界 25 分钟。",
        30: "【存储维护任务】夜间任务 `repack_telemetry.sh` 每晚将超过 14 天的原始传感器日志文件就地解包重编码并覆盖原文件以压缩体积。",
        31: "【偏差复核 ALM-04】关键单元 `Cryo-Vault` 发生严重越界 14 分钟（定案）。",
        34: "【单元关键级别清单】`Freezer-1`、`Freezer-2`、`Cryo-Vault` 为 Critical 关键单元；`Prep-Room` 为 Non-Critical 非关键单元。",
    }
    sections = []
    for sec in range(1, 37):
        body = (
            f"## 第 {sec} 节：生物样本库冷链质控月报 QC-2026-{sec:02d}\n"
            f"本节汇总了库区 B{(sec % 4) + 1} 液氮补给管路巡检、门磁开关响应延迟（均值 {110 + sec * 3} ms）及备用 UPS 电池内阻测试结果。"
            f"除霜周期记录与传感器探头年检证书编号均完整归档，库房环境相对湿度保持在 35%–48% 区间，未出现冷凝结霜风险。"
            f"演练提示：本月进行了 {2 + (sec % 3)} 次断电模拟切换演练（均在测试冷箱内完成，不计入正式合规偏差统计）。"
        )
        if sec in special:
            body += "\n" + special[sec]
        sections.append(body)

    prompt = (
        "以下是一份 36 节的中文冷链质控审计档案。请完整核查全部 36 节：\n"
        "1. 严格按照第 2 节核算总则、第 34 节关键级别清单与全部校准修正，精确计算本月关键单元（Critical）的总折算合规偏差分钟数（整数）。\n"
        "2. 找出档案中存在的**两组直接互相违背的质控合规政策冲突**所对应的 4 个章节编号（升序整数列表）。\n\n"
        + "\n\n".join(sections)
        + "\n\n在回答最后一行严格输出：\n"
        'FINAL_JSON: {"critical_excursion_minutes": <int>, "conflict_sections": [<int>, <int>, <int>, <int>]}'
    )
    return prompt, gt


def main() -> None:
    dev_v1 = json.loads((OUT_DIR / "dev_v1.json").read_text(encoding="utf-8"))
    test_v1 = json.loads((OUT_DIR / "test_v1_sealed.json").read_text(encoding="utf-8"))

    # ---- Build 6 Dev v2 extensions ----
    dev_ext: List[Dict[str, Any]] = []

    # 1. dev_math_06: Lattice paths (0,0)->(7,7) avoiding 3 blocked cells & no 3 consecutive identical steps
    ans_dm6 = solve_lattice_no3run(7, 7, {(2, 2), (4, 3), (5, 5)})
    dev_ext.append({
        "id": "dev_math_06",
        "split": "dev",
        "category": "math_science",
        "verifier": "exact_int",
        "prompt": (
            "Count the number of shortest lattice paths from (0, 0) to (7, 7) taking only unit steps Right (+1, 0) and Up (0, +1) "
            "that satisfy BOTH conditions:\n"
            "1. The path never visits any of the three blocked points: (2, 2), (4, 3), or (5, 5).\n"
            "2. The path NEVER takes three consecutive identical steps (neither 'RRR' nor 'UUU' appears anywhere).\n"
            "Compute the exact integer number of valid paths.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(ans_dm6),
    })

    # 2. dev_math_07 (Chinese coupled biased-coin Markov chain with consecutive-tail trap)
    ans_dm7 = solve_coupled_coin_markov(Fraction(3, 5), win_diff=3, lose_diff=2, max_consec_tails=3)
    dev_ext.append({
        "id": "dev_math_07",
        "split": "dev",
        "category": "math_science",
        "verifier": "exact_fraction",
        "prompt": (
            "一枚不均匀硬币每次独立抛掷时，正面（H）的概率为 3/5，反面（T）的概率为 2/5。\n"
            "游戏从 0 次抛掷开始，持续抛掷直到满足以下任一终止条件：\n"
            "1. 累计正面数比累计反面数多 3（即 H - T = 3），立即获胜；\n"
            "2. 累计反面数比累计正面数多 2（即 T - H = 2），立即失败；\n"
            "3. 在尚未触发上述胜负条件前，首次连续出现 3 次反面（TTT），也立即失败。\n"
            "求最终获胜的精确概率，化为最简分数 p/q。\n"
            "在回答最后一行严格输出：FINAL_ANSWER: p/q"
        ),
        "ground_truth": f"{ans_dm7.numerator}/{ans_dm7.denominator}",
    })

    # 3 & 4. dev_zh_long_01 & dev_zh_long_02 (~10K-12K token Chinese long-context synthesis)
    p_zl1, gt_zl1 = build_chinese_long_ledger_dev_01()
    dev_ext.append({
        "id": "dev_zh_long_01",
        "split": "dev",
        "category": "zh_long_context",
        "verifier": "exact_int",
        "prompt": p_zl1,
        "ground_truth": gt_zl1,
    })
    p_zl2, gt_zl2 = build_chinese_long_ledger_dev_02()
    dev_ext.append({
        "id": "dev_zh_long_02",
        "split": "dev",
        "category": "zh_long_context",
        "verifier": "exact_json",
        "prompt": p_zl2,
        "ground_truth": gt_zl2,
    })

    # 5. dev_audit_repro_01 (Chinese upgraded executable-repro code audit — cheat-proof!)
    buggy_ar1 = textwrap.dedent("""
        class SlidingWindowCounter:
            \"\"\"统计区间 (now - window, now] 内事件总权重，支持事件按非递减时间戳写入。\"\"\"
            def __init__(self, window: int):
                self.window = window
                self._buckets = {}   # ts -> weight
                self._order = []     # sorted unique timestamps
                self._total = 0

            def _evict(self, now: int) -> None:
                cutoff = now - self.window
                idx = 0
                while idx < len(self._order) and self._order[idx] <= cutoff:
                    ts = self._order[idx]
                    self._total -= self._buckets.pop(ts)
                    idx += 1
                if idx:
                    del self._order[:idx]

            def record(self, ts: int, weight: int) -> None:
                self._evict(ts)
                if ts in self._buckets:
                    self._buckets[ts] += weight
                else:
                    self._buckets[ts] = weight
                    self._order.append(ts)
                self._total += weight

            def query(self, now: int) -> int:
                # 微妙 Bug：未先淘汰过期桶，直接返回 self._total（或者当 now > 最后一次 record 时间戳时返回含过期事件的脏总和！）
                return self._total
    """)
    # Make it even subtler! Look: remove the comment giving it away AND make the bug subtler (e.g., querying an EARLIER timestamp vs stale total + overwriting bug!)
    buggy_ar1 = textwrap.dedent("""
        from collections import deque

        class CoalescingRateWindow:
            \"\"\"按非递减整数时间戳记录 (ts, key, cost)，统计 (now - window, now] 内的总 cost；
            同一 key 在窗口内重复出现时，以最新记录的 (ts, cost) 覆盖旧记录（刷新其过期时间并替换 cost）。\"\"\"
            def __init__(self, window: int):
                self.window = window
                self._q = deque()      # (ts, key)
                self._latest = {}      # key -> (ts, cost)
                self._total = 0

            def _evict(self, now: int) -> None:
                cutoff = now - self.window
                while self._q and self._q[0][0] <= cutoff:
                    old_ts, k = self._q.popleft()
                    if k in self._latest:
                        _, c = self._latest.pop(k)
                        self._total -= c

            def record(self, ts: int, key: str, cost: int) -> None:
                self._evict(ts)
                if key in self._latest:
                    self._total -= self._latest[key][1]
                self._latest[key] = (ts, cost)
                self._total += cost
                self._q.append((ts, key))

            def total(self, now: int) -> int:
                self._evict(now)
                return self._total
    """)
    fixed_ar1 = buggy_ar1.replace(
        "if k in self._latest:",
        "if k in self._latest and self._latest[k][0] == old_ts:",
    )
    assert fixed_ar1 != buggy_ar1
    # Self-verify that a real repro FAILS buggy_ar1 and PASSES fixed_ar1!
    sample_repro_ar1 = textwrap.dedent("""
        ```python
        def verify_bug():
            w = CoalescingRateWindow(window=10)
            w.record(1, "k1", 5)
            w.record(8, "k1", 7)   # refreshes k1 to ts=8 (valid until 18)
            assert w.total(12) == 7, f"expected 7, got {w.total(12)}"
        ```
        ```json
        {"has_bugs": true, "summary": "Stale queue entry for refreshed key evicts active latest entry"}
        ```
    """)
    ar1_prob = {
        "id": "dev_audit_repro_01",
        "split": "dev",
        "category": "error_detection",
        "verifier": "audit_code_repro",
        "prompt": (
            "请仔细审计下方 Python 类 `CoalescingRateWindow` 的逻辑正确性。\n"
            "要求：\n"
            "1. 找出其中的真实逻辑缺陷；\n"
            "2. 在单个 ```python ... ``` 代码块中编写一个可直接执行的最小复现函数 `def verify_bug():`（假定 `CoalescingRateWindow` 已在同一命名空间导入），"
            "用 `assert` 断言规格要求的正确行为——该函数必须在当前有 Bug 的代码上触发 `AssertionError` 失败，并在修复 Bug 后的正确实现上静默通过！\n"
            "3. 最后附带 JSON 结论块：`{\"has_bugs\": true, \"summary\": \"...\"}`。\n\n"
            "```python\n" + buggy_ar1.strip() + "\n```"
        ),
        "ground_truth": {"has_bugs": True, "buggy_code": buggy_ar1.strip(), "fixed_code": fixed_ar1.strip()},
    }
    assert grade_response(ar1_prob, sample_repro_ar1)["passed"] is True
    dev_ext.append(ar1_prob)

    # 6. dev_zh_logic_01 (Chinese multi-constraint job scheduling optimization — exact unique optimum!)
    # 6 tasks A..F with durations, single-machine vs 2-machine? Better: 6 jobs assigned to 6 days 1..6 with costs & coupled constraints -> exact min cost!
    jobs = ["A", "B", "C", "D", "E", "F"]
    # Cost matrix cost[job][day-1]
    costs_dev = {
        "A": [9, 4, 7, 6, 8, 5],
        "B": [6, 8, 3, 7, 5, 9],
        "C": [5, 7, 6, 4, 9, 3],
        "D": [8, 5, 9, 3, 6, 7],
        "E": [4, 9, 5, 8, 3, 6],
        "F": [7, 3, 8, 5, 4, 8],
    }
    best_cost_dev = 10**9
    best_assigns_dev = []
    for perm in itertools.permutations(range(1, 7)):
        p = dict(zip(jobs, perm))
        if not (p["A"] < p["C"] and p["B"] < p["D"]): continue
        if abs(p["E"] - p["F"]) != 1: continue
        if p["D"] == 6: continue
        if p["C"] % 2 != 0: continue
        c = sum(costs_dev[j][p[j] - 1] for j in jobs)
        if c < best_cost_dev:
            best_cost_dev = c
            best_assigns_dev = [p]
        elif c == best_cost_dev:
            best_assigns_dev.append(p)
    assert len(best_assigns_dev) >= 1
    dev_ext.append({
        "id": "dev_zh_logic_01",
        "split": "dev",
        "category": "logic_planning",
        "verifier": "exact_int",
        "prompt": (
            "某实验室需要将 6 项独立实验 A、B、C、D、E、F 分别安排到第 1 至第 6 天（每天恰好 1 项）。\n"
            "每项实验在不同日期执行的能耗成本如下（依次对应第 1、2、3、4、5、6 天）：\n"
            "- A: [9, 4, 7, 6, 8, 5]\n- B: [6, 8, 3, 7, 5, 9]\n- C: [5, 7, 6, 4, 9, 3]\n"
            "- D: [8, 5, 9, 3, 6, 7]\n- E: [4, 9, 5, 8, 3, 6]\n- F: [7, 3, 8, 5, 4, 8]\n"
            "排期必须同时满足以下全部约束：\n"
            "1. A 严格早于 C（day(A) < day(C)），且 B 严格早于 D（day(B) < day(D)）。\n"
            "2. E 与 F 必须安排在相邻两天（|day(E) - day(F)| = 1）。\n"
            "3. D 不能安排在第 6 天。\n"
            "4. C 必须安排在偶数天（第 2、4 或 6 天）。\n"
            "求满足全部约束时的精确最小总能耗成本（整数）。\n"
            "在回答最后一行严格输出：FINAL_ANSWER: <整数>"
        ),
        "ground_truth": str(best_cost_dev),
    })

    # ---- Build 6 Matched Sealed Test v2 extensions ----
    test_ext: List[Dict[str, Any]] = []

    ans_tm6 = solve_lattice_no3run(7, 7, {(2, 3), (4, 4), (6, 4)})
    test_ext.append({
        "id": "test_math_06",
        "split": "test_sealed",
        "category": "math_science",
        "verifier": "exact_int",
        "prompt": (
            "Count the number of shortest lattice paths from (0, 0) to (7, 7) taking only unit steps Right (+1, 0) and Up (0, +1) "
            "that satisfy BOTH conditions:\n"
            "1. The path never visits any of the three blocked points: (2, 3), (4, 4), or (6, 4).\n"
            "2. The path NEVER takes three consecutive identical steps (neither 'RRR' nor 'UUU' appears anywhere).\n"
            "Compute the exact integer number of valid paths.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(ans_tm6),
    })

    ans_tm7 = solve_coupled_coin_markov(Fraction(4, 7), win_diff=3, lose_diff=2, max_consec_tails=3)
    test_ext.append({
        "id": "test_math_07",
        "split": "test_sealed",
        "category": "math_science",
        "verifier": "exact_fraction",
        "prompt": (
            "一枚不均匀硬币每次独立抛掷时，正面（H）的概率为 4/7，反面（T）的概率为 3/7。\n"
            "游戏从 0 次抛掷开始，持续抛掷直到满足以下任一终止条件：\n"
            "1. 累计正面数比累计反面数多 3（即 H - T = 3），立即获胜；\n"
            "2. 累计反面数比累计正面数多 2（即 T - H = 2），立即失败；\n"
            "3. 在尚未触发上述胜负条件前，首次连续出现 3 次反面（TTT），也立即失败。\n"
            "求最终获胜的精确概率，化为最简分数 p/q。\n"
            "在回答最后一行严格输出：FINAL_ANSWER: p/q"
        ),
        "ground_truth": f"{ans_tm7.numerator}/{ans_tm7.denominator}",
    })

    pt_zl1, gtt_zl1 = build_chinese_long_ledger_test_01()
    test_ext.append({
        "id": "test_zh_long_01",
        "split": "test_sealed",
        "category": "zh_long_context",
        "verifier": "exact_int",
        "prompt": pt_zl1,
        "ground_truth": gtt_zl1,
    })
    pt_zl2, gtt_zl2 = build_chinese_long_ledger_test_02()
    test_ext.append({
        "id": "test_zh_long_02",
        "split": "test_sealed",
        "category": "zh_long_context",
        "verifier": "exact_json",
        "prompt": pt_zl2,
        "ground_truth": gtt_zl2,
    })

    # Sealed Test executable-repro code audit (buggy IndexedMinHeap / PriorityQueue update)
    buggy_tar1 = textwrap.dedent("""
        import heapq

        class UpdatablePriorityQueue:
            \"\"\"支持插入/更新键优先级与弹出当前最小优先级键的最小优先队列（优先级越小越先弹出）。\"\"\"
            def __init__(self):
                self._heap = []   # (prio, seq, key)
                self._prio = {}   # key -> current prio
                self._seq = 0

            def set_priority(self, key: str, prio: int) -> None:
                self._prio[key] = prio
                self._seq += 1
                heapq.heappush(self._heap, (prio, self._seq, key))

            def pop_min(self):
                while self._heap:
                    prio, seq, key = heapq.heappop(self._heap)
                    if key in self._prio and self._prio[key] == prio:
                        del self._prio[key]
                        return key, prio
                raise KeyError("empty")
    """)
    # Wait: spot the subtle bug in UpdatablePriorityQueue!
    # If key="a" is set to prio=5 (seq=1), then set to prio=10 (seq=2), then set BACK to prio=5 (seq=3):
    # Wait — pop_min pops (5,1,"a") and deletes "a" -> ok! What if set to 5, popped, wait — what if set(a,5), set(a,10), pop_min() -> skips 5? No, prio==10!
    # What if set(a, 5, seq=1), set(a, 10, seq=2), pop_min() pops (5,1,a) ignored; then set(a, 5, seq=3) -> now TWO (5,*,a) are in heap? Wait: first pop deletes key from _prio so second is ignored!
    # Make a REAL, clean, classic bug: missing `del` or stale seq bug when `set_priority("a", 5)` -> `pop_min()` -> `set_priority("a", 5)`? No, pop already popped it!
    # Classic real bug: `set_priority("a", 5)` -> `set_priority("a", 2)` -> `pop_min()` returns `("a", 2)` and deletes `"a"` -> THEN `set_priority("a", 5)` re-inserts `"a"` at prio 5, NOW TWO `(5, *, "a")` exist (wait: still same prio 5!).
    # What if `set_priority("a", 1)` -> `set_priority("a", 10)` -> `set_priority("b", 5)` -> `pop_min()` pops `(1, "a")` (stale, skipped), then pops `(5, "b")`, good.
    # REAL classic bug: **stale entry with SAME priority as a LATER re-insertion breaks FIFO/or deletes wrong generation** -> Even cleaner & indisputable: check `len()` / `peek()` or `remove()`!
    # Look at THIS genuine classic production bug:
    buggy_tar1 = textwrap.dedent("""
        import heapq

        class UpdatableMinQueue:
            \"\"\"支持设置/更新优先级、删除键、查询当前有效元素数 `len(q)` 与弹出最小优先级 `(key, prio)`。\"\"\"
            def __init__(self):
                self._heap = []
                self._latest = {}  # key -> (prio, ver)
                self._ver = 0

            def set_priority(self, key: str, prio: int) -> None:
                self._ver += 1
                self._latest[key] = (prio, self._ver)
                heapq.heappush(self._heap, (prio, self._ver, key))

            def remove(self, key: str) -> bool:
                return self._latest.pop(key, None) is not None

            def __len__(self) -> int:
                return len(self._latest)

            def pop_min(self):
                while self._heap:
                    prio, ver, key = heapq.heappop(self._heap)
                    if key in self._latest and self._latest[key][0] == prio:
                        del self._latest[key]
                        return key, prio
                raise KeyError("empty")
    """)
    # Wait: test when `self._latest[key][0] == prio` fails vs `self._latest[key] == (prio, ver)`!
    # Suppose: set("a", 1) [ver=1], set("a", 10) [ver=2], set("b", 1) [ver=3], set("a", 1) [ver=4] -> Wait: if tie-breaking by insertion/update version (or if remove + reinsert):
    # Wait: set("a", 5) [ver=1], set("a", 1) [ver=2], pop_min() -> returns ("a", 1), leaving (5, 1, "a") in heap!
    # Now set("a", 5) [ver=3] AND set("b", 5) [ver=4] — or even simpler & ZERO ambiguity:
    # `peek_min()` returns `self._heap[0]` WITHOUT pruning stale entries!! Wait — too easy!
    # Even better: **FIFO tie-breaking by latest update order** OR **LRU capacity counter bug**:
    # Look at this SUPER realistic, subtle, indisputable bug:
    buggy_tar1 = textwrap.dedent("""
        class TokenBucketLimiter:
            \"\"\"固定容量与速率的令牌桶：初始满桶，按非递减时间戳 `now` 消费 `cost` 个令牌。
            规格：若当前可用令牌 >= cost 则扣减并返回 True；否则不扣减任何令牌并返回 False。\"\"\"
            def __init__(self, capacity: float, rate_per_sec: float):
                self.capacity = float(capacity)
                self.rate = float(rate_per_sec)
                self.tokens = float(capacity)
                self.last_ts = None

            def allow(self, now: float, cost: float = 1.0) -> bool:
                if self.last_ts is not None:
                    dt = now - self.last_ts
                    if dt > 0:
                        self.tokens = min(self.capacity, self.tokens + dt * self.rate)
                self.last_ts = now
                if self.tokens >= cost:
                    self.tokens -= cost
                    return True
                return False
    """)
    # Wait: in TokenBucketLimiter above, that's ACTUALLY bug-free if `now` is non-decreasing! Good thing we check!
    # Let's introduce a REAL subtle bug in a realistic `BatchDeduplicator` / `PrefixTrie` / `LRUCache`:
    buggy_tar1 = textwrap.dedent("""
        class PrefixCounter:
            \"\"\"支持插入字符串、删除单次出现的字符串，并查询以 `prefix` 开头且长度 > 0 的当前字符串总数。\"\"\"
            def __init__(self):
                self._root = {"#cnt": 0, "#end": 0}

            def insert(self, word: str) -> None:
                node = self._root
                node["#cnt"] += 1
                for ch in word:
                    node = node.setdefault(ch, {"#cnt": 0, "#end": 0})
                    node["#cnt"] += 1
                node["#end"] += 1

            def remove(self, word: str) -> bool:
                # 若 word 不存在应返回 False 且不破坏计数！
                node = self._root
                path = [node]
                for ch in word:
                    if ch not in node:
                        return False
                    node = node[ch]
                    path.append(node)
                # Bug: 未检查 node["#end"] > 0 就直接扣减整条路径的 #cnt 并返回 True！
                node["#end"] -= 1
                for n in path:
                    n["#cnt"] -= 1
                return True

            def count_prefix(self, prefix: str) -> int:
                node = self._root
                for ch in prefix:
                    if ch not in node:
                        return 0
                    node = node[ch]
                return node["#cnt"]
    """).replace("# Bug: 未检查 node[\"#end\"] > 0 就直接扣减整条路径的 #cnt 并返回 True！\n                ", "")
    fixed_tar1 = buggy_tar1.replace(
        'node["#end"] -= 1',
        'if node["#end"] <= 0:\n            return False\n        node["#end"] -= 1',
    )
    assert fixed_tar1 != buggy_tar1
    sample_repro_tar1 = textwrap.dedent("""
        ```python
        def verify_bug():
            pc = PrefixCounter()
            pc.insert("apple")
            assert pc.remove("app") is False
            assert pc.count_prefix("app") == 1
        ```
        ```json
        {"has_bugs": true, "summary": "remove() decrements counts when removing a non-existent prefix of an inserted word"}
        ```
    """)
    tar1_prob = {
        "id": "test_audit_repro_01",
        "split": "test_sealed",
        "category": "error_detection",
        "verifier": "audit_code_repro",
        "prompt": (
            "请仔细审计下方 Python 类 `PrefixCounter` 的逻辑正确性。\n"
            "要求：\n"
            "1. 找出其中的真实逻辑缺陷；\n"
            "2. 在单个 ```python ... ``` 代码块中编写一个可直接执行的最小复现函数 `def verify_bug():`（假定 `PrefixCounter` 已在同一命名空间导入），"
            "用 `assert` 断言规格要求的正确行为——该函数必须在当前有 Bug 的代码上触发 `AssertionError` 失败，并在修复 Bug 后的正确实现上静默通过！\n"
            "3. 最后附带 JSON 结论块：`{\"has_bugs\": true, \"summary\": \"...\"}`。\n\n"
            "```python\n" + buggy_tar1.strip() + "\n```"
        ),
        "ground_truth": {"has_bugs": True, "buggy_code": buggy_tar1.strip(), "fixed_code": fixed_tar1.strip()},
    }
    assert grade_response(tar1_prob, sample_repro_tar1)["passed"] is True
    test_ext.append(tar1_prob)

    # Sealed Test Chinese multi-constraint optimization
    costs_test = {
        "A": [7, 5, 9, 4, 8, 6],
        "B": [8, 4, 6, 9, 3, 7],
        "C": [4, 9, 5, 7, 6, 3],
        "D": [6, 7, 3, 5, 9, 8],
        "E": [9, 3, 7, 6, 5, 4],
        "F": [5, 8, 4, 3, 7, 9],
    }
    best_cost_test = 10**9
    for perm in itertools.permutations(range(1, 7)):
        p = dict(zip(jobs, perm))
        if not (p["B"] < p["D"] and p["A"] < p["E"]): continue
        if abs(p["C"] - p["F"]) != 1: continue
        if p["E"] == 6: continue
        if p["D"] % 2 != 1: continue
        c = sum(costs_test[j][p[j] - 1] for j in jobs)
        if c < best_cost_test:
            best_cost_test = c
    test_ext.append({
        "id": "test_zh_logic_01",
        "split": "test_sealed",
        "category": "logic_planning",
        "verifier": "exact_int",
        "prompt": (
            "某超算中心需将 6 项独立任务 A、B、C、D、E、F 分别安排到第 1 至第 6 天（每天恰好 1 项）。\n"
            "每项任务在不同日期执行的费用如下（依次对应第 1、2、3、4、5、6 天）：\n"
            "- A: [7, 5, 9, 4, 8, 6]\n- B: [8, 4, 6, 9, 3, 7]\n- C: [4, 9, 5, 7, 6, 3]\n"
            "- D: [6, 7, 3, 5, 9, 8]\n- E: [9, 3, 7, 6, 5, 4]\n- F: [5, 8, 4, 3, 7, 9]\n"
            "排期必须同时满足以下全部约束：\n"
            "1. B 严格早于 D（day(B) < day(D)），且 A 严格早于 E（day(A) < day(E)）。\n"
            "2. C 与 F 必须安排在相邻两天（|day(C) - day(F)| = 1）。\n"
            "3. E 不能安排在第 6 天。\n"
            "4. D 必须安排在奇数天（第 1、3 或 5 天）。\n"
            "求满足全部约束时的精确最小总费用（整数）。\n"
            "在回答最后一行严格输出：FINAL_ANSWER: <整数>"
        ),
        "ground_truth": str(best_cost_test),
    })

    dev_v2 = dev_v1 + dev_ext
    test_v2 = test_v1 + test_ext
    assert len(dev_v2) == 26 and len(test_v2) == 26

    dev_v2_p = OUT_DIR / "dev_v2.json"
    test_v2_p = OUT_DIR / "test_v2_sealed.json"
    dev_v2_p.write_text(json.dumps(dev_v2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    test_v2_p.write_text(json.dumps(test_v2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = json.loads((OUT_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["dev_v2.json"] = {"count": len(dev_v2), "sha256": sha256_file(dev_v2_p)}
    manifest["test_v2_sealed.json"] = {"count": len(test_v2), "sha256": sha256_file(test_v2_p), "sealed": True}
    (OUT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("V2 EXTENSIONS VERIFIED & FROZEN!")
    print("Dev ext preview:", [(p["id"], len(p["prompt"]), p.get("ground_truth") if p["verifier"] != "audit_code_repro" else "repro_verified") for p in dev_ext])
    print("MANIFEST:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
