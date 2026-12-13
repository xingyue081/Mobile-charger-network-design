"""夜里按既定规则续跑。同一时间只启动一个求解。

保持不变：rho=1.5，c^f=160，枢纽开设成本 180，gamma=0.001，间隙 1%。
每枢纽上界 100 只用来判断解有没有自己停住，顶到上界不算成功。
北京时间 2026-11-21 07:00 之后不再新开求解。
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo("Asia/Shanghai")
except Exception:
    TZ = timezone(timedelta(hours=8))

ROOT = Path("/home/tangry/Mobile-charger-network-design")
CENTRAL = ROOT / "charge_centrally_solver11.16_ampl"
FIXED = ROOT / "fixed_only_solver_ampl"
OUT = CENTRAL / "outputs"
PYTHON = "/usr/bin/python3.10"
DEADLINE = datetime(2026, 11, 21, 7, 0, tzinfo=TZ)
INFLIGHT_PID = 271522
INFLIGHT_FIXED = FIXED / "outputs" / "futian_rho1.5_b2_cf160_gap01.json"
INFLIGHT_CENTRAL = OUT / "futian_rho1.5_b2_cf160_cm130_hub180_Mm100_gap01.json"
SUMMARY = OUT / "overnight_plan.jsonl"
LOG = OUT / "overnight_plan.log"
CONCLUSION = OUT / "overnight_conclusion.txt"
LADDER = [130, 150, 170, 190, 220, 260]
B_LEVELS = [2.0, 4.0, 8.0]
TAU = 190.0
KAPPA = 160.0
FLEET_UB = 100.0
MAX_NEW_CENTRAL = 18

runs = {}
baselines = {}
notes = []
new_central_runs = 0
conclusion = "尚未结束"


def now():
    return datetime.now(TZ)


def past_deadline():
    return now() >= DEADLINE


def log(message):
    line = f"{now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def record(row):
    with SUMMARY.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def other_driver():
    me = os.getpid()
    proc_root = Path("/proc")
    for proc in proc_root.iterdir():
        if not proc.name.isdigit() or int(proc.name) == me:
            continue
        try:
            command = (proc / "cmdline").read_bytes()
        except OSError:
            continue
        if b"overnight_driver.py" in command:
            return int(proc.name)
    return None


def inflight_alive():
    """按求解命令本身识别，不看外壳进程。外壳命令太长，/proc 里会把输出文件名截掉。"""
    markers = (
        b"futian_rho1.5_b2_cf160_gap01.json",
        b"futian_rho1.5_b2_cf160_cm130_hub180_Mm100_gap01.json",
    )
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            command = (proc / "cmdline").read_bytes()
        except OSError:
            continue
        if b"python" not in command:
            continue
        if any(marker in command for marker in markers):
            return True
    return False


def wait_inflight():
    log("等待正在运行的 b=2 求解")
    idle_since = None
    while True:
        running = inflight_alive()
        both_done = INFLIGHT_FIXED.is_file() and INFLIGHT_CENTRAL.is_file()
        if running:
            idle_since = None
            time.sleep(30)
            continue
        if both_done:
            log("b=2 的只装固定桩和带移动桩结果都已写出")
            return
        if idle_since is None:
            idle_since = time.time()
        if time.time() - idle_since < 20:
            time.sleep(5)
            continue
        log("b=2 的进程已不在。已写出的结果直接读取，缺的再补跑")
        return


def price_tag(value):
    return str(int(value)) if float(value) == int(value) else str(value)


def central_path(penalty, mobile_cost):
    if penalty == 2 and mobile_cost == 130:
        return INFLIGHT_CENTRAL
    name = f"overnight_b{price_tag(penalty)}_cm{price_tag(mobile_cost)}_hub180_g0.001_Mm100.json"
    return OUT / name


def fixed_path(penalty):
    if penalty == 2:
        return INFLIGHT_FIXED
    return FIXED / "outputs" / f"overnight_b{price_tag(penalty)}_cf160.json"


def run_command(command, cwd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT
        )
    return completed.returncode


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score_central(result, fixed_objective):
    decision = result.get("decision") or {}
    nfix = result.get("fixed_chargers")
    nmob = result.get("mobile_chargers")
    if nfix is None and decision.get("n"):
        nfix = sum(int(value) for value in decision["n"].values())
    if nmob is None and decision.get("m") is not None:
        nmob = sum(int(value) for value in decision["m"].values())
    parameters = result.get("parameters") or {}
    fleet_ub = float(parameters.get("mobile_fleet_ub", FLEET_UB))
    opened, at_cap = [], []
    for hub, count in (decision.get("m") or {}).items():
        if int(count) > 0:
            opened.append(int(hub))
        if int(count) >= fleet_ub - 1e-6:
            at_cap.append(int(hub))
    objective = result.get("objective")
    if fixed_objective in (None, 0) or objective is None:
        lift = None
    else:
        lift = (float(objective) - float(fixed_objective)) / abs(float(fixed_objective))
    cap_fixed = 0 if nfix is None else int(nfix) * TAU
    cap_mobile = 0 if nmob is None else int(nmob) * KAPPA
    total = cap_fixed + cap_mobile
    share = None if total == 0 else cap_mobile / total
    dominant = (
        nfix is not None
        and nmob is not None
        and share is not None
        and share <= 0.20
        and int(nmob) * 3 <= int(nfix)
    )
    interior = nmob is not None and int(nmob) > 0 and not at_cap
    gap = result.get("mip_gap")
    reached = result.get("stop_reason") == "原问题相对间隙已达到要求" or (
        gap is not None and float(gap) <= 0.0105 and objective is not None
    )
    if nfix is None or nmob is None or objective is None or not reached:
        kind = "failed"
    elif int(nmob) == 0:
        kind = "zero"
    elif interior and dominant and lift is not None and lift >= 0.04:
        kind = "success"
    elif interior and dominant:
        kind = "short_interior"
    else:
        kind = "too_many"
    return {
        "objective": None if objective is None else float(objective),
        "bound": result.get("bound"),
        "mip_gap": gap,
        "iterations": result.get("iterations"),
        "stop_reason": result.get("stop_reason"),
        "fixed_chargers": None if nfix is None else int(nfix),
        "mobile_chargers": None if nmob is None else int(nmob),
        "mobile_capacity_share": share,
        "lift_vs_fixed_only": lift,
        "fixed_dominant": dominant,
        "open_hubs": opened,
        "hubs_at_fleet_cap": at_cap,
        "kind": kind,
        "parameters": parameters,
    }


def score_fixed(result, penalty):
    decision = result.get("decision") or {}
    counts = decision.get("n")
    nfix = None if counts is None else int(sum(counts))
    return {
        "status": result.get("status"),
        "reason": result.get("reason"),
        "objective": result.get("objective"),
        "bound": result.get("bound"),
        "mip_gap": result.get("mip_gap"),
        "iterations": result.get("iterations"),
        "fixed_chargers": nfix,
        "usable": (
            result.get("status") == "CONVERGED"
            and result.get("objective") is not None
            and abs(float((result.get("parameters") or {}).get("shortage_penalty", -1)) - float(penalty)) < 1e-6
        ),
    }


def ensure_fixed(penalty):
    if penalty in baselines:
        return True
    path = fixed_path(penalty)
    log_path = path.with_suffix(".log")
    command = [
        PYTHON, "-u", "main.py", "--solve",
        "--rho", "1.5",
        "--shortage-penalty", price_tag(penalty),
        "--fixed-cost", "160",
        "--master-mip-gap", "0.01",
        "--max-iterations", "100000",
        "--output", str(path),
    ]
    for attempt in (1, 2):
        if path.is_file() and attempt == 1:
            try:
                scored = score_fixed(load_json(path), penalty)
            except (OSError, json.JSONDecodeError) as exc:
                log(f"b={price_tag(penalty)} 的只装固定桩结果读不了：{exc}")
                scored = {"usable": False}
        else:
            if past_deadline():
                log("已到 7:00，不再新开只装固定桩")
                return False
            log(f"开始只装固定桩 b={price_tag(penalty)}，第 {attempt} 次")
            code = run_command(command, FIXED, log_path)
            try:
                scored = score_fixed(load_json(path), penalty) if path.is_file() else {"usable": False}
            except (OSError, json.JSONDecodeError) as exc:
                log(f"只装固定桩结果读不了：{exc}")
                scored = {"usable": False}
            scored["returncode"] = code
        record({"role": "fixed", "b": penalty, "attempt": attempt, **scored})
        if scored.get("usable"):
            baselines[penalty] = float(scored["objective"])
            log(
                f"只装固定桩 b={price_tag(penalty)} 利润 {baselines[penalty]:.2f}，"
                f"固定桩 {scored['fixed_chargers']}"
            )
            return True
        log(f"只装固定桩 b={price_tag(penalty)} 第 {attempt} 次不可用")
        if path.is_file():
            path.rename(path.with_name(path.stem + f".failed{attempt}.json"))
    return False


def run_central(penalty, mobile_cost):
    global new_central_runs
    key = (float(penalty), int(mobile_cost))
    if key in runs:
        return runs[key]
    path = central_path(penalty, mobile_cost)
    log_path = path.with_suffix(".log")
    command = [
        PYTHON, "-u", "main.py",
        "--instance", "futian",
        "--rho", "1.5",
        "--shortage-penalty", price_tag(penalty),
        "--fixed-cost", "160",
        "--mobile-cost", price_tag(mobile_cost),
        "--gamma", "0.001",
        "--hub-open-cost", "180",
        "--optimality-gap", "0.01",
        "--master-time-limit", "1000000000000",
        "--max-total-seconds", "1000000000000",
        "--max-iterations", "100000",
        "--mobile-fleet-ub", "100",
        "--output", str(path),
    ]
    for attempt in (1, 2):
        if path.is_file() and attempt == 1 and path == INFLIGHT_CENTRAL:
            code = 0
        else:
            if new_central_runs >= MAX_NEW_CENTRAL:
                log("新开的带移动桩求解已达上限，停止")
                return None
            if past_deadline():
                log("已到 7:00，不再新开带移动桩求解")
                return None
            log(f"开始带移动桩 b={price_tag(penalty)} c^m={mobile_cost}，第 {attempt} 次")
            new_central_runs += 1
            code = run_command(command, CENTRAL, log_path)
        try:
            result = load_json(path) if path.is_file() else None
            scored = score_central(result, baselines.get(float(penalty))) if result else {"kind": "failed"}
            if result is not None and scored.get("kind") != "failed":
                parameters = result.get("parameters") or {}
                got_b = parameters.get("shortage_penalty")
                got_cost = parameters.get("mobile_unit_cost")
                if got_b is None or abs(float(got_b) - float(penalty)) > 1e-6:
                    scored["kind"] = "failed"
                if got_cost is None or abs(float(got_cost) - float(mobile_cost)) > 1e-6:
                    scored["kind"] = "failed"
        except (OSError, json.JSONDecodeError) as exc:
            log(f"带移动桩结果读不了：{exc}")
            scored = {"kind": "failed"}
        scored.update({
            "role": "central",
            "b": penalty,
            "mobile_cost": mobile_cost,
            "attempt": attempt,
            "returncode": code,
            "output": str(path),
        })
        record(scored)
        if scored.get("kind") != "failed":
            runs[key] = scored
            lift = scored["lift_vs_fixed_only"]
            lift_text = "不可比" if lift is None else f"{lift * 100:.2f}%"
            log(
                f"b={price_tag(penalty)} c^m={mobile_cost}：{scored['kind']}，"
                f"利润 {scored['objective']:.2f}，固定桩 {scored['fixed_chargers']}，"
                f"移动桩 {scored['mobile_chargers']}，优势 {lift_text}，"
                f"顶到上界的枢纽 {scored['hubs_at_fleet_cap'] or '无'}"
            )
            return scored
        log(f"b={price_tag(penalty)} c^m={mobile_cost} 第 {attempt} 次不可用")
        if path.is_file() and path != INFLIGHT_CENTRAL:
            path.rename(path.with_name(path.stem + f".failed{attempt}.json"))
    return None


def nearest_positive_below(penalty, mobile_cost):
    candidates = [
        cost for (b_value, cost), row in runs.items()
        if b_value == float(penalty) and cost < mobile_cost and (row.get("mobile_chargers") or 0) > 0
    ]
    return max(candidates) if candidates else None


def next_above(mobile_cost):
    higher = [price for price in LADDER if price > mobile_cost]
    return higher[0] if higher else None


def next_below(mobile_cost):
    lower = [price for price in LADDER if price < mobile_cost]
    return lower[-1] if lower else None


def describe(row):
    lift = row.get("lift_vs_fixed_only")
    lift_text = "不可比" if lift is None else f"{lift * 100:.2f}%"
    share = row.get("mobile_capacity_share")
    share_text = "无" if share is None else f"{share * 100:.1f}%"
    return (
        f"b={price_tag(row['b'])} c^m={row['mobile_cost']} {row['kind']} "
        f"利润 {row.get('objective')} 固定桩 {row.get('fixed_chargers')} "
        f"移动桩 {row.get('mobile_chargers')} 容量占比 {share_text} "
        f"优势 {lift_text} 开枢纽 {row.get('open_hubs')} "
        f"顶到上界 {row.get('hubs_at_fleet_cap')}"
    )


def neighborhood(penalty, mobile_cost):
    for price in (mobile_cost - 10, mobile_cost + 10):
        if price <= 0:
            continue
        if past_deadline():
            notes.append(f"已到 7:00，跳过邻点 c^m={price}")
            continue
        row = run_central(penalty, price)
        if row is None:
            notes.append(f"邻点 c^m={price} 没有跑完")
        else:
            notes.append("邻点 " + describe(row))


def write_conclusion():
    lines = [
        f"结束时间 {now():%Y-%m-%d %H:%M:%S}",
        conclusion,
        "",
        "只装固定桩：",
    ]
    for penalty, objective in sorted(baselines.items()):
        lines.append(f"  b={price_tag(penalty)} 利润 {objective:.2f}")
    lines.append("")
    lines.append("带移动桩：")
    for (_, _), row in sorted(runs.items()):
        lines.append("  " + describe(row))
    if notes:
        lines.extend(["", "备注："])
        lines.extend(f"  {note}" for note in notes)
    CONCLUSION.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("结论已写入 " + str(CONCLUSION))


def search():
    global conclusion
    wait_inflight()
    if not ensure_fixed(2.0):
        conclusion = "b=2 的只装固定桩没有可用结果，停止"
        return
    penalty_index = 0
    mobile_cost = 130
    while penalty_index < len(B_LEVELS):
        penalty = B_LEVELS[penalty_index]
        if penalty not in baselines and not ensure_fixed(penalty):
            conclusion = f"b={price_tag(penalty)} 的只装固定桩没有可用结果，停止"
            return
        steps = 0
        while steps < 12:
            steps += 1
            row = run_central(penalty, mobile_cost)
            if row is None:
                conclusion = "求解没有完成或已到停止时间"
                return
            kind = row["kind"]
            if kind == "success":
                notes.append("成功点 " + describe(row))
                neighborhood(penalty, mobile_cost)
                conclusion = (
                    f"找到可写入论文的点：b={price_tag(penalty)}，c^m={mobile_cost}。"
                    "邻点只作对照，不再继续搜索。"
                )
                return
            if kind == "too_many":
                higher = next_above(mobile_cost)
                if higher is None:
                    conclusion = "c^m 提到 260 仍然买得过多，停止"
                    return
                notes.append(f"c^m={mobile_cost} 移动桩过多，下一步提到 {higher}")
                mobile_cost = higher
                continue
            if kind == "short_interior":
                if penalty >= 8:
                    conclusion = "b=8 仍是内部解，但利润优势不到 4%，停止"
                    return
                notes.append(f"c^m={mobile_cost} 是内部解但优势不足，下一步把 b 提到下一档")
                break
            if kind == "zero":
                below = nearest_positive_below(penalty, mobile_cost)
                if below is not None and mobile_cost - below > 10:
                    middle = int(round((below + mobile_cost) / 20.0) * 10)
                    if middle not in (below, mobile_cost) and (float(penalty), middle) not in runs:
                        notes.append(
                            f"c^m={mobile_cost} 一台不买，在 {below} 和 {mobile_cost} 之间试 {middle}"
                        )
                        mobile_cost = middle
                        continue
                if below is None:
                    lower = next_below(mobile_cost)
                    if lower is None:
                        conclusion = "c^m=130 已经一台移动桩都不买，停止"
                        return
                    notes.append(f"c^m={mobile_cost} 一台不买，下一步降到 {lower}")
                    mobile_cost = lower
                    continue
                notes.append(f"价格间隔已到 10，下一档 b 从刚买不到的 c^m={mobile_cost} 开始")
                break
            conclusion = f"无法归类的结果：{kind}"
            return
        else:
            conclusion = "同一档 b 的调整次数过多，停止"
            return
        penalty_index += 1
        if penalty_index >= len(B_LEVELS):
            conclusion = "b 的三档都已走完，停止"
            return


def main():
    existing = other_driver()
    if existing is not None:
        log(f"已有夜间脚本在运行，进程 {existing}，本次退出")
        return
    LOG.write_text("", encoding="utf-8")
    log("夜间方案开始。rho=1.5，c^f=160，枢纽成本 180，gamma=0.001，上界 100")
    try:
        search()
    finally:
        write_conclusion()
        log(conclusion)


if __name__ == "__main__":
    main()
