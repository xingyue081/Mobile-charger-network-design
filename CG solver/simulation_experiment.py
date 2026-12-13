"""Charge-centrally 模拟实验：全量 pattern 与割平面，分区数 5 和 10。

设定写在仓库根目录的 simulation_experiment.md。每个分区数、每个种子先跑全量模型，
再跑割平面。5 与 10 都以相对间隙 1e-4 为停机条件。
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from ampl_gurobi import new_session, num, solve, var_values
from main import run_cutting_plane_algorithm
from oracle import SOCPSession

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "simulation_experiment"

ZONE_COUNTS = (5, 10)
SEEDS = (0, 1, 2, 3, 4)
HUBS = 3
SAMPLES_PER_TYPE = 40
DATE_TYPES = 3
MEAN = 1000.0
CV = 0.30
CORRELATION = 0.30
EPSILON = 0.25 * MEAN
SIDE_M = 10_000.0
RADIUS = {5: 4.29, 10: 5.21, 15: 5.91, 20: 6.51}
Q_L = (83 / 122, 28 / 122, 11 / 122)
GAP = 1e-4
# 5 和 10 要证明到 1e-4。单次主问题给足时间，避免把证明最优截成时限。
MASTER_TIME_LIMIT = 7200.0
# 15 个区两边共用这一墙钟。全量模型在支撑函数阶段到点即停。
WALL_SECONDS = 3600.0
TIMED_ZONES = {15, 20}
MATCH_TOL = 1e-3

BUSINESS = {
    "rho": 2.0,
    "b": 0.0,
    "tau": 170.0,
    "kappa": 220.0,
    "c_f": 145.0,
    "c_m": 205.0,
    "hub_cost": 180.0,
    "gamma": 0.001,
    "fleet_ub": 50.0,
    "n_bar": 104.0,
}

CG_LIMITS = {
    "master_mip_gap": GAP,
    "optimality_tol": 1e-9,
    "master_time_limit": MASTER_TIME_LIMIT,
    "max_iterations": 300,
    "max_total_seconds": None,
    "optimality_gap": GAP,
    "cut_tolerance": 0.0,
    "separation_mip_gap": None,
    "separation_workers": 1,
    "cut_cap": 10**9,
    "samples_per_iteration": 10**9,
    "allow_cuts_on_timelimit": True,
    "adaptive_gap": False,
}


def generate_instance(zones: int, seed: int) -> dict:
    """按 simulation_experiment.md 抽一份实例。椭球外或负需求重抽。"""
    rng = np.random.default_rng(seed)
    sigma = CV * MEAN
    cov = (sigma ** 2) * (
        (1.0 - CORRELATION) * np.eye(zones) + CORRELATION * np.ones((zones, zones))
    )
    chol = np.linalg.cholesky(cov)
    radius = RADIUS[zones]
    mean = np.full(zones, MEAN)

    def one_sample() -> np.ndarray:
        for _ in range(100_000):
            demand = mean + chol @ rng.standard_normal(zones)
            if np.any(demand < 0):
                continue
            white = np.linalg.solve(chol, demand - mean)
            if float(white @ white) <= radius ** 2 + 1e-8:
                return demand
        raise RuntimeError(f"种子 {seed}、{zones} 区在 100000 次内没有抽到椭球内的需求")

    samples = {
        date_type: [one_sample() for _ in range(SAMPLES_PER_TYPE)]
        for date_type in range(DATE_TYPES)
    }
    zone_xy = rng.uniform(0.0, SIDE_M, size=(zones, 2))
    hub_xy = rng.uniform(0.0, SIDE_M, size=(HUBS, 2))
    distance = np.linalg.norm(zone_xy[:, None, :] - hub_xy[None, :, :], axis=2)
    return {
        "name": f"z{zones}_s{seed}",
        "zones": zones,
        "seed": seed,
        "zone_ids": tuple(range(zones)),
        "hub_ids": tuple(range(HUBS)),
        "date_names": ("workday", "weekend", "holiday"),
        "I_num": zones,
        "J_num": HUBS,
        "S_num": DATE_TYPES,
        "samples": samples,
        "q_l": list(Q_L),
        "epsilon_l": [EPSILON] * DATE_TYPES,
        "mu": mean,
        "Sigma_inv": np.linalg.inv(cov),
        "r": float(radius),
        "f": [BUSINESS["hub_cost"]] * HUBS,
        "c_m": BUSINESS["c_m"],
        "c_f": BUSINESS["c_f"],
        "rho": BUSINESS["rho"],
        "b": BUSINESS["b"],
        "tau": BUSINESS["tau"],
        "kappa": BUSINESS["kappa"],
        "M_m": [BUSINESS["fleet_ub"]] * HUBS,
        "n_bar": [BUSINESS["n_bar"]] * zones,
        "M_z": np.full((zones, HUBS), BUSINESS["fleet_ub"]),
        "t_ij": 2.0 * BUSINESS["gamma"] * distance,
        "h_val": {},
    }


def fill_all_patterns(model_data: dict, time_limit: float | None = None):
    """每个样本的全部 2^|I| 个 pattern 都算支撑函数。到时限就停，模型视为未建成。"""
    data = deepcopy(model_data)
    data["h_val"] = {}
    zones = data["I_num"]
    patterns = list(product((0, 1), repeat=zones))
    active = {}
    started = perf_counter()
    samples_done = 0
    h_done = 0
    sample_total = sum(len(data["samples"][date_type]) for date_type in range(data["S_num"]))
    h_total = sample_total * len(patterns)
    stopped = False
    for date_type in range(data["S_num"]):
        epsilon = data["epsilon_l"][date_type]
        for sample_index, demand in enumerate(data["samples"][date_type]):
            if time_limit is not None and perf_counter() - started >= time_limit:
                stopped = True
                break
            lower = np.maximum(0.0, np.asarray(demand, dtype=float) - epsilon)
            upper = np.asarray(demand, dtype=float) + epsilon
            active[date_type, sample_index] = patterns
            support = SOCPSession(
                zones, lower, upper, data["mu"], data["Sigma_inv"],
                data["r"], data["rho"], data["b"],
            )
            for pattern in patterns:
                if time_limit is not None and perf_counter() - started >= time_limit:
                    stopped = True
                    break
                data["h_val"][date_type, sample_index, pattern] = support.solve(pattern)
                h_done += 1
                if h_done % 2000 == 0:
                    print(
                        f"  支撑函数 {h_done}/{h_total}，已用 {perf_counter() - started:.1f} 秒",
                        flush=True,
                    )
            if stopped:
                break
            samples_done += 1
            if samples_done % 10 == 0 or samples_done == sample_total:
                print(
                    f"  支撑函数 {samples_done}/{sample_total} 个样本，已用 {perf_counter() - started:.1f} 秒",
                    flush=True,
                )
        if stopped:
            break
    elapsed = perf_counter() - started
    print(
        f"  支撑函数 {h_done}/{h_total}，用时 {elapsed:.1f} 秒"
        + ("，到时限停止" if stopped else "，已全部算完"),
        flush=True,
    )
    return data, active, elapsed, len(patterns), not stopped, h_done, h_total


def solve_dense(data: dict, active: dict) -> dict:
    """一次放入全部分段。相对间隙 1e-4，时限内未证明最优也返回当时的界。"""
    zones = range(data["I_num"])
    hubs = range(data["J_num"])
    dates = range(data["S_num"])
    samples = "{ " + ", ".join(
        f"({date_type},{sample_index})" for date_type, sample_index in active
    ) + " }"
    cuts = []
    cut_id = 0
    for (date_type, sample_index), patterns in active.items():
        for pattern in patterns:
            revenue = []
            for i in zones:
                coef = (float(data["rho"]) + float(data["b"])) * float(pattern[i])
                if coef == 0.0:
                    continue
                revenue.append(f"({num(coef * float(data['tau']))})*nfix[{i}]")
                for j in hubs:
                    revenue.append(
                        f"({num(coef * float(data['kappa']))})*z[{i},{j},{date_type}]"
                    )
            revenue_text = " + ".join(revenue) if revenue else "0"
            transport = f"sum {{i in I, j in J}} t[i,j] * z[i,j,{date_type}]"
            h_value = data["h_val"][date_type, sample_index, pattern]
            cuts.append(
                f"s.t. cut{cut_id}: eta[{date_type},{sample_index}] <= "
                f"-({transport}) + {revenue_text} - ({num(h_value)});"
            )
            cut_id += 1
    model = f"""
        set I := 0..{data['I_num'] - 1};
        set J := 0..{data['J_num'] - 1};
        set S := 0..{data['S_num'] - 1};
        set SAMP dimen 2 := {samples};
        param f {{J}};
        param c_m;
        param c_f;
        param q {{S}};
        param Nl {{S}};
        param nbar {{I}};
        param Mm {{J}};
        param Mz {{I, J}};
        param t {{I, J}};
        var x {{J}} binary;
        var y {{I, J}} binary;
        var m {{J}} integer >= 0;
        var nfix {{I}} integer >= 0;
        var z {{I, J, S}} integer >= 0;
        var eta {{SAMP}};
        maximize obj:
            - sum {{j in J}} f[j] * x[j]
            - c_m * sum {{j in J}} m[j]
            - c_f * sum {{i in I}} nfix[i]
            + sum {{(l, n) in SAMP}} (q[l] / Nl[l]) * eta[l, n];
        s.t. fleet {{j in J, l in S}}: sum {{i in I}} z[i, j, l] <= m[j];
        s.t. open {{j in J}}: m[j] <= Mm[j] * x[j];
        s.t. assign {{i in I}}: sum {{j in J}} y[i, j] <= 1;
        s.t. ncap {{i in I}}: nfix[i] <= nbar[i];
        s.t. link {{i in I, j in J}}: y[i, j] <= x[j];
        s.t. deploy {{i in I, j in J, l in S}}: z[i, j, l] <= Mz[i, j] * y[i, j];
    """ + "\n".join(cuts) + """
        suffix bestbound OUT;
        suffix relmipgap OUT;
    """
    started = perf_counter()
    ampl = new_session()
    ampl.eval(model)
    ampl.param["f"] = {j: float(data["f"][j]) for j in hubs}
    ampl.param["c_m"] = float(data["c_m"])
    ampl.param["c_f"] = float(data["c_f"])
    ampl.param["q"] = {l: float(data["q_l"][l]) for l in dates}
    ampl.param["Nl"] = {l: float(len(data["samples"][l])) for l in dates}
    ampl.param["nbar"] = {i: float(data["n_bar"][i]) for i in zones}
    ampl.param["Mm"] = {j: float(data["M_m"][j]) for j in hubs}
    ampl.param["Mz"] = {(i, j): float(data["M_z"][i, j]) for i in zones for j in hubs}
    ampl.param["t"] = {(i, j): float(data["t_ij"][i, j]) for i in zones for j in hubs}
    solved = solve(
        ampl,
        mip_gap=GAP,
        optimality_tol=1e-9,
        time_limit=MASTER_TIME_LIMIT,
    )
    plan = None
    if solved["has_solution"]:
        plan = {
            "m": [int(round(value)) for value in var_values(ampl, "m").values()],
            "n": [int(round(value)) for value in var_values(ampl, "nfix").values()],
        }
    return {
        "method": "full_pattern",
        "status_name": solved["status_name"],
        "objective": solved["objective"],
        "bound": solved["bound"],
        "mip_gap": solved["mip_gap"],
        "solve_seconds": perf_counter() - started,
        "solver_runtime": solved["runtime"],
        "cuts": cut_id,
        "fixed_chargers": None if plan is None else int(sum(plan["n"])),
        "mobile_chargers": None if plan is None else int(sum(plan["m"])),
    }


def run_pair(zones: int, seed: int) -> dict:
    destination = OUT / f"z{zones}_s{seed}.json"
    if destination.is_file():
        print(f"已有结果，跳过 {destination.name}", flush=True)
        return json.loads(destination.read_text(encoding="utf-8"))

    print(f"\n======== 分区 {zones} 种子 {seed} ========", flush=True)
    instance = generate_instance(zones, seed)
    time_limit = WALL_SECONDS if zones in TIMED_ZONES else None
    full_data, active, h_seconds, pattern_count, h_complete, h_done, h_total = fill_all_patterns(
        instance, time_limit
    )
    if h_complete:
        direct = solve_dense(full_data, active)
        direct["h_seconds"] = h_seconds
        direct["elapsed_seconds"] = h_seconds + direct["solve_seconds"]
    else:
        direct = {
            "method": "full_pattern",
            "status_name": "MODEL_NOT_BUILT",
            "stop_reason": "一小时内支撑函数没有算完",
            "objective": None,
            "bound": None,
            "mip_gap": None,
            "solve_seconds": None,
            "solver_runtime": None,
            "cuts": None,
            "fixed_chargers": None,
            "mobile_chargers": None,
            "h_seconds": h_seconds,
            "elapsed_seconds": h_seconds,
        }
    direct["h_done"] = h_done
    direct["h_total"] = h_total
    print(
        f"  全量模型 {direct['status_name']} 目标 {direct['objective']} "
        f"间隙 {direct['mip_gap']} 用时 {direct['elapsed_seconds']:.1f} 秒",
        flush=True,
    )

    cg_limits = dict(CG_LIMITS)
    if time_limit is not None:
        cg_limits["max_total_seconds"] = time_limit
        cg_limits["master_time_limit"] = time_limit
    started = perf_counter()
    cg_result = run_cutting_plane_algorithm(deepcopy(instance), cg_limits)
    cg_seconds = perf_counter() - started
    plan = cg_result.get("plan") or {}
    mobile = None if not plan else int(sum(plan["m"].values()))
    fixed = None if not plan else int(sum(plan["n"].values()))
    cutting = {
        "method": "cutting_plane",
        "status_name": cg_result.get("status_name"),
        "stop_reason": cg_result.get("stop_reason"),
        "objective": cg_result.get("objective"),
        "bound": cg_result.get("bound"),
        "mip_gap": cg_result.get("mip_gap"),
        "elapsed_seconds": cg_seconds,
        "iterations": cg_result.get("iterations"),
        "unique_patterns": None if cg_result.get("pattern_order") is None else len(cg_result["pattern_order"]),
        "fixed_chargers": fixed,
        "mobile_chargers": mobile,
    }
    relative = None
    if direct["objective"] not in (None, 0) and cutting["objective"] is not None:
        relative = abs(float(cutting["objective"]) - float(direct["objective"])) / abs(float(direct["objective"]))
    row = {
        "zones": zones,
        "seed": seed,
        "hubs": HUBS,
        "samples_per_type": SAMPLES_PER_TYPE,
        "pattern_count": pattern_count,
        "full_pattern": direct,
        "cutting_plane": cutting,
        "relative_objective_gap": relative,
    }
    destination.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"  割平面 {cutting['stop_reason']} 目标 {cutting['objective']} "
        f"间隙 {cutting['mip_gap']} 用时 {cg_seconds:.1f} 秒 "
        f"相对目标差 {relative}",
        flush=True,
    )
    if time_limit is None and (relative is None or relative > MATCH_TOL):
        raise RuntimeError(
            f"分区 {zones} 种子 {seed} 的两种目标差 {relative}，超过 {MATCH_TOL}。停止后续规模。"
        )
    return row


def summarize(rows: list[dict]) -> dict:
    summary = {"runs": rows, "averages": []}
    for zones in sorted({row["zones"] for row in rows}):
        group = [row for row in rows if row["zones"] == zones]
        def mean(method, key):
            values = [row[method][key] for row in group if row[method].get(key) is not None]
            if not values:
                return None
            return float(np.mean(values))
        summary["averages"].append({
            "zones": zones,
            "replications": len(group),
            "full_elapsed_seconds": mean("full_pattern", "elapsed_seconds"),
            "full_h_seconds": mean("full_pattern", "h_seconds"),
            "full_solve_seconds": mean("full_pattern", "solve_seconds"),
            "full_objective": mean("full_pattern", "objective"),
            "full_gap": mean("full_pattern", "mip_gap"),
            "cutting_elapsed_seconds": mean("cutting_plane", "elapsed_seconds"),
            "cutting_objective": mean("cutting_plane", "objective"),
            "cutting_gap": mean("cutting_plane", "mip_gap"),
            "cutting_iterations": mean("cutting_plane", "iterations"),
            "cutting_unique_patterns": mean("cutting_plane", "unique_patterns"),
            "full_built": sum(row["full_pattern"]["status_name"] != "MODEL_NOT_BUILT" for row in group),
            "relative_objective_gap": None if not any(
                row["relative_objective_gap"] is not None for row in group
            ) else float(np.mean([
                row["relative_objective_gap"] for row in group
                if row["relative_objective_gap"] is not None
            ])),
        })
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zones", type=int, nargs="+", default=list(ZONE_COUNTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for zones in args.zones:
        if zones not in RADIUS:
            raise SystemExit(f"没有这个分区数的支撑半径：{zones}")
        for seed in args.seeds:
            rows.append(run_pair(zones, seed))
    # 汇总包含目录里已经跑完的全部种子，不只有本次命令行列出的那些。
    saved = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(OUT.glob("z*_s*.json"))]
    summary = summarize(saved)
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for item in summary["averages"]:
        print(
            f"平均 分区 {item['zones']}: 全量 {item['full_elapsed_seconds']:.1f} 秒, "
            f"割平面 {item['cutting_elapsed_seconds']:.1f} 秒, "
            f"目标差 {item['relative_objective_gap']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
