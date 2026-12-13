"""10 个小例子：全模式枚举 vs 割平面，两次独立求解后再比。

暴力侧自己建一个 AMPL 主问题，把每个样本的全部 2^|I| 个 pattern 一次放进去。
它不调用 CentralMaster。算法侧另一次进程跑本目录的切割平面。
两边都证明最优后，再比目标值和整数解。
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from ampl_gurobi import new_session, num, solve, var_values
from main import build_toy_data, run_cutting_plane_algorithm
from oracle import SOCPSession

# Exactness check: no cut/sample throttling, prove master to zero gap.
TIGHT = {
    "master_mip_gap": 0.0,
    "master_mip_gap_abs": 0.0,
    "optimality_tol": 1e-9,
    "master_time_limit": 600.0,
    "max_iterations": 200,
    "max_total_seconds": None,
    "optimality_gap": 1e-5,
    "cut_tolerance": 0.0,
    "separation_mip_gap": None,
    "separation_workers": 1,
    "cut_cap": 10**9,
    "samples_per_iteration": 10**9,
    "allow_cuts_on_timelimit": True,
    "adaptive_gap": False,
}
OBJ_TOL = 1e-5


def _base_two_zone(
    name,
    demand_rows,
    date_types,
    *,
    epsilon_l,
    q_l,
    f,
    c_m,
    c_f,
    rho,
    b,
    tau,
    kappa,
    M_m,
    n_bar,
    r,
    distance,
    gamma=0.05,
    require_mobile=False,
):
    demand = np.asarray(demand_rows, dtype=float)
    mu = demand.mean(axis=0)
    # Diagonal covariance keeps the ellipsoid simple but nonempty.
    sigma = np.diag(np.maximum(np.var(demand, axis=0), 1.0))
    samples = {k: [] for k in sorted(set(date_types))}
    for row, date_type in zip(demand, date_types):
        samples[date_type].append(row.copy())
    I_num = demand.shape[1]
    J_num = I_num
    return {
        "name": name,
        "require_mobile": require_mobile,
        "zone_ids": tuple(range(I_num)),
        "hub_ids": tuple(range(J_num)),
        "date_names": tuple(f"type{k}" for k in range(len(samples))),
        "I_num": I_num,
        "J_num": J_num,
        "S_num": len(samples),
        "samples": samples,
        "q_l": list(q_l),
        "epsilon_l": list(epsilon_l),
        "mu": mu,
        "Sigma_inv": np.linalg.inv(sigma),
        "r": float(r),
        "f": list(f),
        "c_m": float(c_m),
        "c_f": float(c_f),
        "rho": float(rho),
        "b": float(b),
        "tau": float(tau),
        "kappa": float(kappa),
        "M_m": list(M_m),
        "n_bar": list(n_bar),
        "M_z": np.full((I_num, J_num), max(M_m), dtype=float),
        "t_ij": 2.0 * float(gamma) * np.asarray(distance, dtype=float),
        "h_val": {},
    }


def build_instances():
    """Hand-written toys. Several are tuned so the optimum buys mobile units."""
    d2 = np.array([[0.0, 5.0], [5.0, 0.0]])
    d3 = np.array([[0.0, 6.0, 9.0], [6.0, 0.0, 5.0], [9.0, 5.0, 0.0]])

    instances = []

    # 1) Cheap mobile, shifting demand -> mobile should be used.
    instances.append(_base_two_zone(
        "mobile_shift_A",
        [[40.0, 5.0], [38.0, 6.0], [5.0, 42.0], [6.0, 40.0]],
        [0, 0, 1, 1],
        epsilon_l=[1.0, 1.0],
        q_l=[0.5, 0.5],
        f=[3.0, 3.0],
        c_m=2.0,
        c_f=12.0,
        rho=3.0,
        b=1.0,
        tau=8.0,
        kappa=10.0,
        M_m=[4, 4],
        n_bar=[6, 6],
        r=6.0,
        distance=d2,
        require_mobile=True,
    ))

    # 2) Same structure, stronger shortage penalty.
    instances.append(_base_two_zone(
        "mobile_shift_B",
        [[35.0, 4.0], [33.0, 5.0], [4.0, 36.0], [5.0, 34.0]],
        [0, 0, 1, 1],
        epsilon_l=[0.8, 1.1],
        q_l=[0.6, 0.4],
        f=[2.0, 4.0],
        c_m=1.5,
        c_f=15.0,
        rho=2.5,
        b=2.0,
        tau=7.0,
        kappa=9.0,
        M_m=[5, 5],
        n_bar=[5, 5],
        r=5.0,
        distance=d2,
        require_mobile=True,
    ))

    # 3) Three date types, mobile bridges peak zone changes.
    instances.append(_base_two_zone(
        "mobile_three_dates",
        [
            [30.0, 6.0], [28.0, 7.0],
            [8.0, 29.0], [7.0, 31.0],
            [18.0, 18.0], [17.0, 19.0],
        ],
        [0, 0, 1, 1, 2, 2],
        epsilon_l=[1.0, 1.0, 1.2],
        q_l=[1 / 3, 1 / 3, 1 / 3],
        f=[2.5, 2.5],
        c_m=1.0,
        c_f=14.0,
        rho=3.0,
        b=0.5,
        tau=6.0,
        kappa=8.0,
        M_m=[4, 4],
        n_bar=[6, 6],
        r=5.5,
        distance=d2,
        require_mobile=True,
    ))

    # 4) Fixed-only friendly: mobile expensive.
    instances.append(_base_two_zone(
        "fixed_preferred",
        [[20.0, 18.0], [19.0, 17.0], [18.0, 20.0], [17.0, 19.0]],
        [0, 0, 1, 1],
        epsilon_l=[0.5, 0.5],
        q_l=[0.5, 0.5],
        f=[20.0, 20.0],
        c_m=30.0,
        c_f=3.0,
        rho=2.0,
        b=0.0,
        tau=10.0,
        kappa=8.0,
        M_m=[3, 3],
        n_bar=[5, 5],
        r=4.0,
        distance=d2,
        require_mobile=False,
    ))

    # 5) b=0, still want mobile via cost gap.
    instances.append(_base_two_zone(
        "mobile_b0",
        [[45.0, 3.0], [44.0, 4.0], [3.0, 46.0], [4.0, 44.0]],
        [0, 0, 1, 1],
        epsilon_l=[1.0, 1.0],
        q_l=[0.55, 0.45],
        f=[1.0, 1.0],
        c_m=1.0,
        c_f=20.0,
        rho=4.0,
        b=0.0,
        tau=5.0,
        kappa=12.0,
        M_m=[4, 4],
        n_bar=[4, 4],
        r=6.0,
        distance=d2,
        require_mobile=True,
    ))

    # 6) Uneven hubs: only hub 0 is cheap to open.
    instances.append(_base_two_zone(
        "mobile_one_cheap_hub",
        [[32.0, 8.0], [30.0, 9.0], [9.0, 33.0], [8.0, 31.0]],
        [0, 0, 1, 1],
        epsilon_l=[1.2, 0.9],
        q_l=[0.5, 0.5],
        f=[1.0, 25.0],
        c_m=2.0,
        c_f=11.0,
        rho=3.0,
        b=1.5,
        tau=8.0,
        kappa=10.0,
        M_m=[5, 2],
        n_bar=[5, 5],
        r=5.0,
        distance=d2,
        require_mobile=True,
    ))

    # 7) Tiny epsilon, near-SAA.
    instances.append(_base_two_zone(
        "mobile_tiny_epsilon",
        [[26.0, 10.0], [25.0, 11.0], [10.0, 27.0], [11.0, 25.0]],
        [0, 0, 1, 1],
        epsilon_l=[0.1, 0.1],
        q_l=[0.5, 0.5],
        f=[2.0, 2.0],
        c_m=1.5,
        c_f=10.0,
        rho=2.5,
        b=1.0,
        tau=7.0,
        kappa=9.0,
        M_m=[3, 3],
        n_bar=[5, 5],
        r=4.5,
        distance=d2,
        require_mobile=True,
    ))

    # 8) Larger local boxes.
    instances.append(_base_two_zone(
        "mobile_wide_box",
        [[28.0, 7.0], [27.0, 8.0], [7.0, 29.0], [8.0, 27.0]],
        [0, 0, 1, 1],
        epsilon_l=[3.0, 3.5],
        q_l=[0.5, 0.5],
        f=[2.0, 2.0],
        c_m=1.8,
        c_f=12.0,
        rho=3.0,
        b=0.8,
        tau=6.0,
        kappa=10.0,
        M_m=[4, 4],
        n_bar=[6, 6],
        r=7.0,
        distance=d2,
        require_mobile=True,
    ))

    # 9) Built-in 3-zone toy from main.py (may or may not use mobile).
    toy = build_toy_data()
    toy["require_mobile"] = False
    instances.append(toy)

    # 10) 3-zone mobile-oriented synthetic.
    demand3 = np.array([
        [40.0, 5.0, 6.0],
        [38.0, 6.0, 5.0],
        [6.0, 42.0, 5.0],
        [5.0, 40.0, 7.0],
        [5.0, 6.0, 44.0],
        [7.0, 5.0, 41.0],
    ])
    instances.append(_base_two_zone(
        "mobile_3zone",
        demand3,
        [0, 0, 1, 1, 2, 2],
        epsilon_l=[1.0, 1.0, 1.0],
        q_l=[1 / 3, 1 / 3, 1 / 3],
        f=[2.0, 2.0, 2.0],
        c_m=1.2,
        c_f=16.0,
        rho=3.0,
        b=1.0,
        tau=6.0,
        kappa=10.0,
        M_m=[4, 4, 4],
        n_bar=[5, 5, 5],
        r=6.0,
        distance=d3,
        require_mobile=True,
    ))

    if len(instances) != 10:
        raise RuntimeError(f"expected 10 toys, got {len(instances)}")
    return instances


def with_all_patterns(model_data):
    """每个样本的支持函数只在暴力侧计算，割平面进程不会读到这些值。"""
    data = deepcopy(model_data)
    data["h_val"] = {}
    zones = data["I_num"]
    patterns = list(product((0, 1), repeat=zones))
    active = {}
    for date_type in range(data["S_num"]):
        epsilon = data["epsilon_l"][date_type]
        for sample_index, demand in enumerate(data["samples"][date_type]):
            lower = np.maximum(0, np.asarray(demand, dtype=float) - epsilon)
            upper = np.asarray(demand, dtype=float) + epsilon
            active[date_type, sample_index] = patterns
            support = SOCPSession(
                zones, lower, upper, data["mu"], data["Sigma_inv"],
                data["r"], data["rho"], data["b"],
            )
            for pattern in patterns:
                data["h_val"][date_type, sample_index, pattern] = support.solve(pattern)
    return data, active


def _plan_from_values(data, x_val, y_val, m_val, n_val, z_val) -> dict:
    zones = range(data["I_num"])
    hubs = range(data["J_num"])
    dates = range(data["S_num"])
    return {
        "x": [int(round(x_val[j])) for j in hubs],
        "y": [[int(round(y_val[i, j])) for j in hubs] for i in zones],
        "m": [int(round(m_val[j])) for j in hubs],
        "n": [int(round(n_val[i])) for i in zones],
        "z": [
            [
                [int(round(z_val[i, j, l])) for l in dates]
                for j in hubs
            ]
            for i in zones
        ],
    }


def solve_dense_full(data, active):
    """一次放入全部分段的主问题。模型和割平面的持久主问题分开写、分开求解。"""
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
    solved = solve(ampl, mip_gap=0.0, mip_gap_abs=0.0, optimality_tol=1e-9, time_limit=600.0)
    if solved["status_name"] != "OPTIMAL":
        raise RuntimeError(f"全模式枚举未证明最优: status={solved['status_name']}")
    plan = _plan_from_values(
        data,
        var_values(ampl, "x"),
        var_values(ampl, "y"),
        var_values(ampl, "m"),
        var_values(ampl, "nfix"),
        var_values(ampl, "z"),
    )
    return {
        "name": data["name"],
        "zones": data["I_num"],
        "require_mobile": bool(data.get("require_mobile")),
        "objective": float(solved["objective"]),
        "mobile": int(sum(plan["m"])),
        "plan": plan,
    }


def _cutting_row(source, cg) -> dict:
    plan = _plan_from_master(source, cg.get("plan") or {})
    return {
        "name": source["name"],
        "zones": source["I_num"],
        "require_mobile": bool(source.get("require_mobile")),
        "objective": None if cg["objective"] is None else float(cg["objective"]),
        "mobile": int(sum(plan["m"])),
        "plan": plan,
        "iterations": cg["iterations"],
        "status": cg["status_name"],
        "stop_reason": cg["stop_reason"],
    }


def _plan_from_master(data, plan) -> dict:
    if not plan:
        return {"x": [], "y": [], "m": [], "n": [], "z": []}
    return _plan_from_values(data, plan["x"], plan["y"], plan["m"], plan["n"], plan["z"])


def _write(name: str, rows: list[dict]) -> Path:
    destination = Path(__file__).resolve().parent / "outputs" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return destination


def _read(name: str) -> list[dict]:
    source = Path(__file__).resolve().parent / "outputs" / name
    return json.loads(source.read_text(encoding="utf-8"))


def solve_brute() -> list[dict]:
    rows = []
    for instance in build_instances():
        full_data, active = with_all_patterns(instance)
        row = solve_dense_full(full_data, active)
        rows.append(row)
        print(
            f"[暴力] {row['name']} 目标 {row['objective']:.10g}，移动桩 {row['mobile']}，"
            f"固定桩 {row['plan']['n']}",
            flush=True,
        )
    _write("toy10_brute.json", rows)
    return rows


def solve_cutting() -> list[dict]:
    rows = []
    for instance in build_instances():
        cg = run_cutting_plane_algorithm(instance, TIGHT)
        row = _cutting_row(instance, cg)
        rows.append(row)
        print(
            f"[割平面] {row['name']} 目标 {row['objective']}，移动桩 {row['mobile']}，"
            f"固定桩 {row['plan']['n']}，停止：{row['stop_reason']}",
            flush=True,
        )
    _write("toy10_cutting.json", rows)
    return rows


def compare_saved() -> dict:
    brute_rows = {row["name"]: row for row in _read("toy10_brute.json")}
    cutting_rows = {row["name"]: row for row in _read("toy10_cutting.json")}
    rows = []
    for instance in build_instances():
        name = instance["name"]
        brute = brute_rows[name]
        cutting = cutting_rows[name]
        gap = None
        if brute["objective"] is not None and cutting["objective"] is not None:
            gap = abs(float(cutting["objective"]) - float(brute["objective"]))
        same_plan = brute["plan"] == cutting["plan"]
        mobile_ok = (not brute["require_mobile"]) or (
            brute["mobile"] > 0 and cutting["mobile"] > 0
        )
        passed = (
            cutting["status"] == "OPTIMAL"
            and cutting["stop_reason"] == "原问题相对间隙已达到要求"
            and gap is not None
            and gap < OBJ_TOL
            and mobile_ok
        )
        row = {
            "name": name,
            "zones": instance["I_num"],
            "require_mobile": brute["require_mobile"],
            "brute_objective": brute["objective"],
            "cutting_objective": cutting["objective"],
            "abs_gap": gap,
            "brute_plan": brute["plan"],
            "cutting_plan": cutting["plan"],
            "same_plan": same_plan,
            "brute_mobile": brute["mobile"],
            "cutting_mobile": cutting["mobile"],
            "iterations": cutting["iterations"],
            "status": cutting["status"],
            "stop_reason": cutting["stop_reason"],
            "mobile_ok": mobile_ok,
            "passed": passed,
        }
        rows.append(row)
        print(
            f"[{name}] 暴力 {brute['objective']:.10g} / 割平面 {cutting['objective']} "
            f"|差|={gap} 整数解{'相同' if same_plan else '是另一组同目标最优解'} PASS={passed}",
            flush=True,
        )
    report = {
        "passed": all(row["passed"] for row in rows),
        "n_instances": len(rows),
        "n_same_plan": sum(row["same_plan"] for row in rows),
        "instances": rows,
    }
    destination = _write("toy10_compare.json", [])
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"ALL_PASS={report['passed']} same_plan={report['n_same_plan']}/{len(rows)}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", choices=("brute", "cutting", "compare"), required=True)
    args = parser.parse_args()
    if args.side == "brute":
        solve_brute()
    elif args.side == "cutting":
        solve_cutting()
    else:
        report = compare_saved()
        if not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
