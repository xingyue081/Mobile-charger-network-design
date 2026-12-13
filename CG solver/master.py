"""Persistent master for charge-centrally cutting planes.

AMPL 模型只建一次。后面的轮次只追加被违反的 pattern 割。
运输成本和流入在模型里定义一次，每条割引用这些提升变量。
求解器是 AMPL 的 Gurobi 驱动。认证轮加长时限会重新求解，不会接着同一棵分支树。
"""

from __future__ import annotations

from ampl_gurobi import new_session, num, solve, var_values


class CentralMaster:
    """Keep one master MIP and append pattern cuts in place."""

    def __init__(self, toy_data, active_patterns):
        self.toy_data = toy_data
        self.active_patterns = active_patterns
        self.I_num = toy_data["I_num"]
        self.J_num = toy_data["J_num"]
        self.S_num = toy_data["S_num"]
        self.I = range(self.I_num)
        self.J = range(self.J_num)
        self.S = range(self.S_num)
        self.N_l_Omega = {l: len(toy_data["samples"][l]) for l in self.S}
        self._cut_id = 0
        self._last_time_limit = None

        samples = "{ " + ", ".join(
            f"({l},{n_idx})"
            for l in self.S
            for n_idx in range(self.N_l_Omega[l])
        ) + " }"
        model = f"""
        set I := 0..{self.I_num - 1};
        set J := 0..{self.J_num - 1};
        set S := 0..{self.S_num - 1};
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
        var transport {{S}};
        var inflow {{I, S}} >= 0;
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
        s.t. transport_def {{l in S}}:
            transport[l] = sum {{i in I, j in J}} t[i, j] * z[i, j, l];
        s.t. inflow_def {{i in I, l in S}}:
            inflow[i, l] = sum {{j in J}} z[i, j, l];
        suffix bestbound OUT;
        suffix relmipgap OUT;
        """
        self.ampl = new_session()
        self.ampl.eval(model)
        self.ampl.param["f"] = {j: float(toy_data["f"][j]) for j in self.J}
        self.ampl.param["c_m"] = float(toy_data["c_m"])
        self.ampl.param["c_f"] = float(toy_data["c_f"])
        self.ampl.param["q"] = {l: float(toy_data["q_l"][l]) for l in self.S}
        self.ampl.param["Nl"] = {l: float(self.N_l_Omega[l]) for l in self.S}
        self.ampl.param["nbar"] = {i: float(toy_data["n_bar"][i]) for i in self.I}
        self.ampl.param["Mm"] = {j: float(toy_data["M_m"][j]) for j in self.J}
        self.ampl.param["Mz"] = {
            (i, j): float(toy_data["M_z"][i, j]) for i in self.I for j in self.J
        }
        self.ampl.param["t"] = {
            (i, j): float(toy_data["t_ij"][i, j]) for i in self.I for j in self.J
        }
        initial_cuts = []
        for (l, n_idx), patterns in active_patterns.items():
            for a_vec in patterns:
                initial_cuts.append(self._cut_text(l, n_idx, a_vec))
                self._cut_id += 1
        if initial_cuts:
            self.ampl.eval("\n".join(initial_cuts))

    def _cut_text(self, l, n_idx, a_vec) -> str:
        toy_data = self.toy_data
        tau = float(toy_data["tau"])
        kappa = float(toy_data["kappa"])
        rho = float(toy_data["rho"])
        penalty = float(toy_data["b"])
        a_vec = tuple(a_vec)
        h_current = float(toy_data["h_val"][l, n_idx, a_vec])
        terms = []
        for i in self.I:
            coef = (rho + penalty) * float(a_vec[i])
            if coef == 0.0:
                continue
            terms.append(f"({num(coef * tau)})*nfix[{i}]")
            terms.append(f"({num(coef * kappa)})*inflow[{i},{l}]")
        revenue = " + ".join(terms) if terms else "0"
        return (
            f"s.t. cut{self._cut_id}: eta[{l},{n_idx}] <= "
            f"-transport[{l}] + {revenue} - ({num(h_current)});"
        )

    def _add_cut(self, l, n_idx, a_vec):
        self.ampl.eval(self._cut_text(l, n_idx, a_vec))
        self._cut_id += 1

    def add_pattern(self, l, n_idx, a_vec):
        """Append one pattern cut if it is new for this sample."""
        a_vec = tuple(a_vec)
        patterns = self.active_patterns[(l, n_idx)]
        if a_vec in patterns:
            return False
        patterns.append(a_vec)
        self._add_cut(l, n_idx, a_vec)
        return True

    def optimize(self, solver_limits=None, start_solution=None, log_file=None):
        """Solve the current restricted master once.

        时限默认硬停。extend_on_timelimit 只会把时限加倍后重新求解，
        AMPL 驱动不会保留 Gurobi 的同一棵分支树。
        """
        limits = {} if solver_limits is None else solver_limits
        mip_gap = 1e-4 if limits.get("mip_gap") is None else float(limits["mip_gap"])
        time_limit = limits.get("time_limit")
        self._last_time_limit = time_limit
        outlev = 1 if log_file is not None or limits.get("output_flag") else 0

        if start_solution is not None and "x" in start_solution:
            self.ampl.get_variable("x").set_values(start_solution["x"])
            self.ampl.get_variable("m").set_values(start_solution["m"])
            self.ampl.get_variable("nfix").set_values(start_solution["n"])
            self.ampl.get_variable("y").set_values(start_solution["y"])
            self.ampl.get_variable("z").set_values(start_solution["z"])

        runtime_total = 0.0
        extend_on_timelimit = bool(limits.get("extend_on_timelimit"))
        max_extends = int(limits.get("max_timelimit_extends") or 0)
        extends = 0
        solved = None
        while True:
            solved = solve(
                self.ampl,
                mip_gap=mip_gap,
                mip_gap_abs=limits.get("mip_gap_abs"),
                time_limit=time_limit,
                logfile=None if log_file is None else str(log_file),
                outlev=outlev,
                optimality_tol=limits.get("optimality_tol"),
            )
            runtime_total += float(solved["runtime"])
            if (
                solved["status_name"] != "TIME_LIMIT"
                or not solved["has_solution"]
                or not extend_on_timelimit
                or extends >= max_extends
            ):
                break
            extends += 1
            time_limit = float(time_limit) * 2.0
            self._last_time_limit = time_limit
            self._install_incumbent_start()
            print(
                f"主问题在时限内未证明最优，时限加长到 {time_limit:.0f} 秒后重新求解"
                f"（认证加长 {extends}/{max_extends}）。",
                flush=True,
            )

        usable = solved["status_name"] in {"OPTIMAL", "TIME_LIMIT", "SUBOPTIMAL", "INTERRUPTED"}
        if not solved["has_solution"] or not usable:
            return False, {}, {}, {}, {
                "status": solved["result_num"],
                "status_name": solved["status_name"],
                "runtime": runtime_total,
                "mip_gap": None,
                "obj_bound": None,
            }

        x_val = var_values(self.ampl, "x")
        y_val = var_values(self.ampl, "y")
        m_val = var_values(self.ampl, "m")
        n_val = var_values(self.ampl, "nfix")
        z_val = var_values(self.ampl, "z")
        eta_val = var_values(self.ampl, "eta")
        tau, kappa = self.toy_data["tau"], self.toy_data["kappa"]
        t_ij = self.toy_data["t_ij"]
        C_opt, eta_opt, T_opt = {}, {}, {}
        for l in self.S:
            T_opt[l] = sum(
                t_ij[i, j] * z_val[i, j, l] for i in self.I for j in self.J
            )
            for i in self.I:
                C_opt[l, i] = tau * n_val[i] + kappa * sum(z_val[i, j, l] for j in self.J)
            for n_idx in range(self.N_l_Omega[l]):
                eta_opt[l, n_idx] = eta_val[l, n_idx]

        decisions = {
            "obj": solved["objective"],
            "obj_bound": solved["bound"],
            "mip_gap": solved["mip_gap"],
            "runtime": runtime_total,
            "time_limit": None if self._last_time_limit is None else float(self._last_time_limit),
            "node_count": 0,
            "iter_count": 0,
            "status": solved["result_num"],
            "status_name": solved["status_name"],
            "num_vars": self._count("_nvars"),
            "num_constrs": self._count("_ncons"),
            "num_nzs": 0,
            "num_qconstrs": 0,
            "warm_start": start_solution is not None and "x" in start_solution,
            "first_incumbent_seconds": None,
            "first_incumbent_obj": None,
            "x": {j: int(round(x_val[j])) for j in self.J},
            "y": {(i, j): int(round(y_val[i, j])) for i in self.I for j in self.J},
            "m": {j: int(round(m_val[j])) for j in self.J},
            "n": {i: int(round(n_val[i])) for i in self.I},
            "z": {
                (i, j, l): int(round(z_val[i, j, l]))
                for i in self.I for j in self.J for l in self.S
            },
        }
        return True, C_opt, eta_opt, T_opt, decisions

    def _install_incumbent_start(self) -> None:
        """把当前可行解显式写成下一轮的 MIP start，不依赖 AMPL 是否保留初值。"""
        for name in ("x", "y", "m", "nfix", "z"):
            variable = self.ampl.get_variable(name)
            variable.set_values(variable.get_values())

    def _count(self, name: str) -> int:
        try:
            return int(round(float(self.ampl.get_value(name))))
        except Exception:
            return 0


def solve_master_problem(active_patterns, toy_data, solver_limits=None, start_solution=None, log_file=None):
    """One-shot rebuild wrapper kept for small equivalence scripts."""
    master = CentralMaster(toy_data, active_patterns)
    return master.optimize(solver_limits, start_solution=start_solution, log_file=log_file)
