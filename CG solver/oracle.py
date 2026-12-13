"""Separation oracle for charge-centrally cutting planes.

Accelerations kept exact:
- (b) Fix a_i when capacity lies outside the local box.
- (a) Alternating ascent finds a violated pattern cheaply; MIQCP certifies
  only when the heuristic does not already prove a violation.
"""

from __future__ import annotations

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from ampl_gurobi import new_session, solve, var_values


class SeparationBound(Exception):
    """Minimization stopped with a finite lower bound, not a proven optimum."""

    def __init__(self, profit_lower: float, pattern=None):
        self.profit_lower = float(profit_lower)
        self.pattern = pattern
        super().__init__(
            f"分离只有下界 {self.profit_lower}，没有证明最优"
        )


def _thread_count(threads: int | None = None):
    if threads is not None:
        return int(threads)
    env_threads = os.environ.get("CG_THREADS")
    if env_threads:
        return int(env_threads)
    return None


def classify_pattern_bits(C_star, L, U, tol: float = 1e-9):
    """Fix pattern bits that the local box forces.

    If C_i <= L_i then every feasible D has D_i >= C_i, so a_i = 1.
    If C_i >= U_i then every feasible D has D_i <= C_i, so a_i = 0.
    Remaining zones stay free. This is the only part of Claude's (c) that
    we keep: the three-way zone state collapses to these fixes.
    """
    fixed = {}
    free = []
    for i, (capacity, lower, upper) in enumerate(zip(C_star, L, U)):
        if capacity <= lower + tol:
            fixed[i] = 1
        elif capacity >= upper - tol:
            fixed[i] = 0
        else:
            free.append(i)
    return fixed, free


def _apply_fixed_bits(a_list, fixed):
    for i, value in fixed.items():
        a_list[i] = int(value)
    return a_list


def _indexed_param(values, size: int) -> dict:
    return {i: float(values[i]) for i in range(size)}


def _square_param(matrix, size: int) -> dict:
    return {(i, j): float(matrix[i][j]) for i in range(size) for j in range(size)}


class SOCPSession:
    """一个样本的支持函数模型只解析一次，之后只改 pattern a。"""

    def __init__(self, I_num, L, U, mu, Sigma_inv, r, rho, b):
        self.I_num = I_num
        self.ampl = new_session()
        self.ampl.eval(f"""
            set I := 0..{I_num - 1};
            param L {{I}};
            param U {{I}};
            param mu {{I}};
            param Q {{I, I}};
            param a {{I}};
            param r2;
            param rho;
            param coef;
            var D {{i in I}} >= L[i], <= U[i];
            maximize obj: sum {{i in I}} (coef * a[i] - rho) * D[i];
            s.t. ellipsoid:
                sum {{i in I, k in I}} Q[i, k] * (D[i] - mu[i]) * (D[k] - mu[k]) <= r2;
            suffix bestbound OUT;
            suffix relmipgap OUT;
        """)
        self.ampl.param["L"] = _indexed_param(L, I_num)
        self.ampl.param["U"] = _indexed_param(U, I_num)
        self.ampl.param["mu"] = _indexed_param(mu, I_num)
        self.ampl.param["Q"] = _square_param(Sigma_inv, I_num)
        self.ampl.param["r2"] = float(r) ** 2
        self.ampl.param["rho"] = float(rho)
        self.ampl.param["coef"] = float(rho) + float(b)

    def solve(self, a_vec, *, threads=None, return_demand=False):
        self.ampl.param["a"] = _indexed_param(a_vec, self.I_num)
        thread_count = _thread_count(threads)
        solved = solve(
            self.ampl,
            threads=thread_count,
            mip_gap=0.0,
            barhomogeneous=1,
        )
        if solved["status_name"] != "OPTIMAL":
            solved = solve(
                self.ampl,
                threads=thread_count,
                mip_gap=0.0,
                numericfocus=2,
                barhomogeneous=1,
                time_limit=30,
            )
        if solved["status_name"] != "OPTIMAL":
            raise RuntimeError(
                f"compute_h_val 求解失败：status={solved['status_name']}, "
                f"runtime={solved['runtime']}, sol_count={int(solved['has_solution'])}, pattern={a_vec}"
            )
        if return_demand:
            demand_values = var_values(self.ampl, "D")
            demand = tuple(float(demand_values[i]) for i in range(self.I_num))
            return solved["objective"], demand
        return solved["objective"]


def compute_h_val(
    a_vec, L, U, mu, Sigma_inv, r, rho, b, I_num,
    threads: int | None = None,
    return_demand: bool = False,
    session: SOCPSession | None = None,
):
    """h(a) = max_D {(rho + b) D·a - rho D} over the local ellipsoid∩box."""
    if session is None:
        session = SOCPSession(I_num, L, U, mu, Sigma_inv, r, rho, b)
    return session.solve(a_vec, threads=threads, return_demand=return_demand)


def _profit_from_h(a_vec, C_star, h_val, rho, b):
    return sum((rho + b) * C_star[i] * a_vec[i] for i in range(len(C_star))) - h_val


def _pattern_from_demand(demand, C_star, fixed):
    a = [1 if demand[i] > C_star[i] else 0 for i in range(len(C_star))]
    return tuple(_apply_fixed_bits(a, fixed))


def _seed_patterns(C_star, L, U, fixed, free, sample_demand=None):
    I = len(C_star)
    seeds = []

    def close(bits_for_free):
        a = [0] * I
        for i, bit in zip(free, bits_for_free):
            a[i] = int(bit)
        return tuple(_apply_fixed_bits(a, fixed))

    seeds.append(tuple(_apply_fixed_bits([0] * I, fixed)))
    seeds.append(tuple(_apply_fixed_bits([1] * I, fixed)))
    if len(free) <= 1:
        free = []
    if free:
        seeds.append(close([0] * len(free)))
        seeds.append(close([1] * len(free)))
        mid = 0.5 * (np.asarray(L, dtype=float) + np.asarray(U, dtype=float))
        midpoint = _pattern_from_demand(mid, C_star, fixed)
        seeds.append(midpoint)
        if sample_demand is not None:
            seeds.append(_pattern_from_demand(sample_demand, C_star, fixed))
        base = list(midpoint)
        for offset in range(min(3, len(free))):
            trial = base[:]
            idx = free[offset]
            trial[idx] = 1 - trial[idx]
            seeds.append(tuple(_apply_fixed_bits(trial, fixed)))
    # Deduplicate while keeping order.
    seen = set()
    ordered = []
    for pattern in seeds:
        if pattern not in seen:
            seen.add(pattern)
            ordered.append(pattern)
    return ordered


def alternating_worst_pattern(
    C_star,
    L,
    U,
    mu,
    Sigma_inv,
    r,
    rho,
    b,
    sample_demand=None,
    max_passes: int = 20,
    threads: int | None = None,
):
    """Heuristic local search over patterns.

    Fix a, solve the SOCP for worst D; fix D, set a_i = 1{D_i > C_i}.
    Returns the best pattern found and its exact pattern-wise profit.
    This value is an upper bound on the true worst profit.
    """
    fixed, free = classify_pattern_bits(C_star, L, U)
    I = len(C_star)
    session = SOCPSession(I, L, U, mu, Sigma_inv, r, rho, b)
    # If the box already fixes every bit, one SOCP finishes the job exactly.
    if not free:
        pattern = tuple(_apply_fixed_bits([0] * I, fixed))
        h_val, demand = session.solve(pattern, threads=threads, return_demand=True)
        profit = _profit_from_h(pattern, C_star, h_val, rho, b)
        return pattern, profit, demand, True

    best_pattern = None
    best_profit = None
    best_demand = None
    for seed in _seed_patterns(C_star, L, U, fixed, free, sample_demand):
        pattern = seed
        demand = None
        for _ in range(max_passes):
            h_val, demand = session.solve(pattern, threads=threads, return_demand=True)
            profit = _profit_from_h(pattern, C_star, h_val, rho, b)
            if best_profit is None or profit < best_profit - 1e-12:
                best_profit = profit
                best_pattern = pattern
                best_demand = demand
            nxt = _pattern_from_demand(demand, C_star, fixed)
            if nxt == pattern:
                break
            pattern = nxt
    return best_pattern, best_profit, best_demand, False


_miqcp_local = threading.local()


class MIQCPSession:
    """同一线程里的精确分离模型只解析一次。

    样本之间改盒子、容量和被局部盒固定的 0/1 界。椭球在协方差没换时不重写。
    """

    def __init__(self, I_num: int, rho: float, b: float):
        self.I_num = I_num
        self.rho = float(rho)
        self.b = float(b)
        self._quad_id = None
        self._fixed_now = set()
        self.ampl = new_session()
        self.ampl.eval(f"""
            set I := 0..{I_num - 1};
            param L {{I}};
            param U {{I}};
            param mu {{I}};
            param Q {{I, I}};
            param C {{I}};
            param r2;
            param rho;
            param coef;
            var D {{i in I}} >= L[i], <= U[i];
            var a {{I}} binary;
            var v {{I}};
            minimize obj:
                sum {{i in I}} (rho * D[i] - coef * v[i] + coef * C[i] * a[i]);
            s.t. mc_lb {{i in I}}: v[i] >= L[i] * a[i];
            s.t. mc_ub {{i in I}}: v[i] <= U[i] * a[i];
            s.t. mc_d_lb {{i in I}}: v[i] >= D[i] - U[i] * (1 - a[i]);
            s.t. mc_d_ub {{i in I}}: v[i] <= D[i] - L[i] * (1 - a[i]);
            s.t. ellipsoid:
                sum {{i in I, k in I}} Q[i, k] * (D[i] - mu[i]) * (D[k] - mu[k]) <= r2;
            suffix bestbound OUT;
            suffix relmipgap OUT;
        """)
        self.ampl.param["rho"] = self.rho
        self.ampl.param["coef"] = self.rho + self.b
        self.pattern = self.ampl.get_variable("a")

    def load(self, L, U, mu, Sigma_inv, r, C_star, fixed):
        size = self.I_num
        self.ampl.param["L"] = _indexed_param(L, size)
        self.ampl.param["U"] = _indexed_param(U, size)
        self.ampl.param["C"] = _indexed_param(C_star, size)
        self.ampl.param["r2"] = float(r) ** 2
        quad_id = id(Sigma_inv)
        if quad_id != self._quad_id:
            self.ampl.param["mu"] = _indexed_param(mu, size)
            self.ampl.param["Q"] = _square_param(Sigma_inv, size)
            self._quad_id = quad_id
        for index in self._fixed_now:
            self.pattern[index].unfix()
        self._fixed_now = set()
        for index, bit in fixed.items():
            self.pattern[index].fix(float(bit))
            self._fixed_now.add(index)


def _miqcp_session(I_num: int, rho: float, b: float) -> MIQCPSession:
    session = getattr(_miqcp_local, "session", None)
    if (
        session is None
        or session.I_num != I_num
        or session.rho != float(rho)
        or session.b != float(b)
    ):
        session = MIQCPSession(I_num, rho, b)
        _miqcp_local.session = session
    return session


def find_worst_pattern_miqcp(
    C_star,
    L,
    U,
    mu,
    Sigma_inv,
    r,
    rho,
    b,
    return_demand=False,
    mip_gap=None,
    time_limit=None,
    threads: int | None = None,
):
    """Exact MIQCP separation with forced pattern bits from the local box."""
    I = len(C_star)
    fixed, free = classify_pattern_bits(C_star, L, U)
    session = _miqcp_session(I, rho, b)
    session.load(L, U, mu, Sigma_inv, r, C_star, fixed)
    solved = solve(
        session.ampl,
        mip_gap=mip_gap,
        time_limit=time_limit,
        threads=_thread_count(threads),
    )
    pattern = None
    if solved["has_solution"]:
        a_val = var_values(session.ampl, "a")
        pattern = tuple(int(round(a_val[i])) for i in range(I))
    if solved["status_name"] == "OPTIMAL":
        if return_demand:
            demand_values = var_values(session.ampl, "D")
            demand = tuple(float(demand_values[i]) for i in range(I))
            return pattern, solved["objective"], demand
        return pattern, solved["objective"]

    if solved["bound"] is not None and math.isfinite(float(solved["bound"])):
        raise SeparationBound(float(solved["bound"]), pattern)
    raise RuntimeError(
        f"子问题未达到设定精度：status={solved['status_name']}, runtime={solved['runtime']}, "
        f"gap={solved['mip_gap']}, sol_count={int(solved['has_solution'])}, free_bits={len(free)}"
    )


def find_worst_pattern(
    C_star,
    L,
    U,
    mu,
    Sigma_inv,
    r,
    rho,
    b,
    return_demand=False,
    mip_gap=None,
    time_limit=None,
    sample_demand=None,
    eta=None,
    transport=0.0,
    cut_tolerance=0.0,
    force_exact=False,
    threads: int | None = None,
):
    """Separate one sample.

    If eta is given and the heuristic already finds a violated pattern, return
    that pattern without MIQCP. Otherwise run the exact MIQCP (with fixed bits).
    """
    heuristic_pattern = None
    heuristic_profit = None
    heuristic_demand = None
    exact_already = False
    # 已经要求精确分离，或没有 eta 可比时，启发式不能提前停，就不要先跑那一串支持函数。
    # 局部盒把 pattern 全部钉死后，一次支持函数本身就是精确答案。
    skip_heuristic = force_exact or eta is None
    if skip_heuristic:
        fixed, free = classify_pattern_bits(C_star, L, U)
        if not free:
            try:
                heuristic_pattern, heuristic_profit, heuristic_demand, exact_already = alternating_worst_pattern(
                    C_star, L, U, mu, Sigma_inv, r, rho, b,
                    sample_demand=sample_demand,
                    threads=threads,
                )
            except RuntimeError:
                pass
    else:
        try:
            heuristic_pattern, heuristic_profit, heuristic_demand, exact_already = alternating_worst_pattern(
                C_star, L, U, mu, Sigma_inv, r, rho, b,
                sample_demand=sample_demand,
                threads=threads,
            )
        except RuntimeError:
            # A failed convex subproblem does not block the exact MIQCP.
            pass
    used_miqcp = False
    exact = False
    profit_lower = None
    cut_pattern = None
    cut_profit = None
    if exact_already:
        a_star, worst_profit, demand = heuristic_pattern, heuristic_profit, heuristic_demand
        exact = True
        profit_lower = worst_profit
        cut_pattern, cut_profit = a_star, worst_profit
    else:
        heuristic_violates = (
            eta is not None
            and heuristic_profit is not None
            and eta > heuristic_profit - transport + cut_tolerance
        )
        if heuristic_violates and not force_exact:
            a_star, worst_profit, demand = heuristic_pattern, heuristic_profit, heuristic_demand
            profit_lower = None
            cut_pattern, cut_profit = a_star, worst_profit
        else:
            used_miqcp = True
            try:
                a_star, worst_profit, demand = find_worst_pattern_miqcp(
                    C_star, L, U, mu, Sigma_inv, r, rho, b,
                    return_demand=True,
                    mip_gap=mip_gap,
                    time_limit=time_limit,
                    threads=threads,
                )
            except SeparationBound as exc:
                a_star, worst_profit, demand = exc.pattern, exc.profit_lower, None
                profit_lower = exc.profit_lower
                if heuristic_pattern is not None and heuristic_profit is not None:
                    cut_pattern, cut_profit = heuristic_pattern, heuristic_profit
            else:
                exact = True
                profit_lower = worst_profit
                cut_pattern, cut_profit = a_star, worst_profit
    info = {
        "used_miqcp": used_miqcp,
        "exact": exact,
        "exact_by_fixing": exact_already,
        "profit_lower": profit_lower,
        "cut_pattern": cut_pattern,
        "cut_profit": cut_profit,
        "heuristic_pattern": heuristic_pattern,
        "heuristic_profit": heuristic_profit,
    }
    if return_demand:
        return a_star, worst_profit, demand, info
    return a_star, worst_profit, info


def separate_samples_parallel(jobs, workers: int = 1):
    """Run independent sample separations. workers=1 keeps sequential order."""
    if workers is None or workers <= 1 or len(jobs) <= 1:
        results = []
        for job in jobs:
            results.append((job["key"], _run_one_job(job)))
        return results

    cpu_cap = max(1, (os.cpu_count() or 1) - 1)
    worker_count = min(int(workers), len(jobs), cpu_cap)
    # Avoid oversubscription: one Gurobi thread per sample worker.
    prepared = []
    for job in jobs:
        item = dict(job)
        item["threads"] = 1
        prepared.append(item)

    results = [None] * len(prepared)
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = {
            pool.submit(_run_one_job, job): idx
            for idx, job in enumerate(prepared)
        }
        for future in as_completed(futures):
            idx = futures[future]
            key = prepared[idx]["key"]
            results[idx] = (key, future.result())
    return results


def _run_one_job(job):
    return find_worst_pattern(
        C_star=job["C_star"],
        L=job["L"],
        U=job["U"],
        mu=job["mu"],
        Sigma_inv=job["Sigma_inv"],
        r=job["r"],
        rho=job["rho"],
        b=job["b"],
        return_demand=False,
        mip_gap=job.get("mip_gap"),
        time_limit=job.get("time_limit"),
        sample_demand=job.get("sample_demand"),
        eta=job.get("eta"),
        transport=job.get("transport", 0.0),
        cut_tolerance=job.get("cut_tolerance", 0.0),
        force_exact=job.get("force_exact", False),
        threads=job.get("threads"),
    )
