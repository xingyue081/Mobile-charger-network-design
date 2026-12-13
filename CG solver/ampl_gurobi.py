"""用 AMPL 的 Gurobi 驱动求解。

原目录里的模型继续走 gurobipy。这一份只给复制出来的 AMPL 求解器使用。
AMPL 许可证覆盖的是这个驱动，不覆盖 gurobipy。
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from amplpy import AMPL

_NO_SOLUTION = {104, 411, 412, 413, 415}
_USABLE = {"OPTIMAL", "TIME_LIMIT", "SUBOPTIMAL", "INTERRUPTED"}


def gurobi_bin() -> Path:
    import ampl_module_gurobi

    return Path(ampl_module_gurobi.__file__).resolve().parent / "bin" / "gurobi"


def prepare_environment() -> None:
    bin_dir = str(gurobi_bin().parent)
    # 每次新建会话都会走到这里。路径已经在最前面时不要再拼接，
    # 否则环境变量会超过系统的参数长度上限，Gurobi 进程无法启动。
    path = os.environ.get("PATH", "")
    if not path.startswith(bin_dir + os.pathsep) and path != bin_dir:
        os.environ["PATH"] = bin_dir + (os.pathsep + path if path else "")
    lib = os.environ.get("LD_LIBRARY_PATH", "")
    if not lib.startswith(bin_dir + os.pathsep) and lib != bin_dir:
        os.environ["LD_LIBRARY_PATH"] = bin_dir + (os.pathsep + lib if lib else "")


def new_session() -> AMPL:
    prepare_environment()
    ampl = AMPL()
    ampl.set_option("solver", str(gurobi_bin()))
    ampl.set_option("solver_msg", 0)
    return ampl


def num(value) -> str:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"模型系数不是有限数：{value}")
    return format(value, ".16g")


def status_name(result_num: int) -> str:
    if result_num in (0, 1, 2):
        return "OPTIMAL"
    if 100 <= result_num <= 104:
        return "SUBOPTIMAL"
    if 200 <= result_num <= 205:
        return "INFEASIBLE"
    if 300 <= result_num <= 303:
        return "UNBOUNDED"
    if result_num in (405, 415):
        return "INTERRUPTED"
    if 400 <= result_num <= 415:
        return "TIME_LIMIT"
    return str(result_num)


def solve(
    ampl: AMPL,
    *,
    mip_gap=None,
    mip_gap_abs=None,
    time_limit=None,
    threads=None,
    logfile=None,
    outlev: int = 0,
    numericfocus=None,
    barhomogeneous=None,
    optimality_tol=None,
    obj_name: str = "obj",
) -> dict:
    options = ["mipstart=1", "bestbound=1", "return_mipgap=3", f"outlev={int(outlev)}"]
    if mip_gap is not None:
        options.append(f"mipgap={num(mip_gap)}")
    if mip_gap_abs is not None:
        options.append(f"mipgapabs={num(mip_gap_abs)}")
    if time_limit is not None and math.isfinite(float(time_limit)):
        options.append(f"timelim={num(time_limit)}")
    thread_count = threads
    if thread_count is None and os.environ.get("CG_THREADS"):
        thread_count = int(os.environ["CG_THREADS"])
    if thread_count is not None:
        options.append(f"threads={int(thread_count)}")
    if logfile:
        options.append(f'logfile="{logfile}"')
    if numericfocus is not None:
        options.append(f"numericfocus={int(numericfocus)}")
    if barhomogeneous is not None:
        options.append(f"barhomogeneous={int(barhomogeneous)}")
    if optimality_tol is not None:
        options.append(f"opttol={num(optimality_tol)}")
    ampl.set_option("gurobi_options", " ".join(options))
    ampl.solve()

    result_num = int(round(float(ampl.get_value("solve_result_num"))))
    name = status_name(result_num)
    try:
        runtime = float(ampl.get_value("_solve_elapsed_time"))
    except Exception:
        runtime = 0.0
    objective = None
    has_solution = name in _USABLE and result_num not in _NO_SOLUTION
    if has_solution:
        try:
            objective = float(ampl.get_value(obj_name))
        except Exception:
            has_solution = False
            objective = None
    bound = _optional_float(ampl, f"{obj_name}.bestbound")
    gap = _optional_float(ampl, f"{obj_name}.relmipgap")
    message = ""
    if outlev > 0 or logfile:
        message = str(ampl.get_value("solve_message"))
    return {
        "result_num": result_num,
        "status_name": name,
        "has_solution": has_solution,
        "objective": objective,
        "bound": bound,
        "mip_gap": gap,
        "runtime": runtime,
        "message": message,
    }


def _optional_float(ampl: AMPL, expression: str):
    try:
        value = float(ampl.get_value(expression))
    except Exception:
        return None
    if not math.isfinite(value):
        return None
    return value


def _one_index(key):
    if isinstance(key, float) and key.is_integer():
        return int(key)
    return key


def var_values(ampl: AMPL, name: str) -> dict:
    raw = ampl.get_variable(name).get_values()
    items = raw.items() if hasattr(raw, "items") else raw.to_dict().items()
    values = {}
    for key, value in items:
        if isinstance(key, tuple):
            if any(isinstance(part, float) for part in key):
                key = tuple(_one_index(part) for part in key)
            if len(key) == 1:
                key = key[0]
        elif isinstance(key, float):
            key = _one_index(key)
        values[key] = float(value)
    return values
