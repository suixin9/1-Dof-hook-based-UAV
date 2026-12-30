"""Export the three final paper tables, five figures, and a data audit."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid

from run_paper_final_grasping import (
    ALIGNMENT_POSITION, ALIGNMENT_SPEED, ALIGNMENT_TIMEOUT, ARCHIVED_METHODS, CONTACT_RATIO,
    CONTROL_DT, GEOMETRY_SOURCE, HEIGHT, LIFT_ONSET, METHODS, OUTPUT, PHASE24, STEP, TRIALS,
    archived_file, protocol_inputs, sha256,
)
from quadcopter_hook_onedof.tests.run_phase21_contact import read_npz
from quadcopter_hook_onedof.tests.run_phase23_boundary import plane_crossing


STAGE1 = PHASE24.with_name("ht_pva_stability_20261207")
STAGE2 = PHASE24.with_name("ht_pva_stability_stage2_20261207")
TASK = {
    "approach_grasp_s": "Approach and grasping time (s)",
    "lifting_s": "Lifting time (s)",
    "total_s": "Total task time (s)",
}
PERFORMANCE = {
    "com_rmse_mm": "CoM position tracking RMSE (mm)",
    "crossing_radial_mm": "Radial error at target-plane crossing (mm)",
    "peak_contact_force_N": "Peak contact force (N)",
    "peak_joint_deg": "Peak joint angle (deg)",
}


def read_rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def confirmed_crossing(time, clearance, height):
    """Interpolate the first crossing of the final continuously lifted segment."""
    holds = clearance >= height
    if not holds[-1]:
        return None
    floor = np.flatnonzero(~holds)
    if not len(floor):
        return float(time[0])
    left = floor[-1]
    weight = (height - clearance[left]) / (clearance[left + 1] - clearance[left])
    return float(time[left] + weight * (time[left + 1] - time[left]))


def clip(time, values, end):
    right = np.searchsorted(time, end, side="left")
    if right >= len(time) or time[right] == end:
        count = min(right + 1, len(time))
        return time[:count], values[:count]
    if right == 0:
        return time[:1], values[:1]
    w = (end - time[right-1]) / (time[right] - time[right-1])
    last = (1 - w) * values[right-1] + w * values[right]
    return np.r_[time[:right], end], np.concatenate((values[:right], last[None]))


def annotate_nominal(raw, method):
    plan = read_npz(archived_file(method, "command"))
    raw.update(ref_time=np.arange(len(plan["com_pos"])) * CONTROL_DT,
               ref_com_pos=plan["com_pos"], ref_com_vel=plan["com_vel"], ref_com_acc=plan["com_acc"],
               planned_lift_start_s=plan["time"][-1], alignment_timeout=False,
               completed_rollout=True, hover_departure_s=np.nan)
    return raw


def alignment_diagnostics(raw, target):
    fields = {"hover_contact_before_alignment_gate": None, "hover_min_gate_tip_error_mm": None,
              "hover_min_gate_tip_speed_mps": None, "hover_gate_position_reached": None,
              "hover_gate_speed_reached": None, "hover_gate_both_reached": None}
    if not raw["alignment_timeout"]:
        return fields
    time = raw["time"]
    start = time[-1] - ALIGNMENT_TIMEOUT
    ctrl = np.isclose(time / CONTROL_DT, np.rint(time / CONTROL_DT), rtol=0, atol=1e-8)
    gate = ctrl & (time >= start - 1e-12)
    tip_error = np.linalg.norm(raw["tip"][gate] - target, axis=1)
    tip_speed = np.linalg.norm(raw["tip_vel"][gate], axis=1)
    aligned = tip_error <= ALIGNMENT_POSITION
    slow = tip_speed <= ALIGNMENT_SPEED
    fields.update(hover_contact_before_alignment_gate=bool(np.any(raw["hook_contact"][time < start - 1e-12])),
                  hover_min_gate_tip_error_mm=1000 * np.min(tip_error),
                  hover_min_gate_tip_speed_mps=np.min(tip_speed), hover_gate_position_reached=bool(np.any(aligned)),
                  hover_gate_speed_reached=bool(np.any(slow)), hover_gate_both_reached=bool(np.any(aligned & slow)))
    return fields


def trial_metrics(raw, trial, method, source):
    t = raw["time"]
    contact = raw["hook_contact"]
    clearance = raw["load_ground_clearance"]
    lift_plan = float(raw["planned_lift_start_s"])
    critical = np.flatnonzero(contact)
    window = (t >= lift_plan - 1e-12) & (t < lift_plan + 2 - 1e-12)
    end_window = t >= t[-1] - .5 - 1e-12
    contact_ratio = float(np.mean(contact[window])) if np.any(window) else None
    end_ratio = float(np.mean(contact[end_window]))
    height_end = bool(np.all(clearance[end_window] >= HEIGHT))
    reasons = []
    if not raw["completed_rollout"]:
        reasons.append("incomplete numerical rollout")
    if raw["alignment_timeout"]:
        reasons.append("hover alignment timeout")
    if not len(critical):
        reasons.append("no hook-to-hook contact")
    if np.max(clearance) < HEIGHT:
        reasons.append("height not reached")
    elif not height_end:
        reasons.append("height not held through final window")
    if contact_ratio is not None and contact_ratio < CONTACT_RATIO:
        reasons.append("insufficient sustained contact in lift window")
    if end_ratio <= CONTACT_RATIO:
        reasons.append("final contact lost or intermittent")
    if contact_ratio is None and not reasons:
        reasons.append("no lift window")
    success = not reasons
    completion = confirmed_crossing(t, clearance, HEIGHT) if success else None
    lift_start = confirmed_crossing(t, clearance, LIFT_ONSET) if success else None
    if success:
        assert 0. <= lift_start <= completion <= t[-1]
    end = completion if success else float(t[-1])

    crossing = plane_crossing(raw)
    if crossing is not None and crossing["time"] > end + 1e-12:
        crossing = None
    i = int(critical[0]) if len(critical) else None
    ts, x = clip(t, raw["com"], end)
    goal = np.column_stack([np.interp(ts, raw["ref_time"], col) for col in raw["ref_com_pos"].T])
    error2 = np.sum((x - goal)**2, axis=1)
    rmse = np.sqrt(trapezoid(error2, ts) / ts[-1]) if len(ts) > 1 else np.nan
    _, force = clip(t, raw["contact_force"], end)
    _, joint = clip(t, raw["alpha"], end)
    _, beta = clip(t, raw["beta"], end)
    _, tension = clip(t, raw["tension"], end)
    gap = raw["contact_distance"]
    penetration = max(0., -np.nanmin(gap)) if np.any(np.isfinite(gap)) else 0.
    return {
        "trial": trial, "method_key": method, "method": METHODS[method], "source_npz": source,
        "success": success, "primary_failure": reasons[0] if reasons else "",
        "failure_flags": " | ".join(reasons), "warning_count": int(sum(raw["warnings"])),
        "approach_grasp_s": lift_start, "lifting_s": completion - lift_start if success else None,
        "total_s": completion, "metric_window_end_s": end, "planned_end_s": float(t[-1]),
        "planned_lift_start_s": lift_plan if np.isfinite(lift_plan) else None,
        "hover_departure_s": float(raw["hover_departure_s"]) if np.isfinite(raw["hover_departure_s"]) else None,
        "com_rmse_mm": 1000 * rmse if np.isfinite(rmse) else None,
        "crossing_radial_mm": 1000 * np.linalg.norm(crossing["disk_relative"][1:]) if crossing else None,
        "crossing_time_s": crossing["time"] if crossing else None,
        "crossing_left_s": crossing["left_time"] if crossing else None,
        "crossing_right_s": crossing["right_time"] if crossing else None,
        "crossing_disk_y_mm": 1000 * crossing["disk_relative"][1] if crossing else None,
        "crossing_disk_z_mm": 1000 * crossing["disk_relative"][2] if crossing else None,
        "crossing_tip_vx_mps": crossing["velocity"][0] if crossing else None,
        "first_hook_contact_s": float(t[i]) if i is not None else None,
        "first_contact_tip_vx_mps": raw["tip_vel"][i, 0] if i is not None else None,
        "first_contact_com_vx_mps": raw["com_vel"][i, 0] if i is not None else None,
        "first_contact_tip_speed_mps": np.linalg.norm(raw["tip_vel"][i]) if i is not None else None,
        "peak_contact_force_N": float(np.max(np.linalg.norm(force, axis=1))),
        "peak_joint_deg": float(np.max(np.abs(np.degrees(joint)))),
        "peak_inertial_rod_deg": float(np.max(np.abs(np.degrees(beta)))),
        "min_axial_force_N": float(np.min(tension)),
        "max_penetration_full_rollout_mm": 1000 * penetration,
        "contact_fraction_after_planned_lift": contact_ratio, "contact_fraction_final": end_ratio,
        "height_target_held_final_window": height_end, "max_payload_clearance_m": float(np.max(clearance)),
        "final_payload_clearance_m": float(clearance[-1]),
    }


def aggregate(rows, keys):
    result = {"method": rows[0]["method"]}
    for key in keys:
        values = [r[key] for r in rows if r["success"] and r[key] is not None]
        result[f"{key}_mean"] = float(np.mean(values)) if values else None
        result[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        result[f"{key}_n"] = len(values)
    return result


def latex_table(path, caption, title, headers, rows, table_notes=None):
    env = "table*"
    lines = [
        f"\\begin{{{env}}}[t]", r"\centering",
        f"\\caption{{{caption}}}", f"\\label{{tab:{title}}}",
        r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    if table_notes:
        lines.append(r"\par\smallskip{\footnotesize " + table_notes + "}")
    lines.append(f"\\end{{{env}}}")
    path.write_text("\n".join(lines) + "\n")


def uncertainty(row, key, fmt=r"\({:.3f}\pm{:.3f}\)", count=False):
    n = row[f"{key}_n"]
    if n == 0:
        text = "N/A"
    elif n == 1:
        text = f"{row[f'{key}_mean']:.3f}" + r" \(\pm\) N/A"
    else:
        text = fmt.format(row[f"{key}_mean"], row[f"{key}_std"])
    return text + (f" ({n})" if count else "")


def paper_tables(output, by_method):
    success, task, performance = [], [], []
    for method, rows in by_method.items():
        n = sum(r["success"] for r in rows)
        success.append({"method": METHODS[method], "number_of_trials": len(rows),
                        "number_of_successful_trials": n, "success_rate_pct": 100 * n / len(rows)})
        task.append(aggregate(rows, TASK))
        performance.append(aggregate(rows, PERFORMANCE))
    for name, results in (("I_grasping_success_rate", success), ("II_task_completion_time", task),
                          ("III_grasping_performance", performance)):
        write_rows(output / f"table_{name}.csv", results)
    latex_table(output / "table_I_grasping_success_rate.tex", "Grasping Success Rate",
                "grasping_success_rate",
                ["Method", r"\shortstack{Number of\\trials}", r"\shortstack{Number of\\successful trials}",
                 r"\shortstack{Success\\rate (\%)}"],
                [[r["method"], str(r["number_of_trials"]), str(r["number_of_successful_trials"]),
                  f"{r['success_rate_pct']:.1f}"] for r in success])
    latex_table(output / "table_II_task_completion_time.tex", "Task Completion Time",
                "task_completion_time",
                ["Method", r"\shortstack{Approach and\\grasping time (s)}", r"\shortstack{Lifting\\time (s)}",
                 r"\shortstack{Total task\\time (s)}"],
                [[r["method"], *[uncertainty(r, key, fmt=r"\({:.4f}\pm{:.4f}\)") for key in TASK]] for r in task],
                r"Mean \(\pm\) sample standard deviation over successful trials.")
    latex_table(output / "table_III_grasping_performance.tex", "Comparison of Grasping Performance",
                "grasping_performance",
                ["Method", r"\shortstack{CoM tracking\\RMSE (mm)}",
                 r"\shortstack{Radial error at target-plane\\crossing (mm) (\(n\))}",
                 r"\shortstack{Peak contact\\force (N)}", r"\shortstack{Peak joint\\angle (deg)}"],
                [[r["method"], *[uncertainty(r, key, count=key == "crossing_radial_mm") for key in PERFORMANCE]]
                 for r in performance],
                r"Mean \(\pm\) sample standard deviation over successful trials. "
                r"\(n\) is the number of successful trials with a target-plane crossing.")
    return success, task, performance


def save_columns(path, columns):
    np.savetxt(path, np.column_stack(list(columns.values())), delimiter=",",
               header=",".join(columns), fmt="%.17g", comments="")


def paper_figures(output, nominal, target):
    plt.style.use("default")

    def begin(xlabel, ylabel):
        fig, ax = plt.subplots()
        ax.set(xlabel=xlabel, ylabel=ylabel)
        return fig, ax

    def finish(stem, fig, ax, legend=True):
        if legend:
            ax.legend()
        for ext in ("pdf", "png"):
            fig.savefig(output / f"{stem}.{ext}")
        plt.close(fig)

    raw = read_npz(PHASE24 / "tracking/d0.75_a0_HT-PVA.npz")
    duration = read_npz(archived_file("ht", "command"))["time"][-1]
    precontact = raw["time"] <= duration + 1e-12
    t = raw["time"][precontact]
    fig, ax = begin("Time (s)", r"Acceleration (m/s$^2$)")
    data = {"time_s": t}
    for i, axis in ((0, "x"), (2, "z")):
        for point, key in (("Rod end", "end_acc"), ("Hook tip", "tip_acc")):
            series = raw[key][precontact, i]
            ax.plot(t, series, label=f"{point}, {axis}")
            data[f"{key}_{axis}_mps2"] = series
    save_columns(output / "figure_A_acceleration.csv", data)
    finish("figure_A_acceleration", fig, ax)

    eps = 0.27400455
    stab = np.genfromtxt(STAGE2 / "d0.75_reference.csv", names=True, delimiter=",")
    t = stab["time_s"]
    margin = eps * stab["k_p_per_s2"] - .5 * stab["k_p_dot_per_s3"]
    np.testing.assert_allclose(margin, stab["lyapunov_margin_per_s3"], rtol=0, atol=1e-12)
    fig, ax = begin("Time (s)", r"Lyapunov margin (s$^{-3}$)")
    ax.plot(t, margin)
    ax.axhline(0, color=".4", linestyle="--")
    save_columns(output / "figure_B_lyapunov_margin.csv", {"time_s": t, "lyapunov_margin_per_s3": margin})
    finish("figure_B_lyapunov_margin", fig, ax, legend=False)

    fig, ax = begin("x (m)", "z (m)")
    trajectories = []
    for method, data in nominal.items():
        x, _, z = data["tip"].T
        inside = np.flatnonzero(x >= target[0] - .10)
        if not len(inside):
            continue
        start = inside[0]
        later = np.flatnonzero(x[start:] > target[0] + .10)
        end = start + later[0] + 1 if len(later) else len(x)
        ax.plot(x[start:end], z[start:end], label=METHODS[method])
        trajectories.extend({"method": METHODS[method], "time_s": t, "x_m": a, "z_m": b,
                             "target_plane_x_m": target[0], "target_center_z_m": target[2]}
                            for t, a, b in zip(data["time"][start:end], x[start:end], z[start:end]))
    ax.axvline(target[0], color=".4", linestyle="--", label="Target plane")
    ax.plot(target[0], target[2], color="black", marker="o", linestyle="none", label="Target center")
    write_rows(output / "figure_C_hook_tip_trajectory.csv", trajectories)
    finish("figure_C_hook_tip_trajectory", fig, ax)

    for stem, ylabel, quantity, measure in (
            ("figure_D_contact_force", "Force (N)", "contact_force_N",
             lambda data: np.linalg.norm(data["contact_force"], axis=1)),
            ("figure_E_joint_angle", "Joint angle (deg)", "joint_angle_deg",
             lambda data: np.degrees(data["alpha"]))):
        fig, ax = begin("Time (s)", ylabel)
        rows = []
        for method, data in nominal.items():
            t, signal = data["time"], measure(data)
            ax.plot(t, signal, label=METHODS[method])
            rows.extend({"method": METHODS[method], "time_s": tt, quantity: v} for tt, v in zip(t, signal))
        write_rows(output / f"{stem}.csv", rows)
        finish(stem, fig, ax)


def one_row(path, predicate):
    matches = [r for r in read_rows(path) if predicate(r)]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous archived row in {path}")
    return matches[0]


def write_report(output, success, task, performance, by_method, nominal):
    def fmt(row, key, precision=3):
        n = row[f"{key}_n"]
        if not n:
            return "N/A"
        mean = row[f"{key}_mean"]
        return f"{mean:.{precision}f} ± {row[f'{key}_std']:.{precision}f}" if n > 1 else f"{mean:.{precision}f}（n=1）"

    failure_text = {
        "incomplete numerical rollout": "数值积分提前中止",
        "hover alignment timeout": "悬停对准超时",
        "no hook-to-hook contact": "未检测到钩间承载接触",
        "height not reached": "未达到载荷高度门槛",
        "height not held through final window": "达到高度后未持续保持至确认窗口",
        "insufficient sustained contact in lift window": "计划起吊后的前 2 s 接触占比不足",
        "final contact lost or intermittent": "末段丢失接触或接触间断",
        "no lift window": "无起吊窗口",
    }
    phase24 = one_row(PHASE24 / "tracking_summary.csv", lambda x: x["case"] == "d0.75_a0_HT-PVA")
    stability = one_row(STAGE1 / "summary.csv", lambda x: x["distance_m"] == "0.75")
    eq = one_row(STAGE2 / "summary.csv",
                 lambda x: x["distance_m"] == "0.75" and x["case"] == "zero" and x["model"] == "M3")
    margin = one_row(STAGE2 / "distance_summary.csv", lambda x: x["distance_m"] == "0.75")
    lines = [
        "# 论文最终仿真实验｜0.75 m",
        "",
        "正式统计来自 50 组配对初态。三种方法均使用 Phase 2.4 刚体模型、0.0608 kg 载荷、"
        "半径 14.698 mm 的目标圆域、5 ms 钩间接触时间常数、0.5 ms 物理步长和 10 ms 控制周期。"
        "两条动态参考直接读取 Phase 2.4，名义终端速度为 1.50 m/s、加速度为零。"
        "对 CoM 方法，终端条件施加于其规划对象质心，实际钩尖速度以逐次测量为准。"
        "随机样本作用于初始状态，三种方法使用同一实际初态和同一载荷初态；各自采用固定名义参考。"
        "位置各轴均匀分布 ±10 mm，线速度各轴 ±0.03 m/s，俯仰 ±2°，被动关节角 ±3°。"
        "使用既有扰动协议和根种子 20261110，运行前保存了 50 组子种子和完整样本。",
        "",
        "悬停基线到达 Phase 1 几何验证路径的入口后停住。实际钩尖距对准点不大于 5 mm、速度不大于 "
        "0.03 m/s 时，在第一个满足条件的控制时刻出发，经圆心插入并竖向就位。"
        "横向插入和竖向就位采用各自限速的五次多项式，悬停对准最多允许 2 s。"
        "就位后采用相同的 3 s 五次起吊生成器，终点与存档 CoM 方法相同，"
        "从其自己的抓取末态连接。两条动态方法保留各自原起吊参考。",
        "",
        "## 成功判据与统计区间",
        "",
        "任务从第一帧控制更新计时。箱底离地 0.10 m 是统一的任务高度，采用既有论文场景中用于识别载荷"
        "抬升的物理高度标记，和无人机参考上升 1 m 属于不同的量。沿用 Phase 2.4 的接触占比筛选，"
        "计划起吊开始后前 2 s 的钩间接触比例至少 80%，最终 0.5 s 超过 80%，且最终窗口箱底持续高于"
        "或等于任务高度。任务完成时刻是最终连续抬升段首次达到 0.10 m 的时刻，阈值时间由相邻物理步"
        "线性插值。最后确认用来判定是否成功，确认窗口不额外加到已达到高度的完成时间上。"
        "接近与抓取计时从开始到最终连续离地段的 1 mm 箱底阈值，包含悬停、对准、等待及挂接，"
        "此后至 0.10 m 阈值记为起吊时间。",
        "",
        "成功试验的性能和计时采用均值与样本标准差。CoM 三维位置 RMSE 为从任务起点到完成时刻的"
        "时间加权误差，接触力峰值和被动关节角绝对峰值取相同区间。接触力为机载系统作用于载荷的"
        "世界系接触合力模，地面反力单独存档。目标平面径向误差使用实际运动的载荷局部目标平面，"
        "取钩尖第一次由负到非负穿越的插值径向距离。首次物理接触单独记录。"
        "没有穿越时径向误差为空，论文表显示 N/A 或只统计有效样本，并给出 n。"
        "失败试验的诊断按同样的指标定义保留至各自完整计划结束、对准超时或数值中止时刻。",
        "",
        "## 批量结果",
        "",
    ]
    for result, times, perf in zip(success, task, performance):
        method = next(key for key, name in METHODS.items() if name == result["method"])
        rows = by_method[method]
        failures = Counter(r["primary_failure"] for r in rows if not r["success"])
        detail = "；".join(f"{failure_text[key]} {value} 次" for key, value in failures.items())
        n, count = result["number_of_successful_trials"], result["number_of_trials"]
        line = (f"- **{result['method']}** 成功 {n}/{count}（{result['success_rate_pct']:.1f}%）。"
                f"平均总时间 {fmt(times, 'total_s', 4)} s，接近与抓取 {fmt(times, 'approach_grasp_s', 4)} s，"
                f"起吊 {fmt(times, 'lifting_s', 4)} s。"
                f"CoM RMSE 为 {fmt(perf, 'com_rmse_mm')} mm，"
                f"平面径向误差 {fmt(perf, 'crossing_radial_mm')} mm"
                f"（有效成功样本 {perf['crossing_radial_mm_n']}/{n}），"
                f"接触力峰值 {fmt(perf, 'peak_contact_force_N')} N，"
                f"被动关节角峰值 {fmt(perf, 'peak_joint_deg')}°。")
        if failures:
            line += f"按首个失败标记归类，{detail}。全部并存标记见逐次记录。"
        lines.append(line)
    a, b = by_method["com"], by_method["ht"]
    com_only = sum(x["success"] and not y["success"] for x, y in zip(a, b))
    ht_only = sum(y["success"] and not x["success"] for x, y in zip(a, b))
    timed_out = [x for x in by_method["hover"] if x["primary_failure"] == "hover alignment timeout"]
    pre_gate_contacts = sum(x["hover_contact_before_alignment_gate"] for x in timed_out)
    separate = sum(x["hover_gate_position_reached"] and x["hover_gate_speed_reached"]
                   and not x["hover_gate_both_reached"] for x in timed_out)
    force_drop = 100 * (1 - performance[2]["peak_contact_force_N_mean"] / performance[1]["peak_contact_force_N_mean"])
    angle_drop = 100 * (1 - performance[2]["peak_joint_deg_mean"] / performance[1]["peak_joint_deg_mean"])
    extra_time = task[2]["total_s_mean"] - task[1]["total_s_mean"]
    lines.extend((
        "",
        f"动态方法的 50 个配对样本中，只有 CoM 成功的有 {com_only} 组，只有 Hook tip 成功的有 {ht_only} 组。"
        f"在本组工况中，Hook tip 的平均峰值接触力低 {force_drop:.1f}%，"
        f"平均峰值关节角低 {angle_drop:.1f}%，平均总时间长 {extra_time:.3f} s，"
        "CoM 跟踪 RMSE 和过目标平面径向误差均较大。"
        "表 II–III 是各方法自己的成功子样本统计，不能解释为只在共同成功样本上的配对差。",
        "",
        f"{len(timed_out)} 次悬停超时中，{pre_gate_contacts} 次在进入正式对准检查窗口前已发生钩间接触。"
        f"{separate} 次曾分别达到位置和速度容差，但二者在任何一个检查时刻都未同时满足。"
        "这说明该项比较受本次 CoM 接近轨迹的被动钩尖摆动及对准策略影响，"
        "悬停组的成功率不宜外推至采用其他策略的悬停抓取。",
        "",
        "图 C–E 使用同一无扰动初始状态，分别复用两条 Phase 2.4 动态记录，并补跑一条悬停记录。"
        "这三条名义运行不计入 50 组成功率。图 C 标示静止载荷的初始目标中心和平面，"
        "轨迹沿 x 取目标附近的连续区间。图 D–E 保留完整记录和统一任务时钟。",
    ))
    for row in nominal:
        result = "成功" if row["success"] else f"未成功（{failure_text[row['primary_failure']]}）"
        lines.append(f"- 默认工况 {row['method']} {result}。")
    lines.extend((
        "",
        "## 引用既有稳定性结果",
        "",
        f"- 无接触 HT-PVA 接近段的 \(\|a_H-a_E\|\) RMS 和峰值分别为 "
        f"{float(phase24['acc_gap_rms']):.4f} 和 {float(phase24['acc_gap_peak']):.4f} m/s²。"
        f"相对 \(\|a_E+ge_z\|\) 的 RMS 和峰值为 {float(phase24['relative_acc_gap_pct_rms']):.3f}% "
        f"和 {float(phase24['relative_acc_gap_pct_peak']):.3f}%。",
        f"- 最小参考轴向拉力 {1000 * float(stability['min_t_d_n']):.4f} mN，"
        f"最小恢复系数 \(k_p={float(stability['min_k_p_per_s2']):.5f}\,\mathrm{{s^{{-2}}}}\)。"
        f"常数 \(\epsilon\) 可行开区间为 "
        f"({float(stability['epsilon_open_lower_per_s']):.7f}, "
        f"{float(stability['epsilon_open_upper_per_s']):.7f}) s⁻¹。"
        f"固定 \(\epsilon=0.27400455\) s⁻¹ 时，图 B 存档节点最小裕量 "
        f"{float(margin['min_margin_on_archive_per_s3']):.5f} s⁻³。",
        f"- 参考动力学残差 RMS 为 {float(margin['rho_rms_rad_per_s2']):.5f} rad/s²。"
        f"等效非线性模型在零初始误差下的杆角 RMS / 峰值为 {float(eq['angle_rms_deg']):.3f}° / "
        f"{float(eq['angle_abs_peak_deg']):.3f}°，钩尖几何误差 RMS / 峰值为 "
        f"{float(eq['tip_rms_mm']):.3f} / {float(eq['tip_peak_mm']):.3f} mm。",
        "",
        "这些结果限定于给定参考轨迹的预接触等效模型。完整刚体闭环和接触过程的渐近稳定性不在结论范围内。",
        "",
        "## 文件与复现",
        "",
        "- Table I [CSV](table_I_grasping_success_rate.csv) · [LaTeX](table_I_grasping_success_rate.tex)",
        "- Table II [CSV](table_II_task_completion_time.csv) · [LaTeX](table_II_task_completion_time.tex)",
        "- Table III [CSV](table_III_grasping_performance.csv) · [LaTeX](table_III_grasping_performance.tex)",
        "- Figure A [PDF](figure_A_acceleration.pdf) · [PNG](figure_A_acceleration.png) · [CSV](figure_A_acceleration.csv)",
        "- Figure B [PDF](figure_B_lyapunov_margin.pdf) · [PNG](figure_B_lyapunov_margin.png) · [CSV](figure_B_lyapunov_margin.csv)",
        "- Figure C [PDF](figure_C_hook_tip_trajectory.pdf) · [PNG](figure_C_hook_tip_trajectory.png) · [CSV](figure_C_hook_tip_trajectory.csv)",
        "- Figure D [PDF](figure_D_contact_force.pdf) · [PNG](figure_D_contact_force.png) · [CSV](figure_D_contact_force.csv)",
        "- Figure E [PDF](figure_E_joint_angle.pdf) · [PNG](figure_E_joint_angle.png) · [CSV](figure_E_joint_angle.csv)",
        "- [冻结协议](protocol.json) · [配对随机样本](paired_samples.csv) · [逐次试验指标与失败记录](trials.csv) · "
        "[名义工况指标](nominal_metrics.csv) · [完整状态、控制、参考和接触原始 NPZ](raw/)",
        "- [实验脚本](../../run_paper_final_grasping.py) · [表格、论文图和报告脚本](../../export_paper_final_grasping.py)",
        "",
        "LaTeX 表格使用 booktabs，Overleaf 导言区需有 \u0060\\usepackage{booktabs}\u0060。"
        "运行以下命令可在新目录复现。仅重导出现有结果时执行最后一行并指向已有输出目录。",
        "",
        "~~~bash",
        'out=tests/results/paper_final_grasping_reproduced',
        'PYTHONPATH=.. /home/sx/hook_env/bin/python tests/run_paper_final_grasping.py prepare --output "$out"',
        'PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/sx/hook_env/bin/python tests/run_paper_final_grasping.py run --output "$out" --workers 12',
        'PYTHONPATH=.. /home/sx/hook_env/bin/python tests/export_paper_final_grasping.py --output "$out"',
        "~~~",
    ))
    (output / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output
    protocol = json.loads((output / "protocol.json").read_text())
    if protocol["source_files"] != protocol_inputs():
        raise ValueError("Frozen source hash changed")
    rows = read_rows(output / "paired_samples.csv")
    assert len(rows) == TRIALS
    initial_target = np.asarray(protocol["target_center_m"])
    hover_target = initial_target + [read_npz(GEOMETRY_SOURCE)["passage_offset"][0], 0., 0.]
    by_method = {m: [] for m in METHODS}
    for sample in rows:
        trial = int(sample["trial"])
        common_initial = None
        for method in METHODS:
            filename = f"trial_{trial:02d}_{method}.npz"
            raw = read_npz(output / "raw" / filename)
            initial = tuple(raw[key] for key in ("initial_qpos", "initial_qvel", "initial_ctrl"))
            if common_initial is None:
                common_initial = initial
            for a, b in zip(common_initial, initial):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(np.diff(raw["time"]), STEP, atol=1e-11, rtol=0)
            result = trial_metrics(raw, trial, method, filename)
            by_method[method].append({**result, **alignment_diagnostics(raw, hover_target),
                                      "child_seed": sample["child_seed"]})
    write_rows(output / "trials.csv", [t for rows in by_method.values() for t in rows])

    baseline = {}
    nominal = []
    for method in METHODS:
        filename = f"nominal_{method}.npz"
        path = output / "raw" / filename
        if method in ARCHIVED_METHODS:
            source = archived_file(method, "dynamic")
            if not path.exists():
                shutil.copy2(source, path)
            if sha256(source) != sha256(path):
                raise ValueError("Representative archive was altered")
        raw = read_npz(path)
        if method in ARCHIVED_METHODS:
            raw = annotate_nominal(raw, method)
        if baseline:
            np.testing.assert_array_equal(raw["qpos"][0], baseline["hover"]["qpos"][0])
            np.testing.assert_array_equal(raw["qvel"][0], baseline["hover"]["qvel"][0])
        baseline[method] = raw
        nominal.append({**trial_metrics(raw, 0, method, filename), **alignment_diagnostics(raw, hover_target)})
    write_rows(output / "nominal_metrics.csv", nominal)
    success, task, performance = paper_tables(output, by_method)
    paper_figures(output, baseline, protocol["target_center_m"])
    write_report(output, success, task, performance, by_method, nominal)
    print(json.dumps(success, indent=2))


if __name__ == "__main__":
    main()
