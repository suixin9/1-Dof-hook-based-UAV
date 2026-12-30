"""Build the self-contained image pack for the master's opening report.

This script only copies existing figures, composes existing A3 snapshots, and
draws conceptual diagrams.  It does not run MuJoCo or alter experiment data.
"""

from __future__ import annotations

import csv
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patches
from matplotlib.path import Path as MplPath
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "quadcopter_hook_onedof"
RESULTS = PKG / "tests" / "results"
OUT = ROOT / "opening_report_materials"

DIR01 = OUT / "01_研究背景与系统结构"
DIR02 = OUT / "02_前期研究基础"
DIR03 = OUT / "03_关键实验结果"
DIR04 = OUT / "04_新绘制的研究方案图"
DIR05 = OUT / "05_备用图片"

FONT_REGULAR = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FONT_BOLD = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")

BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#E69F00"
RED = "#D55E00"
SKY = "#56B4E9"
GREY = "#666666"
LIGHT_GREY = "#F2F4F5"
INK = "#263238"


@dataclass(frozen=True)
class Asset:
    code: str
    title: str
    source: str
    destination: str
    experiment: str
    provenance: str
    purpose: str
    word_location: str
    ppt_location: str
    limitation: str
    main: bool = True


def setup_style() -> None:
    # Matplotlib 3.5 identifies the SC-capable TTC by its first family name (JP).
    # The glyph coverage is shared and includes Simplified Chinese.
    font_manager.fontManager.addfont(str(FONT_REGULAR))
    font_manager.fontManager.addfont(str(FONT_BOLD))
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_vector_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def copy_png(source: Path, destination: Path, minimum_width: int = 2000) -> None:
    """Copy a PNG, only enlarging a copy when it is slightly below 2000 px."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image.load()
        if image.width >= minimum_width:
            shutil.copy2(source, destination)
            return
        scale = minimum_width / image.width
        resized = image.resize(
            (minimum_width, round(image.height * scale)), Image.Resampling.LANCZOS
        )
        resized.save(destination, optimize=True)


def rounded_box(ax, xy, width, height, text, fc, ec=INK, fontsize=14,
                linestyle="-", linewidth=1.8, weight="normal"):
    box = patches.FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=linewidth,
        linestyle=linestyle,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=INK,
        weight=weight,
    )
    return box


def arrow(ax, start, end, color=INK, width=1.8, style="-|>", linestyle="-"):
    patch = patches.FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=16,
        linewidth=width,
        color=color,
        linestyle=linestyle,
        shrinkA=3,
        shrinkB=3,
    )
    ax.add_patch(patch)
    return patch


def draw_quadrotor(ax, x, z, scale=1.0):
    ax.plot([x - 0.12 * scale, x + 0.12 * scale], [z, z], color=INK, lw=4)
    ax.add_patch(patches.FancyBboxPatch(
        (x - 0.045 * scale, z - 0.025 * scale),
        0.09 * scale,
        0.05 * scale,
        boxstyle="round,pad=0.01",
        facecolor=SKY,
        edgecolor=BLUE,
        linewidth=2,
    ))
    for dx in (-0.12, 0.12):
        ax.add_patch(patches.Ellipse(
            (x + dx * scale, z + 0.015 * scale),
            0.12 * scale,
            0.02 * scale,
            facecolor="none",
            edgecolor=GREY,
            linewidth=2,
        ))


def draw_hook(ax, points, color=BLUE, linewidth=8, alpha=1.0):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=linewidth, alpha=alpha,
            solid_capstyle="round", solid_joinstyle="round")


def figure_d1() -> None:
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("无源挂钩动态捕获的关键难点", fontsize=27, weight="bold", pad=18)

    draw_quadrotor(ax, 0.40, 0.82, 1.35)
    ax.text(0.40, 0.93, "四旋翼机体", ha="center", fontsize=16, color=INK)
    hinge = (0.40, 0.755)
    ax.add_patch(patches.Circle(hinge, 0.018, fc="white", ec=INK, lw=2.5, zorder=5))
    ax.text(0.27, 0.73, "1-DoF 无源关节", fontsize=14, color=INK)
    rod_end = (0.50, 0.38)
    ax.plot([hinge[0], rod_end[0]], [hinge[1], rod_end[1]], color=GREEN, lw=8,
            solid_capstyle="round")
    draw_hook(ax, [(0.50, 0.38), (0.55, 0.32), (0.65, 0.32),
                   (0.71, 0.38), (0.69, 0.44)], BLUE, 9)
    ax.text(0.34, 0.54, "40 cm 连接杆", rotation=75, ha="center", fontsize=14,
            color=GREEN)
    ax.text(0.61, 0.27, "无人机挂钩", ha="center", fontsize=15, color=BLUE)

    # Actual and estimated payload-hook poses.
    draw_hook(ax, [(0.84, 0.20), (0.82, 0.33), (0.77, 0.41),
                   (0.70, 0.44), (0.66, 0.41)], ORANGE, 10)
    ax.add_patch(patches.Rectangle((0.68, 0.08), 0.34, 0.11,
                                   facecolor="#FFF3D6", edgecolor=ORANGE, lw=2))
    ax.text(0.85, 0.125, "目标载荷", ha="center", va="center", fontsize=15)

    draw_hook(ax, [(1.08, 0.23), (1.06, 0.36), (1.12, 0.47),
                   (1.24, 0.49), (1.31, 0.42)], GREY, 5, 0.55)
    ax.text(1.20, 0.57, "估计位置", ha="center", fontsize=14, color=GREY)
    ax.text(0.78, 0.57, "真实位置", ha="center", fontsize=14, color=ORANGE)
    arrow(ax, (1.15, 0.62), (0.86, 0.62), RED, 2.2)
    ax.text(1.00, 0.68, r"目标位置误差  $\Delta \mathbf{p}_L$", ha="center",
            fontsize=15, color=RED)

    contact = (0.705, 0.405)
    ax.add_patch(patches.Circle(contact, 0.014, fc=RED, ec="white", lw=1.5, zorder=8))
    ax.text(0.55, 0.49, "实际首次接触点", fontsize=14, color=RED)
    arrow(ax, contact, (0.82, 0.51), BLUE, 2.7)
    arrow(ax, contact, (0.83, 0.35), ORANGE, 2.7)
    ax.text(0.83, 0.53, r"法向 $\mathbf{n},\ v_n$", fontsize=14, color=BLUE)
    ax.text(0.84, 0.33, r"切向 $\mathbf{t},\ v_t$", fontsize=14, color=ORANGE)

    arc = patches.Arc(hinge, 0.24, 0.24, angle=0, theta1=270, theta2=296,
                      color=GREEN, lw=2.5)
    ax.add_patch(arc)
    ax.text(0.48, 0.68, r"$\alpha$", fontsize=20, color=GREEN)
    ax.plot([hinge[0], hinge[0]], [0.63, hinge[1]], color=GREY, lw=1.5, ls="--")

    rounded_box(
        ax,
        (0.26, 0.01),
        1.08,
        0.075,
        "机体轨迹跟踪准确  ≠  真实接触位置、法向、相对速度与挂钩相位准确",
        "#EDF6FA",
        ec=BLUE,
        fontsize=17,
        weight="bold",
    )
    ax.text(1.53, 0.03, "概念示意，不代表实验数据", ha="right", fontsize=10,
            color=GREY)
    save_vector_figure(fig, DIR04 / "13_D1_contact_challenge_schematic")


def draw_stage_hook(ax, stage: int):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Drone hook is fixed; payload hook shifts upward/inward through the stages.
    draw_hook(ax, [(0.28, 0.85), (0.36, 0.68), (0.35, 0.48),
                   (0.45, 0.37), (0.63, 0.38), (0.69, 0.48)], BLUE, 10)
    payloads = {
        1: [(0.73, 0.18), (0.72, 0.37), (0.66, 0.48), (0.56, 0.52), (0.48, 0.46)],
        2: [(0.69, 0.20), (0.68, 0.40), (0.61, 0.52), (0.50, 0.55), (0.43, 0.49)],
        3: [(0.63, 0.18), (0.62, 0.39), (0.55, 0.48), (0.45, 0.47), (0.39, 0.40)],
    }
    draw_hook(ax, payloads[stage], ORANGE, 10)
    if stage == 1:
        point = (0.675, 0.48)
        ax.add_patch(patches.Circle(point, 0.018, fc=RED, ec="white", lw=1.2, zorder=5))
        arrow(ax, point, (0.57, 0.63), BLUE, 2.3)
        arrow(ax, point, (0.78, 0.57), ORANGE, 2.3)
        ax.text(0.43, 0.66, r"$v_n$", color=BLUE, fontsize=17)
        ax.text(0.79, 0.58, r"$v_t$", color=ORANGE, fontsize=17)
    elif stage == 2:
        ax.annotate("滑移", xy=(0.50, 0.50), xytext=(0.72, 0.67), fontsize=15,
                    color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=2))
        ax.add_patch(patches.Circle((0.48, 0.48), 0.018, fc=RED, ec="white", lw=1.2))
        ax.add_patch(patches.Circle((0.60, 0.49), 0.014, fc=RED, ec="white", lw=1.2))
    else:
        point = (0.45, 0.45)
        ax.add_patch(patches.Circle(point, 0.018, fc=GREEN, ec="white", lw=1.2, zorder=5))
        arrow(ax, point, (0.45, 0.64), GREEN, 2.5)
        arrow(ax, (0.61, 0.26), (0.61, 0.10), RED, 2.5)
        ax.text(0.48, 0.65, "承载接触力", fontsize=14, color=GREEN)
        ax.text(0.64, 0.10, "重力/摆动", fontsize=14, color=RED)
    ax.annotate("开口方向", xy=(0.69, 0.48), xytext=(0.73, 0.82), fontsize=12,
                color=GREEN, arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.7))


def figure_d2() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.8))
    titles = [
        ("① 首次物理接触", "接触位置 · 法向/切向相对速度"),
        ("② 内侧进入", "接触几何变化 · 滑移 · 进入历时"),
        ("③ 持续承载", "内侧承载 · 载荷摆动 · 持续保持"),
    ]
    for index, (ax, (title, subtitle)) in enumerate(zip(axes, titles), start=1):
        draw_stage_hook(ax, index)
        ax.set_title(title, fontsize=21, color=INK, weight="bold", pad=10)
        ax.text(0.5, 0.01, subtitle, ha="center", fontsize=14, color=GREY,
                transform=ax.transAxes)
    fig.text(0.342, 0.51, "→", ha="center", va="center", fontsize=38, color=INK)
    fig.text(0.663, 0.51, "→", ha="center", va="center", fontsize=38, color=INK)
    fig.suptitle("动态捕获的三个力学阶段", fontsize=27, weight="bold", y=0.98)
    fig.text(0.5, 0.025,
             "蓝色：无人机挂钩；橙色：载荷挂钩。示意方向依据当前胶囊几何简化，实验状态见 B3。",
             ha="center", fontsize=11, color=GREY)
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.10, top=0.86, wspace=0.18)
    save_vector_figure(fig, DIR04 / "14_D2_three_mechanical_stages")


def figure_d3() -> None:
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("硕士课题总体技术路线", fontsize=27, weight="bold", pad=12)

    labels = [
        "目标位置与挂钩状态估计",
        "四旋翼—无源挂钩耦合动力学",
        "真实接触状态预测",
        "接触几何分支 + 连续状态联合描述",
        "有效内侧承载可行域",
        "接触状态约束的在线轨迹优化",
        "平滑 P/V/A 轨迹更新与闭环跟踪",
        "动态捕获与运输验证",
    ]
    ys = [0.84, 0.745, 0.65, 0.555, 0.46, 0.365, 0.27, 0.175]
    completed = {1}
    for i, (label, y) in enumerate(zip(labels, ys)):
        if i in completed:
            fc, ec = "#E5F5EE", GREEN
        elif i == 0:
            fc, ec = "#FFF5DB", ORANGE
        else:
            fc, ec = "#EAF4FA", BLUE
        rounded_box(ax, (0.34, y), 0.40, 0.062, label, fc, ec=ec, fontsize=14.5,
                    weight="bold" if i in (3, 4, 5) else "normal")
        if i < len(labels) - 1:
            arrow(ax, (0.54, y - 0.005), (0.54, ys[i + 1] + 0.068), INK, 1.7)

    rounded_box(ax, (0.035, 0.54), 0.245, 0.31,
                "已完成的研究基础\n\n✓ 动力学建模\n✓ 钩尖轨迹规划\n✓ 初步接触状态分析\n✓ 局部预测验证",
                "#E5F5EE", ec=GREEN, fontsize=14)
    rounded_box(ax, (0.77, 0.27), 0.20, 0.46,
                "拟开展的研究\n\n• 不确定状态估计\n• 混合接触状态预测\n• 承载可行域\n• 在线轨迹优化\n• 鲁棒实验验证",
                "#EAF4FA", ec=BLUE, fontsize=14)

    optional = rounded_box(
        ax,
        (0.055, 0.24),
        0.20,
        0.105,
        "可选：轻量强化学习\n自适应参数增强",
        "white",
        ec=GREY,
        fontsize=13,
        linestyle="--",
    )
    arrow(ax, (0.255, 0.292), (0.34, 0.392), GREY, 1.5, linestyle="--")

    # Feedback is routed outside the research-task box to keep the main flow clear.
    ax.plot([0.74, 0.985, 0.985], [0.206, 0.206, 0.88], color=RED, lw=2.2)
    arrow(ax, (0.985, 0.88), (0.74, 0.88), RED, 2.2)
    ax.text(0.865, 0.91, "执行状态与新观测反馈", ha="center", fontsize=12.5,
            color=RED)

    ax.text(0.157, 0.88, "研究基础", ha="center", fontsize=16, color=GREEN,
            weight="bold")
    ax.text(0.87, 0.76, "核心研究任务", ha="center", fontsize=16, color=BLUE,
            weight="bold")
    ax.text(0.50, 0.07,
            "主线：不确定目标状态 → 混合接触状态 → 有效承载约束 → 在线平滑重规划",
            ha="center", fontsize=16, color=INK, weight="bold")
    save_vector_figure(fig, DIR04 / "15_D3_master_research_route")


def figure_d4() -> None:
    fig, ax = plt.subplots(figsize=(16, 7.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("三个研究内容的递进关系", fontsize=27, weight="bold", pad=15)

    modules = [
        (0.04, BLUE, "研究内容一", "动态捕获建模\n与接触状态分析",
         "耦合动力学\n实际接触变量\n内侧承载判据"),
        (0.37, ORANGE, "研究内容二", "目标位置不确定性下的\n接触预测与在线优化",
         "分支 + 连续状态\n承载可行域\n平滑轨迹更新"),
        (0.70, GREEN, "研究内容三", "方法验证与\n自适应性能增强",
         "对照与消融\n鲁棒仿真/实物\n可选自适应模块"),
    ]
    for x, color, number, title, details in modules:
        ax.add_patch(patches.FancyBboxPatch(
            (x, 0.25), 0.26, 0.53,
            boxstyle="round,pad=0.025,rounding_size=0.035",
            facecolor="white", edgecolor=color, linewidth=3,
        ))
        ax.add_patch(patches.FancyBboxPatch(
            (x + 0.02, 0.68), 0.22, 0.075,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor=color, edgecolor=color, linewidth=1,
        ))
        ax.text(x + 0.13, 0.717, number, ha="center", va="center",
                fontsize=17, color="white", weight="bold")
        ax.text(x + 0.13, 0.575, title, ha="center", va="center",
                fontsize=18, color=INK, weight="bold", linespacing=1.4)
        ax.plot([x + 0.04, x + 0.22], [0.47, 0.47], color=color, lw=2)
        ax.text(x + 0.13, 0.365, details, ha="center", va="center",
                fontsize=14, color=GREY, linespacing=1.55)
    arrow(ax, (0.305, 0.515), (0.365, 0.515), INK, 2.5)
    arrow(ax, (0.635, 0.515), (0.695, 0.515), INK, 2.5)
    ax.text(0.335, 0.56, "状态表征", ha="center", fontsize=12, color=GREY)
    ax.text(0.665, 0.56, "方法输出", ha="center", fontsize=12, color=GREY)
    ax.text(0.50, 0.12,
            "建模与机理  →  不确定性下的方法设计  →  公平验证与性能边界",
            ha="center", fontsize=17, color=INK, weight="bold")
    save_vector_figure(fig, DIR04 / "16_D4_three_research_modules")


def compose_b3(sources=None, output_name="05_B3_dynamic_inner_entry_stages.png") -> None:
    if sources is None:
        sources = [
            RESULTS / "dynamic_inner_entry_full_horizon_20261110" /
            "seed0_dt500us_first_force_3d.png",
            RESULTS / "dynamic_inner_entry_full_horizon_20261110" /
            "seed0_dt500us_first_inner_3d.png",
            RESULTS / "dynamic_inner_entry_full_horizon_20261110" /
            "seed0_dt500us_t8.20_3d.png",
        ]
    labels = [
        "① First contact｜首次有效接触",
        "② Inner engagement｜首次进入内侧承载区域",
        "③ Sustained holding｜起吊后持续内侧承载",
    ]
    panels = []
    for source in sources:
        with Image.open(source).convert("RGB") as image:
            # Select the opening-side view.  Cropping changes presentation only.
            crop = image.crop((image.width // 2, 90, image.width - 20, image.height - 20))
            crop.thumbnail((1030, 900), Image.Resampling.LANCZOS)
            panels.append(crop.copy())
    width, height = 3300, 1180
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT_BOLD), 48)
    label_font = ImageFont.truetype(str(FONT_BOLD), 31)
    note_font = ImageFont.truetype(str(FONT_REGULAR), 23)
    title = "A3-Extended 同一次真实仿真的内侧进入过程"
    bbox = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((width - (bbox[2] - bbox[0])) / 2, 25), title, font=title_font, fill=INK)
    x_positions = [35, 1135, 2235]
    for x, panel, label in zip(x_positions, panels, labels):
        frame = Image.new("RGB", (1030, 920), "white")
        frame.paste(panel, ((1030 - panel.width) // 2, 0))
        canvas.paste(frame, (x, 125))
        bbox = draw.textbbox((0, 0), label, font=label_font)
        draw.text((x + (1030 - (bbox[2] - bbox[0])) / 2, 1045), label,
                  font=label_font, fill=INK)
        draw.rounded_rectangle((x, 115, x + 1030, 1040), radius=18,
                               outline="#D6DCE0", width=3)
    note = "Seed 0，0.5 ms；三幅图仅裁剪并并排，未移动或重构任何物理状态。"
    bbox = draw.textbbox((0, 0), note, font=note_font)
    draw.text(((width - (bbox[2] - bbox[0])) / 2, 1132), note,
              font=note_font, fill=GREY)
    canvas.save(DIR02 / output_name, optimize=True)


def build_assets() -> list[Asset]:
    assets = [
        Asset("A1", "四旋翼—1-DoF 无源挂钩系统与钩尖规划模型",
              "quadcopter_hook_onedof/tests/results/fig2_model_hook_tip_planning.png",
              "01_研究背景与系统结构/01_A1_system_structure.png",
              "第一篇论文/系统模型", "原图复制",
              "介绍四旋翼、无源关节、连接杆、挂钩与载荷，并引出钩尖规划。",
              "研究对象与系统建模", "研究对象/系统结构页",
              "二维论文示意图；物理连接杆在本项目中为 0.4 m，图内以 L 表示。"),
        Asset("A2", "无人机与载荷挂钩的实际碰撞胶囊几何",
              "quadcopter_hook_onedof/tests/results/hook_geometry_feasibility_20261110/candidate_B_3d.png",
              "01_研究背景与系统结构/02_A2_collision_capsule_geometry.png",
              "A2/A3 几何可行性校核", "原图复制",
              "说明连接段、内弯承载段、自由端、载荷挂钩和开口方向。",
              "仿真模型与接触几何", "挂钩碰撞模型页",
              "候选 B 是无明显初始穿透的静态几何构型，不是动态捕获成功率数据。"),
        Asset("B1", "已有论文的动态捕获总体框架",
              "quadcopter_hook_onedof/tests/results/fig1_dynamic_capture_overview.png",
              "02_前期研究基础/03_B1_paper_overview.png",
              "第一篇论文总体图", "原图复制",
              "概括接近、锁区进入、持续捕获与逃逸，并展示既有规划框架。",
              "前期研究工作概述", "前期研究基础总览页",
              "锁区进入不等于持续捕获；图中为第一篇论文的分析定义。"),
        Asset("B2", "COM、固定偏置、单点钩尖与捕获窗口方法对照",
              "quadcopter_hook_onedof/tests/results/phase2c_four_method_robustness.png",
              "02_前期研究基础/04_B2_planning_methods_comparison.png",
              "第一篇论文 Phase 2C", "原图等比高清导出",
              "说明钩尖规划及捕获窗口设计对持续捕获、时序、摆动和载荷指标的作用。",
              "已有钩尖规划与捕获窗口方法", "已有方法与主要结果页",
              "只代表冻结 Phase 2C 协议；接触力为仿真指标，不是已标定实物冲击力。"),
        Asset("B3", "真实动力学下的内侧进入三阶段",
              "A3-Extended 三张真实状态图（详见来源 CSV）",
              "02_前期研究基础/05_B3_dynamic_inner_entry_stages.png",
              "A3-Extended 完整任务", "原状态裁剪并排",
              "用同一次仿真的首次接触、首次内侧进入和起吊后保持说明真实过程。",
              "动态捕获过程与物理机制", "三阶段过程页",
              "Seed 0、0.5 ms 的代表性运行；不是跨种子概率统计。"),
        Asset("C1", "首次接触与内侧承载建立的接触力时序",
              "quadcopter_hook_onedof/tests/results/contact_load_b2_20261110/contact_force_timeline.png",
              "03_关键实验结果/06_C1_contact_force_timeline.png",
              "B2 接触载荷实验", "原图复制",
              "区分首次碰撞峰值与进入内侧承载附近的合力峰值及时间窗口。",
              "前期结果：接触载荷机理", "关键发现：接触载荷页",
              "力来自未实物标定的诊断接触模型，只能用于当前模型内的相对比较。"),
        Asset("C2", "真实接触点速度分解",
              "quadcopter_hook_onedof/tests/results/contact_speed_b3_narrow_20261110/contact_velocity_decomposition.png",
              "03_关键实验结果/07_C2_contact_velocity_decomposition.png",
              "B3 窄范围速度实验", "原图复制",
              "说明接触点速度由机体平动、机体旋转和无源关节旋转共同构成。",
              "前期结果：真实接触状态", "关键发现：速度耦合页",
              "局部小范围、两个种子和诊断接触模型；不能外推为全局单调关系。"),
        Asset("C3", "轨迹参数—真实接触状态归一化灵敏度",
              "quadcopter_hook_onedof/tests/results/joint_contact_state_b4_20261110/normalized_sensitivity_heatmap.png",
              "03_关键实验结果/08_C3_normalized_sensitivity.png",
              "B4 联合接触状态实验", "原图复制",
              "展示局部位置和速度修正对接触时刻、速度及挂钩状态的不同作用方向。",
              "前期结果：接触状态可控性", "关键发现：局部灵敏度页",
              "归一化条件数仅针对当前局部参数范围和固定接触分支。"),
        Asset("C4", "局部线性预测与真实仿真对照",
              "quadcopter_hook_onedof/tests/results/joint_contact_state_b4_20261110/linear_prediction_vs_simulation.png",
              "03_关键实验结果/09_C4_linear_prediction_validation.png",
              "B4 联合接触状态实验", "原图复制",
              "说明局部预测接触状态具有初步可行性。",
              "前期结果：局部预测模型", "关键发现：预测验证页",
              "只在当前九组小范围参数组合中验证，不是跨接触分支的全局模型。"),
        Asset("C5", "目标 X/Z 位置偏差敏感性",
              "quadcopter_hook_onedof/tests/results/target_position_uncertainty_c0_20261112/target_offset_sensitivity.png",
              "03_关键实验结果/10_C5_target_offset_sensitivity.png",
              "C0 目标位置偏差实验", "原图复制",
              "对比 X 偏差主要改变相位与状态、Z 偏差可能改变接触路径并失去内侧承载。",
              "前期结果：目标位置不确定性", "关键发现：位置误差页",
              "三个种子、4.8 s 短时诊断；不是完整任务成功概率。"),
        Asset("C6", "目标 Z 偏差与短时内侧承载边界",
              "quadcopter_hook_onedof/tests/results/target_z_boundary_c0b_20261112/z_capture_boundary.png",
              "03_关键实验结果/11_C6_z_capture_boundary.png",
              "C0b Z 边界辨识", "原图复制",
              "展示共同保持区间、两侧过渡带、首触分支、法向速度和接触点变化。",
              "前期结果：可行边界与研究问题", "核心证据：Z 边界页",
              "三个种子、4.8 s 短时判据；不是实物捕获成功率或完整任务概率。"),
        Asset("C7", "不同目标高度下的接触点、法向与分支分布",
              "quadcopter_hook_onedof/tests/results/target_z_boundary_c0b_20261112/contact_point_normal_map.png",
              "03_关键实验结果/12_C7_contact_branch_distribution.png",
              "C0b Z 边界辨识", "原图复制",
              "说明不同分支可保持、同一分支也可出现不同结果，支持混合状态描述。",
              "前期结果：混合接触状态", "核心发现：接触分支页",
              "geom 编号只是离散标签，不能等同于完整动力学接触模式。"),
        Asset("D1", "无源挂钩动态捕获的关键难点",
              "quadcopter_hook_onedof/tools/build_opening_report_materials.py",
              "04_新绘制的研究方案图/13_D1_contact_challenge_schematic.png",
              "研究方案", "新绘制科研示意图",
              "解释机体轨迹准确不等于真实接触状态准确。",
              "研究背景与科学问题", "科学问题/关键难点页",
              "概念示意，不表示某次仿真状态或实验测量。"),
        Asset("D2", "动态捕获的三个力学阶段",
              "quadcopter_hook_onedof/tools/build_opening_report_materials.py",
              "04_新绘制的研究方案图/14_D2_three_mechanical_stages.png",
              "研究方案", "新绘制科研示意图",
              "分解首次接触、内侧进入和持续承载阶段的主要变量。",
              "研究对象与问题分解", "力学阶段页",
              "简化几何示意；真实仿真状态应配合 B3 使用。"),
        Asset("D3", "硕士课题总体技术路线",
              "quadcopter_hook_onedof/tools/build_opening_report_materials.py",
              "04_新绘制的研究方案图/15_D3_master_research_route.png",
              "研究方案", "新绘制科研示意图",
              "区分已完成基础、拟研究任务、反馈回路和可选自适应增强。",
              "研究方案与技术路线", "技术路线核心页",
              "轻量强化学习为虚线可选模块，不是核心必经环节。"),
        Asset("D4", "三个研究内容的逻辑关系",
              "quadcopter_hook_onedof/tools/build_opening_report_materials.py",
              "04_新绘制的研究方案图/16_D4_three_research_modules.png",
              "研究方案", "新绘制科研示意图",
              "展示建模分析、预测优化、验证增强三个研究内容的递进关系。",
              "研究内容", "研究内容总览页",
              "模块为开题研究计划，不表示相关方法已全部完成。"),
        Asset("C8", "A3-Extended 完整任务全时域状态",
              "quadcopter_hook_onedof/tests/results/dynamic_inner_entry_full_horizon_20261110/full_horizon_states.png",
              "05_备用图片/17_C8_full_horizon_states.png",
              "A3-Extended 完整时域验证", "原图等比高清导出",
              "备用展示动态接触、内侧承载及后续运输阶段。",
              "仿真验证（可选附图）", "答问或备用页",
              "三个已有扰动、两种步长的冻结诊断模型结果，不代表实物标定。",
              main=False),
    ]

    copies = {
        "A1": RESULTS / "fig2_model_hook_tip_planning.png",
        "A2": RESULTS / "hook_geometry_feasibility_20261110" / "candidate_B_3d.png",
        "B1": RESULTS / "fig1_dynamic_capture_overview.png",
        "B2": RESULTS / "phase2c_four_method_robustness.png",
        "C1": RESULTS / "contact_load_b2_20261110" / "contact_force_timeline.png",
        "C2": RESULTS / "contact_speed_b3_narrow_20261110" /
        "contact_velocity_decomposition.png",
        "C3": RESULTS / "joint_contact_state_b4_20261110" /
        "normalized_sensitivity_heatmap.png",
        "C4": RESULTS / "joint_contact_state_b4_20261110" /
        "linear_prediction_vs_simulation.png",
        "C5": RESULTS / "target_position_uncertainty_c0_20261112" /
        "target_offset_sensitivity.png",
        "C6": RESULTS / "target_z_boundary_c0b_20261112" / "z_capture_boundary.png",
        "C7": RESULTS / "target_z_boundary_c0b_20261112" /
        "contact_point_normal_map.png",
        "C8": RESULTS / "dynamic_inner_entry_full_horizon_20261110" /
        "full_horizon_states.png",
    }
    for asset in assets:
        if asset.code in copies:
            copy_png(copies[asset.code], OUT / asset.destination)

    # Preserve vector versions of the two paper framework figures.
    shutil.copy2(RESULTS / "fig2_model_hook_tip_planning.pdf",
                 DIR01 / "01_A1_system_structure_vector.pdf")
    shutil.copy2(RESULTS / "fig1_dynamic_capture_overview.pdf",
                 DIR02 / "03_B1_paper_overview_vector.pdf")

    compose_b3()
    figure_d1()
    figure_d2()
    figure_d3()
    figure_d4()

    # Keep the original A3 states and the final paper evaluation as traceable backups.
    backup_files = [
        (RESULTS / "dynamic_inner_entry_full_horizon_20261110" /
         "seed0_dt500us_first_force_3d.png", "B3_source_1_first_contact.png"),
        (RESULTS / "dynamic_inner_entry_full_horizon_20261110" /
         "seed0_dt500us_first_inner_3d.png", "B3_source_2_first_inner.png"),
        (RESULTS / "dynamic_inner_entry_full_horizon_20261110" /
         "seed0_dt500us_t8.20_3d.png", "B3_source_3_sustained_holding.png"),
        (RESULTS / "fig7_independent_multispeed_evaluation.png",
         "paper_final_multispeed_evaluation.png"),
        (RESULTS / "target_position_uncertainty_c0_20261112" /
         "representative_full_horizon.png", "C0_representative_full_horizon.png"),
    ]
    for source, name in backup_files:
        copy_png(source, DIR05 / name)
    return assets


def source_rows(assets: list[Asset]) -> list[dict[str, str]]:
    rows = []
    for asset in assets:
        rows.append({
            "编号": asset.code,
            "图片名称": asset.title,
            "原始路径": asset.source,
            "新路径": asset.destination,
            "所属实验": asset.experiment,
            "原图或重绘": asset.provenance,
            "图片用途": asset.purpose,
        })
        if asset.code in {"D1", "D2", "D3", "D4"}:
            rows.append({
                "编号": asset.code + "-SVG",
                "图片名称": asset.title + "（可编辑矢量版）",
                "原始路径": asset.source,
                "新路径": str(Path(asset.destination).with_suffix(".svg")),
                "所属实验": asset.experiment,
                "原图或重绘": "新绘制 SVG",
                "图片用途": "Windows 下继续编辑或高质量印刷",
            })
    extra = [
        ("A1-PDF", "系统结构矢量原图", "tests/results/fig2_model_hook_tip_planning.pdf",
         "01_研究背景与系统结构/01_A1_system_structure_vector.pdf", "第一篇论文"),
        ("B1-PDF", "论文总览矢量原图", "tests/results/fig1_dynamic_capture_overview.pdf",
         "02_前期研究基础/03_B1_paper_overview_vector.pdf", "第一篇论文"),
        ("B3-1", "B3 原始状态：首次接触",
         "tests/results/dynamic_inner_entry_full_horizon_20261110/seed0_dt500us_first_force_3d.png",
         "05_备用图片/B3_source_1_first_contact.png", "A3-Extended"),
        ("B3-2", "B3 原始状态：首次内侧进入",
         "tests/results/dynamic_inner_entry_full_horizon_20261110/seed0_dt500us_first_inner_3d.png",
         "05_备用图片/B3_source_2_first_inner.png", "A3-Extended"),
        ("B3-3", "B3 原始状态：起吊后持续保持",
         "tests/results/dynamic_inner_entry_full_horizon_20261110/seed0_dt500us_t8.20_3d.png",
         "05_备用图片/B3_source_3_sustained_holding.png", "A3-Extended"),
        ("B2-alt", "第一篇论文最终多速度验证",
         "tests/results/fig7_independent_multispeed_evaluation.png",
         "05_备用图片/paper_final_multispeed_evaluation.png", "第一篇论文"),
        ("C5-alt", "C0 代表性完整任务",
         "tests/results/target_position_uncertainty_c0_20261112/representative_full_horizon.png",
         "05_备用图片/C0_representative_full_horizon.png", "C0"),
    ]
    for code, title, source, destination, experiment in extra:
        rows.append({
            "编号": code,
            "图片名称": title,
            "原始路径": "quadcopter_hook_onedof/" + source,
            "新路径": destination,
            "所属实验": experiment,
            "原图或重绘": "原图复制",
            "图片用途": "矢量源文件或备用/溯源",
        })
    return rows


def write_csv(assets: list[Asset]) -> None:
    rows = source_rows(assets)
    path = OUT / "图片来源清单.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_guide(assets: list[Asset]) -> None:
    lines = [
        "# 开题报告图片使用说明",
        "",
        "本目录为可独立复制到 Windows 的素材包。所有 Markdown 图片引用和来源表中的新路径均为相对路径。主图共 **16 张**，备用正文/答问图 1 张；D1–D4 同时提供 PNG 与可编辑 SVG。",
        "",
        "## 快速选图建议",
        "",
        "- 10–15 分钟答辩建议优先使用：A1、B1、B3、C2、C6、C7、D1、D3、D4。",
        "- Word 正文可进一步加入：A2、B2、C1、C3、C4、C5、D2；C8 适合附图或完整验证小节。",
        "- 接触力图只能表述为‘当前诊断接触模型下的相对载荷指标’，不得写成已标定实物冲击力。",
        "- C0/C0b 的 4.8 s 保持是短时诊断，不得写成完整任务或实物成功率。",
        "",
        "## 缺失素材",
        "",
        "**A3 实验平台或实物硬件照片：未找到。** 项目内没有 JPG/JPEG 实物照片，也未发现能够确认属于本项目硬件的 PNG 照片，因此本素材包没有生成或借用替代照片。答辩前如取得真实照片，可放入 `01_研究背景与系统结构/` 并在来源表补记拍摄者、日期和硬件版本。",
        "",
        "## 逐图说明",
        "",
    ]
    for asset in assets:
        rel = asset.destination.replace("\\", "/")
        lines += [
            f"### {asset.code}　{asset.title}",
            "",
            f"![{asset.code} {asset.title}]({rel})",
            "",
            f"- 文件名：`{Path(asset.destination).name}`",
            f"- 图片内容：{asset.purpose}",
            f"- 来源实验或源文件：{asset.experiment}；`{asset.source}`",
            f"- 对应结论：{asset.purpose}",
            f"- Word 推荐位置：{asset.word_location}",
            f"- PPT 推荐页面：{asset.ppt_location}",
            f"- 必须说明的限制：{asset.limitation}",
            "",
        ]
    lines += [
        "## 文件完整性与编辑说明",
        "",
        "- D1–D4 的 SVG 为原生矢量图，内部无外链图片；在 PowerPoint、Inkscape 或 Illustrator 中可继续编辑。",
        "- A1、B1 同目录保留论文 PDF 矢量原图。B3 的三张未裁剪源图位于 `05_备用图片/`。",
        "- B3 只做了视图裁剪与横向排版，没有手工移动、旋转或重建仿真状态。",
        "- PNG 均可脱离项目目录打开；本目录不依赖原始 CSV、XML 或 Python 环境。",
        "- `图片来源清单.csv` 使用 UTF-8 BOM，便于 Windows Excel 正确显示中文。",
        "",
    ]
    (OUT / "图片使用说明.md").write_text("\n".join(lines), encoding="utf-8")


def create_index(assets: list[Asset]) -> None:
    selected = [asset for asset in assets if asset.main]
    columns, rows = 4, math.ceil(len(selected) / 4)
    cell_w, cell_h = 900, 570
    header_h = 155
    canvas = Image.new("RGB", (columns * cell_w, header_h + rows * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT_BOLD), 56)
    label_font = ImageFont.truetype(str(FONT_BOLD), 29)
    sub_font = ImageFont.truetype(str(FONT_REGULAR), 21)
    title = "硕士开题报告核心图片素材索引"
    bbox = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((canvas.width - (bbox[2] - bbox[0])) / 2, 28), title,
              font=title_font, fill=INK)
    draw.text((canvas.width / 2, 105), "16 张主图｜按 A1–D4 编号查找",
              font=sub_font, fill=GREY, anchor="mm")
    for i, asset in enumerate(selected):
        row, col = divmod(i, columns)
        x0, y0 = col * cell_w, header_h + row * cell_h
        draw.rounded_rectangle((x0 + 14, y0 + 12, x0 + cell_w - 14, y0 + cell_h - 12),
                               radius=18, outline="#D6DCE0", width=3, fill="white")
        with Image.open(OUT / asset.destination).convert("RGB") as image:
            image.thumbnail((cell_w - 60, cell_h - 135), Image.Resampling.LANCZOS)
            px = x0 + (cell_w - image.width) // 2
            py = y0 + 32 + (cell_h - 135 - image.height) // 2
            canvas.paste(image, (px, py))
        label = f"{asset.code}  {asset.title}"
        if len(label) > 28:
            label = label[:27] + "…"
        bbox = draw.textbbox((0, 0), label, font=label_font)
        draw.text((x0 + (cell_w - (bbox[2] - bbox[0])) / 2, y0 + cell_h - 82),
                  label, font=label_font, fill=INK)
        draw.text((x0 + cell_w / 2, y0 + cell_h - 42), asset.experiment,
                  font=sub_font, fill=GREY, anchor="mm")
    canvas.save(OUT / "图片素材索引.png", optimize=True)


def validate(assets: list[Asset]) -> None:
    expected = [OUT / asset.destination for asset in assets]
    expected += [
        DIR04 / "13_D1_contact_challenge_schematic.svg",
        DIR04 / "14_D2_three_mechanical_stages.svg",
        DIR04 / "15_D3_master_research_route.svg",
        DIR04 / "16_D4_three_research_modules.svg",
        OUT / "图片素材索引.png",
        OUT / "图片来源清单.csv",
        OUT / "图片使用说明.md",
    ]
    missing = [path for path in expected if not path.exists() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing generated assets: {missing}")
    for path in OUT.rglob("*.png"):
        with Image.open(path) as image:
            image.verify()
    for path in OUT.rglob("*.svg"):
        text = path.read_text(encoding="utf-8")
        if "<svg" not in text or "xlink:href=\"file:" in text:
            raise RuntimeError(f"Invalid or externally linked SVG: {path}")
    guide = (OUT / "图片使用说明.md").read_text(encoding="utf-8")
    if str(ROOT) in guide:
        raise RuntimeError("Absolute project path leaked into portable guide")


def main() -> None:
    setup_style()
    for directory in (DIR01, DIR02, DIR03, DIR04, DIR05):
        directory.mkdir(parents=True, exist_ok=True)
    assets = build_assets()
    write_csv(assets)
    write_guide(assets)
    create_index(assets)
    validate(assets)
    archive = shutil.make_archive(str(ROOT / "opening_report_materials"), "zip", ROOT,
                                  OUT.name)
    print(f"Built {len(assets)} listed PNG assets in {OUT}")
    print(f"Archive: {archive}")


if __name__ == "__main__":
    main()
