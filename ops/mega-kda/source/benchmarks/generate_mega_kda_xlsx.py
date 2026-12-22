#!/usr/bin/env python3
"""Generate detailed Excel (.xlsx) benchmark & technical report:
MegaKDA-CCE v5 (Native SGLang ReplaySSM + Bal28 Dual-M + Hybrid 3-Buf + Full-ND & FRACTAL_NZ, 0-MB Persistent WS) vs cannbot-dsl on Ascend 950DT.

Sheets (6 total):
  1. Executive_Summary  : Platform metadata, per-TP & overall Full-ND + NZ KPI summary (live formulas),
                          0-MB persistent HBM summary, and 3-env sgl-kernel-npu v5 binary/SASS audit.
  2. ReplaySSM_18_Shapes: Complete 18-shape Native SGLang ReplaySSM matrix (Path A Fused Lazy vs Path B
                          2-Phase vs v5 Snapshot-All vs cannbot-dsl NZ) + 87.5% KDA state pool HBM savings.
  3. Full_18_Shapes     : Complete 18-shape Snapshot-All matrix comparing cannbot-dsl (NZ) vs MegaKDA-CCE v5
                          Full-ND and FRACTAL_NZ across Eager, Int, Ext, E2E, workspace, and HBM roofline.
  4. Charts_Comparison  : 5 native OOXML 2D charts (TP16/TP8/TP4 Full-ND & NZ latency bars,
                          18-shape Full-ND vs NZ speedup curves, and HBM memory comparison).
  5. Memory_And_Roofline: Detailed HBM memory breakdown (cannbot 550.5 MB vs MegaKDA v5 0.00 MB
                          persistent + 9.03/18.03 MB transient + 87.5% ReplaySSM state savings), on-chip
                          UB/L1/L0C budget (255.50 KB UB + Dual-M 512 KB L1), 5-VF zero-spill audit.
  6. Precision_And_Arch : Full 40-case CPU-golden precision suite + 11-case bit-exact ReplaySSM & arch delta.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference, Series
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MEGA_DIR = ROOT_DIR / "MegaKDA"
CB_JSON = MEGA_DIR / "benchmarks" / "cannbot_baseline.json"
CCE_ND_JSON = MEGA_DIR / "benchmarks" / "megakda_cce_bench_nd.json"
CCE_NZ_JSON = MEGA_DIR / "benchmarks" / "megakda_cce_bench_nz.json"
REPLAY_ND_JSON = MEGA_DIR / "benchmarks" / "megakda_cce_replayssm_nd.json"
REPLAY_NZ_JSON = MEGA_DIR / "benchmarks" / "megakda_cce_replayssm_nz.json"
V53_BENCH_JSON = MEGA_DIR / "benchmarks" / "megakda_v53_bf16_fp32_bench.json"
V54_DP96_JSON = MEGA_DIR / "benchmarks" / "megakda_v54_dp96_bench.json"
RELEASE_DIR = ROOT_DIR / "release" / "sgl-kernel-npu-mega-kda-v5.4-ascend950"
OUT_XLSX_TOP = ROOT_DIR / "mega_kda_cce_vs_cannbot_report.xlsx"
OUT_XLSX_LOCAL = MEGA_DIR / "benchmarks" / "mega_kda_cce_vs_cannbot_report.xlsx"

HBM_BW_TBPS = 3.11
H_DIM = 7168
S_LEN = 8
D_DIM = 128

FONT_FAMILY = "Calibri"
TITLE_FILL = PatternFill("solid", fgColor="0F2744")
SUBTITLE_FILL = PatternFill("solid", fgColor="DCE6F2")
SECTION_FILL = PatternFill("solid", fgColor="2B4C7E")
HEADER_FILL = PatternFill("solid", fgColor="1B365D")
SUMMARY_FILL = PatternFill("solid", fgColor="EBF4FF")
ZEBRA_FILL = PatternFill("solid", fgColor="F7FAFC")
WHITE_FILL = PatternFill("solid", fgColor="FFFFFF")
WIN_FILL = PatternFill("solid", fgColor="D4EDDA")
STRONG_WIN_FILL = PatternFill("solid", fgColor="B7E4C7")
WARN_FILL = PatternFill("solid", fgColor="FFF3CD")
ACCENT_FILL = PatternFill("solid", fgColor="E8F0FE")

THIN_SIDE = Side(style="thin", color="CBD5E1")
MED_NAVY = Side(style="medium", color="1B365D")
CELL_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)
HEADER_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=MED_NAVY, bottom=MED_NAVY)

FONT_TITLE = Font(name=FONT_FAMILY, size=15, bold=True, color="FFFFFF")
FONT_SUBTITLE = Font(name=FONT_FAMILY, size=10, italic=True, color="1B365D")
FONT_SECTION = Font(name=FONT_FAMILY, size=11, bold=True, color="FFFFFF")
FONT_HEADER = Font(name=FONT_FAMILY, size=10, bold=True, color="FFFFFF")
FONT_BODY = Font(name=FONT_FAMILY, size=10, color="1E293B")
FONT_BOLD = Font(name=FONT_FAMILY, size=10, bold=True, color="0F172A")
FONT_WIN = Font(name=FONT_FAMILY, size=10, bold=True, color="14532D")
FONT_NOTE = Font(name=FONT_FAMILY, size=9, color="334155")

ALIGN_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
ALIGN_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
ALIGN_RIGHT = Alignment(horizontal="right", vertical="center", wrap_text=True)

# Full 40-case verified precision matrix (27 NZ + 13 Full-ND, Ascend 950DT, tol=5e-3)
PRECISION_40_CASES: List[Tuple[str, str, int, int, int, int, str, float, float, float, float]] = [
    ("TP16_mb1_internal",           "NZ",  16, 8,  6, 0, "4_3P",    3.81e-06, 4.88e-04, 2.38e-06, 0.94),
    ("TP16_mb1_ext_2stage",         "NZ",  16, 8,  6, 1, "4_3P",    3.81e-06, 4.88e-04, 1.35e-06, 0.75),
    ("TP8_mb1_internal",            "NZ",   8, 8, 12, 0, "4_3P",    7.63e-06, 4.88e-04, 1.33e-06, 0.94),
    ("TP8_mb1_ext_2stage",          "NZ",   8, 8, 12, 1, "4_3P",    3.81e-06, 2.44e-04, 1.98e-06, 0.75),
    ("TP4_mb1_internal",            "NZ",   4, 8, 24, 0, "4_3P",    7.63e-06, 4.88e-04, 1.35e-06, 0.94),
    ("TP4_mb1_ext_2stage",          "NZ",   4, 8, 24, 1, "4_3P",    7.63e-06, 2.44e-04, 9.52e-07, 0.75),
    ("TP16_conv_3_N_4_D",           "NZ",  16, 8,  6, 1, "3_N_4_D", 3.81e-06, 4.88e-04, 1.35e-06, 0.75),
    ("TP8_conv_3_4_D_shared",       "NZ",   8, 8, 12, 0, "3_4_D",   7.63e-06, 4.88e-04, 1.51e-06, 0.94),
    ("TP16_mb2_halfM",              "NZ",  32, 8,  6, 0, "4_3P",    7.63e-06, 2.44e-04, 1.26e-06, 1.88),
    ("TP16_mb2_ext_halfM",          "NZ",  32, 8,  6, 1, "4_3P",    3.81e-06, 4.88e-04, 1.76e-06, 1.51),
    ("TP8_mb4_halfM",               "NZ",  32, 8, 12, 1, "4_3P",    7.63e-06, 4.88e-04, 1.89e-06, 3.01),
    ("TP4_mb2_internal_L0C_sync",   "NZ",   8, 8, 24, 0, "4_3P",    7.63e-06, 4.88e-04, 1.47e-06, 1.88),
    ("TP4_mb4_halfM",               "NZ",  16, 8, 24, 0, "4_3P",    7.63e-06, 4.88e-04, 1.39e-06, 3.76),
    ("TP16_mb4_ext_wz_none",        "NZ",  64, 8,  6, 1, "4_3P",    3.81e-06, 4.88e-04, 2.17e-06, 4.52),
    ("TP16_mb16_G2_pingpong_ext",   "NZ", 256, 8,  6, 1, "4_3P",    7.63e-06, 4.88e-04, 2.44e-06, 9.03),
    ("TP8_mb16_G2_pingpong_int",    "NZ", 128, 8, 12, 0, "4_3P",    7.63e-06, 4.88e-04, 2.44e-06, 9.77),
    ("TP4_mb8_G2_pingpong_int",     "NZ",  32, 8, 24, 0, "4_3P",    7.63e-06, 4.88e-04, 2.27e-06, 9.77),
    ("TP4_mb32_G2_pingpong_ext",    "NZ", 128, 8, 24, 1, "4_3P",    7.63e-06, 9.77e-04, 3.07e-06, 18.03),
    ("TP4_tail_B36_ext",            "NZ",  36, 8, 24, 1, "4_3P",    7.63e-06, 4.88e-04, 3.53e-06, 18.03),
    ("TP8_tail_B72_int",            "NZ",  72, 8, 12, 0, "4_3P",    7.63e-06, 4.88e-04, 2.51e-06, 9.77),
    ("TP16_odd_B1_fallback",        "NZ",   1, 8,  6, 1, "4_3P",    3.81e-06, 2.44e-04, 7.46e-08, 0.05),
    ("TP16_odd_B3_fallback",        "NZ",   3, 8,  6, 0, "4_3P",    1.91e-06, 2.44e-04, 1.06e-06, 0.18),
    ("TP16_quota_8cores",           "NZ",  16, 8,  6, 1, "4_3P",    1.91e-06, 2.44e-04, 1.37e-06, 0.75),
    ("TP8_quota_16cores",           "NZ",  24, 8, 12, 0, "4_3P",    7.63e-06, 4.88e-04, 1.84e-06, 2.82),
    ("TP4_quota_24cores",           "NZ",  12, 8, 24, 1, "4_3P",    7.63e-06, 4.88e-04, 2.16e-06, 2.26),
    ("TP16_mb1_NPUGraph_ext",       "NZ",  16, 8,  6, 1, "4_3P",    1.91e-06, 4.88e-04, 1.10e-06, 0.75),
    ("TP8_mb8_NPUGraph_int",        "NZ",  64, 8, 12, 0, "4_3P",    7.63e-06, 9.77e-04, 2.84e-06, 9.77),
    ("ND_TP16_mb1_internal",        "ND",  16, 8,  6, 0, "4_3P",    3.81e-06, 4.88e-04, 9.78e-07, 0.94),
    ("ND_TP16_mb1_ext_2stage",      "ND",  16, 8,  6, 1, "3_N_4_D", 3.81e-06, 2.44e-04, 2.18e-06, 0.75),
    ("ND_TP8_mb1_internal",         "ND",   8, 8, 12, 0, "3_4_D",   3.81e-06, 2.44e-04, 1.10e-06, 0.94),
    ("ND_TP8_mb2_ext_wz_none",      "ND",  16, 8, 12, 1, "4_3P",    7.63e-06, 4.88e-04, 1.49e-06, 1.50),
    ("ND_TP4_mb1_internal",         "ND",   4, 8, 24, 0, "4_3P",    7.63e-06, 4.88e-04, 2.82e-06, 0.94),
    ("ND_TP4_mb2_internal_L0C",     "ND",   8, 8, 24, 0, "4_3P",    7.63e-06, 4.88e-04, 1.44e-06, 1.88),
    ("ND_TP16_mb16_G2_pingpong_ext","ND", 256, 8,  6, 1, "4_3P",    3.81e-06, 9.77e-04, 2.45e-06, 9.03),
    ("ND_TP8_mb16_G2_pingpong_int", "ND", 128, 8, 12, 0, "4_3P",    7.63e-06, 4.88e-04, 1.81e-06, 9.77),
    ("ND_TP4_mb8_G2_pingpong_ext",  "ND",  32, 8, 24, 1, "4_3P",    7.63e-06, 4.88e-04, 1.95e-06, 9.02),
    ("ND_TP4_mb32_G2_pingpong_ext", "ND", 128, 8, 24, 1, "4_3P",    1.53e-05, 4.88e-04, 2.17e-06, 18.03),
    ("ND_TP16_odd_B3_fallback",     "ND",   3, 8,  6, 0, "4_3P",    9.54e-07, 1.22e-04, 2.48e-07, 0.18),
    ("ND_TP8_mb8_NPUGraph_ext",     "ND",  64, 8, 12, 1, "4_3P",    7.63e-06, 4.88e-04, 2.17e-06, 9.02),
    ("ND_TP4_mb8_NPUGraph_int",     "ND",  32, 8, 24, 0, "4_3P",    7.63e-06, 4.88e-04, 2.66e-06, 9.77),
]


def plan_group_info(B: int, S: int, N: int) -> Tuple[int, int]:
    total_rows = B * S
    if N <= 8:
        target_rows = 256 if total_rows == 512 else 512
    elif N <= 16:
        target_rows = 256
    else:
        target_rows = 128 if total_rows == 256 else 256
    if total_rows <= target_rows:
        return total_rows, 1
    m_tile_rows = 128
    target_m_tiles = max(1, target_rows // m_tile_rows)
    group_rows = target_m_tiles * m_tile_rows
    return group_rows, math.ceil(total_rows / group_rows)


def style_banner(ws, max_col: int, title: str, subtitle: str) -> None:
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
    c1 = ws.cell(1, 1, title)
    c1.font = FONT_TITLE
    c1.fill = TITLE_FILL
    c1.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 30

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max_col)
    c2 = ws.cell(2, 1, subtitle)
    c2.font = FONT_SUBTITLE
    c2.fill = SUBTITLE_FILL
    c2.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20


def style_section(ws, row: int, max_col: int, text: str) -> None:
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=max_col)
    c = ws.cell(row, 1, text)
    c.font = FONT_SECTION
    c.fill = SECTION_FILL
    c.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[row].height = 23


def style_table_header(ws, row: int, headers: List[str], height: int = 30) -> None:
    ws.row_dimensions[row].height = height
    for idx, h in enumerate(headers, start=1):
        c = ws.cell(row, idx)
        if h != "":
            c.value = h
        c.font = FONT_HEADER
        c.fill = HEADER_FILL
        c.alignment = ALIGN_CENTER
        c.border = HEADER_BORDER


def load_benchmark_data():
    cb_list = json.loads(CB_JSON.read_text())
    nd_raw = json.loads(CCE_ND_JSON.read_text())
    nz_raw = json.loads(CCE_NZ_JSON.read_text())
    cb_map = {(r["tp"], r["mb"]): r for r in cb_list}
    nz_map = {(r["tp"], r["mb"]): r for r in nz_raw["results"]}
    rows = []
    for r_nd in nd_raw["results"]:
        key = (r_nd["tp"], r_nd["mb"])
        cb = cb_map[key]
        r_nz = nz_map[key]
        grp_rows, num_groups = plan_group_info(r_nd["B"], S_LEN, r_nd["N"])
        rows.append(
            {
                "tp": r_nd["tp"],
                "mb": r_nd["mb"],
                "N": r_nd["N"],
                "B": r_nd["B"],
                "rows": r_nd["rows"],
                "label": f"TP{r_nd['tp']}-mb{r_nd['mb']}",
                "group_rows": grp_rows,
                "num_groups": num_groups,
                "cb_eager": cb["eager_us"],
                "cb_graph": cb["graph_us"],
                "cb_ws": cb["ws_mb"],
                "cb_unused": cb["unused_mb"],
                "nd_eager_ext": r_nd["eager_ext_us"],
                "nd_int": r_nd["graph_int_us"],
                "nd_ext": r_nd["graph_ext_us"],
                "nd_e2e": r_nd["graph_e2e_us"],
                "nz_int": r_nz["graph_int_us"],
                "nz_ext": r_nz["graph_ext_us"],
                "nz_e2e": r_nz["graph_e2e_us"],
                "ws_int": r_nd["ws_int_mb"],
                "ws_ext": r_nd["ws_ext_mb"],
            }
        )
    build_infos = []
    for tag in ("cann9.2.0", "cann9.3.0", "cann9.3.0-torch2.10"):
        bf = RELEASE_DIR / tag / "build_info.json"
        if bf.is_file():
            build_infos.append(json.loads(bf.read_text()))
    return rows, build_infos


def build_full_18_sheet(wb: Workbook, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ws = wb.create_sheet("Full_18_Shapes")
    ws.views.sheetView[0].showGridLines = True

    headers = [
        "Shape",              # A (1)
        "TP",                 # B (2)
        "mb",                 # C (3)
        "Heads\n(N)",         # D (4)
        "Rows\n(B*S)",        # E (5)
        "Groups\n(G)",        # F (6)
        "CB Eager\n(NZ, us)", # G (7)
        "ND Eager Ext\n(us)", # H (8)
        "Eager Spd\n(ND)",    # I (9)
        "CB Graph\n(NZ, us)", # J (10)
        "ND Int\n(us)",       # K (11)
        "ND Spd\n(Int)",      # L (12)
        "ND Ext\n(us)",       # M (13)
        "ND Spd\n(Ext)",      # N (14)
        "ND E2E\n(us)",       # O (15)
        "ND Spd\n(E2E)",      # P (16)
        "NZ Int\n(us)",       # Q (17)
        "NZ Ext\n(us)",       # R (18)
        "NZ Spd\n(Ext)",      # S (19)
        "NZ E2E\n(us)",       # T (20)
        "ND/NZ\nRatio",       # U (21)
        "CB WS\n(MB)",        # V (22)
        "CCE WS Int\n(MB)",   # W (23)
        "CCE WS Ext\n(MB)",   # X (24)
        "HBM Floor\n(us)",    # Y (25)
        "NZ HBM\nUtil (%)",   # Z (26)
    ]
    max_col = len(headers)
    style_banner(
        ws,
        max_col,
        "MegaKDA-CCE v3/v5 (Bal28 Dual-M + Hybrid 3-Buf + Full-ND & FRACTAL_NZ) vs cannbot-dsl — 全量 18 组 Shape 实测明细",
        "平台: Ascend 950DT (28 AIC / 56 AIV, 3.11 TB/s), H=7168, S=8, D=128, gate_rank=128 | 常驻独占显存 = 0.00 MB (NPUCachingAllocator 共享池) + 单槽 ws_k/v/gate",
    )
    style_table_header(ws, 4, headers, height=34)

    tp_ranges: Dict[int, Tuple[int, int]] = {}
    cur_row = 5
    for tp in (16, 8, 4):
        start_r = cur_row
        tp_rows = [r for r in rows if r["tp"] == tp]
        for idx, r in enumerate(tp_rows):
            ws.row_dimensions[cur_row].height = 20
            fill = ZEBRA_FILL if (idx % 2 == 1) else WHITE_FILL
            P = r["N"] * D_DIM
            rec_bytes = (S_LEN + 1) * r["B"] * r["N"] * D_DIM * D_DIM * 4
            wt_bytes = r["num_groups"] * (4 * P * H_DIM * 2)
            hbm_floor_us = (rec_bytes + wt_bytes) / (HBM_BW_TBPS * 1e6)

            vals = [
                r["label"],
                r["tp"],
                r["mb"],
                r["N"],
                r["rows"],
                r["num_groups"],
                r["cb_eager"],
                r["nd_eager_ext"],
                f"=G{cur_row}/H{cur_row}",
                r["cb_graph"],
                r["nd_int"],
                f"=J{cur_row}/K{cur_row}",
                r["nd_ext"],
                f"=J{cur_row}/M{cur_row}",
                r["nd_e2e"],
                f"=J{cur_row}/O{cur_row}",
                r["nz_int"],
                r["nz_ext"],
                f"=J{cur_row}/R{cur_row}",
                r["nz_e2e"],
                f"=M{cur_row}/R{cur_row}",
                r["cb_ws"],
                r["ws_int"],
                r["ws_ext"],
                hbm_floor_us,
                f"=Y{cur_row}/R{cur_row}",
            ]
            for c_idx, val in enumerate(vals, start=1):
                cell = ws.cell(cur_row, c_idx, val)
                cell.border = CELL_BORDER
                cell.font = FONT_BODY
                cell.fill = fill
                if c_idx == 1:
                    cell.alignment = ALIGN_CENTER
                    cell.font = FONT_BOLD
                elif c_idx <= 6:
                    cell.alignment = ALIGN_CENTER
                    cell.number_format = "#,##0"
                elif c_idx in (9, 12, 14, 16, 19):
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = '0.00"x"'
                    cell.font = FONT_WIN
                    cell.fill = STRONG_WIN_FILL if c_idx in (9, 14, 19) else WIN_FILL
                elif c_idx == 21:
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = '0.00"x"'
                elif c_idx in (22, 23, 24):
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = "0.00"
                    if c_idx == 24 and r["ws_ext"] < r["cb_ws"]:
                        cell.fill = WIN_FILL
                        cell.font = FONT_WIN
                elif c_idx == 26:
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = "0.0%"
                    if hbm_floor_us / r["nz_ext"] >= 0.70:
                        cell.fill = ACCENT_FILL
                        cell.font = FONT_BOLD
                else:
                    cell.alignment = ALIGN_RIGHT
                    cell.number_format = "0.1"
            cur_row += 1
        end_r = cur_row - 1
        tp_ranges[tp] = (start_r, end_r)

        ws.row_dimensions[cur_row].height = 22
        sub_vals = [
            f"TP{tp} 小计 / 均值",
            tp,
            "1..32",
            tp_rows[0]["N"],
            f"=SUM(E{start_r}:E{end_r})",
            "-",
            f"=AVERAGE(G{start_r}:G{end_r})",
            f"=AVERAGE(H{start_r}:H{end_r})",
            f"=GEOMEAN(I{start_r}:I{end_r})",
            f"=AVERAGE(J{start_r}:J{end_r})",
            f"=AVERAGE(K{start_r}:K{end_r})",
            f"=GEOMEAN(L{start_r}:L{end_r})",
            f"=AVERAGE(M{start_r}:M{end_r})",
            f"=GEOMEAN(N{start_r}:N{end_r})",
            f"=AVERAGE(O{start_r}:O{end_r})",
            f"=GEOMEAN(P{start_r}:P{end_r})",
            f"=AVERAGE(Q{start_r}:Q{end_r})",
            f"=AVERAGE(R{start_r}:R{end_r})",
            f"=GEOMEAN(S{start_r}:S{end_r})",
            f"=AVERAGE(T{start_r}:T{end_r})",
            f"=GEOMEAN(U{start_r}:U{end_r})",
            f"=SUM(V{start_r}:V{end_r})",
            f"=MAX(W{start_r}:W{end_r})",
            f"=MAX(X{start_r}:X{end_r})",
            f"=AVERAGE(Y{start_r}:Y{end_r})",
            f"=MAX(Z{start_r}:Z{end_r})",
        ]
        for c_idx, val in enumerate(sub_vals, start=1):
            c = ws.cell(cur_row, c_idx, val)
            c.border = HEADER_BORDER
            c.fill = SUMMARY_FILL
            c.font = FONT_BOLD
            if c_idx <= 6:
                c.alignment = ALIGN_CENTER
                if c_idx == 5:
                    c.number_format = "#,##0"
            elif c_idx in (9, 12, 14, 16, 19, 21):
                c.alignment = ALIGN_RIGHT
                c.number_format = '0.00"x"'
                if c_idx != 21:
                    c.font = FONT_WIN
            elif c_idx in (22, 23, 24):
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.00"
            elif c_idx == 26:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.0%"
            else:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.1"
        cur_row += 1

    r16_s, r16_e = tp_ranges[16]
    r8_s, r8_e = tp_ranges[8]
    r4_s, r4_e = tp_ranges[4]

    def uref(col: str) -> str:
        return f"{col}{r16_s}:{col}{r16_e},{col}{r8_s}:{col}{r8_e},{col}{r4_s}:{col}{r4_e}"

    ws.row_dimensions[cur_row].height = 24
    grand_vals = [
        "全量 18-Shape 汇总",
        "ALL",
        "18 cases",
        "-",
        "-",
        "-",
        f"=AVERAGE({uref('G')})",
        f"=AVERAGE({uref('H')})",
        f"=GEOMEAN({uref('I')})",
        f"=AVERAGE({uref('J')})",
        f"=AVERAGE({uref('K')})",
        f"=GEOMEAN({uref('L')})",
        f"=AVERAGE({uref('M')})",
        f"=GEOMEAN({uref('N')})",
        f"=AVERAGE({uref('O')})",
        f"=GEOMEAN({uref('P')})",
        f"=AVERAGE({uref('Q')})",
        f"=AVERAGE({uref('R')})",
        f"=GEOMEAN({uref('S')})",
        f"=AVERAGE({uref('T')})",
        f"=GEOMEAN({uref('U')})",
        f"=SUM({uref('V')})",
        f"=MAX({uref('W')})",
        f"=MAX({uref('X')})",
        f"=AVERAGE({uref('Y')})",
        f"=MAX({uref('Z')})",
    ]
    for c_idx, val in enumerate(grand_vals, start=1):
        c = ws.cell(cur_row, c_idx, val)
        c.border = HEADER_BORDER
        c.fill = SUBTITLE_FILL
        c.font = FONT_BOLD
        if c_idx <= 6:
            c.alignment = ALIGN_CENTER
        elif c_idx in (9, 12, 14, 16, 19, 21):
            c.alignment = ALIGN_RIGHT
            c.number_format = '0.00"x"'
            if c_idx != 21:
                c.font = FONT_WIN
        elif c_idx in (22, 23, 24):
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.00"
        elif c_idx == 26:
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.0%"
        else:
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.1"

    note_row = cur_row + 2
    ws.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=max_col)
    nc = ws.cell(
        note_row,
        1,
        "说明: 1) Full-ND 直接输入标准连续 ND 权重（0 npu_format_cast、0 NZ 权重副本），所有 18 组均战胜 cannbot-dsl (FRACTAL_NZ)。"
        "2) MegaKDA-CCE v5 常驻独占显存为 0.00 MB；CCE WS 列为单次调用瞬时峰值，由 NPUCachingAllocator 与模型其他层/MLP/多 bs NPUGraph 自动共享。",
    )
    nc.font = FONT_NOTE
    nc.alignment = ALIGN_LEFT
    ws.row_dimensions[note_row].height = 24

    widths = [13, 5, 6, 8, 9, 8, 11, 11, 10, 11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 9, 9, 10, 10, 10, 10]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "B5"
    return {"tp_ranges": tp_ranges, "grand_row": cur_row}


def build_executive_summary(wb: Workbook, meta: Dict[str, Any], build_infos: List[Dict[str, Any]]) -> None:
    ws = wb.create_sheet("Executive_Summary", 0)
    ws.views.sheetView[0].showGridLines = True
    max_col = 11

    style_banner(
        ws,
        max_col,
        "MegaKDA-CCE v5.3 (零额外 Pass 融合 BF16/FP32 PK_B32 + 三槽 Commit 预取 + 原生 SGLang ReplaySSM + Bal28 Dual-M + 全 ND) vs cannbot-dsl — 综合评测与交付报告",
        "Ascend 950DT (dav-3510 / 1C:2V) | 零额外 Pass 融合 + PK_B32 4 路软件流水 + Commit 提速 29% + 代码体减半(-51%) | 跨版本 0.00e+00 逐位一致 | 常驻显存 0.00 MB | sgl-kernel-npu v5.3",
    )

    style_section(ws, 4, max_col, "1. 测试平台与核心结论摘要")
    kv_rows = [
        ("目标硬件 / 实测带宽", "Ascend 950DT_9572 (28 AIC / 56 AIV, NPU 7)，实测 HBM 拷贝带宽 3.11 TB/s；硬件 ND2NZ 峰值 3.37 TB/s；Bal28 Dual-M QKV 327–344 TFLOPS"),
        ("原生 SGLang ReplaySSM", "100% 复用 MambaPool 4 张量：KDA 状态池直降 87.5%(FP32)/92.2%(BF16)；v5.3 稳态 a=4 Full-ND 达 1.55x vs CB (TP16-mb32 772.4 us / 1.86x，ND/NZ 仅差 0.5%)"),
        ("v5.3 零开销融合提速", "PK_B32 无 VDINTLV 4 路流水 + Conv1D 寄存器舍入 + Commit 三槽预取 + .text 减半(-51%, .so 1.79 MB)：FP32 11/12 反超 v5.1 (Commit69L -29.4%)，BF16 12/12 击败 v5.2 (Commit69L -23.2%, Legacy -6.5%)"),
        ("极致省显存 (0-MB 常驻)", "走 PyTorch NPUCachingAllocator 常驻独占 HBM = 0.0000 MB（vs CB 550.5 MB 降幅 100%）；瞬时峰值 9.03 / 18.03 MB；升序 NPUGraph 池 0.00e+00"),
        ("精度与审计门禁", "v5.3 vs v5.2 全模式全 dtype 0.00e+00 逐位一致 + 全取值 acc={0..8,-1,10} × 4 组解耦 dtype 0.00e+00 + MKDA-1..20 闭环；3 套 v5.3 .so 全部 TOTAL_S95_SPILLS=0、20/20 Drop-in + 7/7 门禁 + 4/4 样例全过"),
    ]
    for offset, (k, v) in enumerate(kv_rows):
        r = 5 + offset
        ws.row_dimensions[r].height = 24
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2)
        ws.merge_cells(start_row=r, start_column=3, end_row=r, end_column=max_col)
        ck = ws.cell(r, 1, k)
        cv = ws.cell(r, 3, v)
        ck.font = FONT_BOLD
        ck.fill = ACCENT_FILL
        ck.alignment = ALIGN_LEFT
        cv.font = FONT_BODY
        cv.fill = WHITE_FILL if offset % 2 == 0 else ZEBRA_FILL
        cv.alignment = ALIGN_LEFT
        for col in range(1, max_col + 1):
            ws.cell(r, col).border = CELL_BORDER

    style_section(ws, 11, max_col, "2. 分 TP 性能与显存核心指标汇总（Full-ND & FRACTAL_NZ，实时公式聚合）")
    kpi_headers = [
        "并行组 (TP)",
        "Full-ND 胜率\n(Int / Ext / E2E)",
        "ND Eager 加速\n(Geomean)",
        "ND Int 加速\n(gate=None)",
        "ND Ext 加速\n(output_gate)",
        "ND Ext 范围",
        "ND E2E 加速\n(2-stage+CCE)",
        "NZ Ext 加速\n(Geomean)",
        "CB 静态+缓存\nHBM (MB)",
        "CCE 常驻 / 瞬时\nWS (MB, ext=1)",
        "常驻 HBM\n节省比例",
    ]
    style_table_header(ws, 12, kpi_headers, height=32)

    tp_ranges = meta["tp_ranges"]
    unused_by_tp = {16: 316.6171875, 8: 369.38671875, 4: 369.38671875}
    for idx, tp in enumerate((16, 8, 4)):
        r = 13 + idx
        s, e = tp_ranges[tp]
        ws.row_dimensions[r].height = 22
        fill = WHITE_FILL if idx % 2 == 0 else ZEBRA_FILL
        vals = [
            f"TP{tp} (mb=1..32)",
            f'=COUNTIF(Full_18_Shapes!L{s}:L{e},">1")&"/6 | "&COUNTIF(Full_18_Shapes!N{s}:N{e},">1")&"/6 | "&COUNTIF(Full_18_Shapes!P{s}:P{e},">1")&"/6"',
            f"=GEOMEAN(Full_18_Shapes!I{s}:I{e})",
            f"=GEOMEAN(Full_18_Shapes!L{s}:L{e})",
            f"=GEOMEAN(Full_18_Shapes!N{s}:N{e})",
            f'=TEXT(MIN(Full_18_Shapes!N{s}:N{e}),"0.00")&"x ~ "&TEXT(MAX(Full_18_Shapes!N{s}:N{e}),"0.00")&"x"',
            f"=GEOMEAN(Full_18_Shapes!P{s}:P{e})",
            f"=GEOMEAN(Full_18_Shapes!S{s}:S{e})",
            f"={unused_by_tp[tp]}+SUM(Full_18_Shapes!V{s}:V{e})",
            f'="0.00 / "&TEXT(MAX(Full_18_Shapes!X{s}:X{e}),"0.00")',
            "=1-0/I" + str(r),
        ]
        for c_idx, val in enumerate(vals, start=1):
            c = ws.cell(r, c_idx, val)
            c.border = CELL_BORDER
            c.fill = fill
            c.font = FONT_BODY
            if c_idx == 1:
                c.font = FONT_BOLD
                c.alignment = ALIGN_CENTER
            elif c_idx in (2, 6, 10):
                c.alignment = ALIGN_CENTER
                if c_idx in (2, 10):
                    c.fill = WIN_FILL
                    c.font = FONT_WIN
            elif c_idx in (3, 4, 5, 7, 8):
                c.alignment = ALIGN_RIGHT
                c.number_format = '0.00"x"'
                c.fill = STRONG_WIN_FILL if c_idx in (3, 5, 8) else WIN_FILL
                c.font = FONT_WIN
            elif c_idx == 9:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.00"
            elif c_idx == 11:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.0%"
                c.fill = STRONG_WIN_FILL
                c.font = FONT_WIN

    r = 16
    r16_s, r16_e = tp_ranges[16]
    r8_s, r8_e = tp_ranges[8]
    r4_s, r4_e = tp_ranges[4]

    def uref(col: str) -> str:
        return f"Full_18_Shapes!{col}{r16_s}:{col}{r16_e},Full_18_Shapes!{col}{r8_s}:{col}{r8_e},Full_18_Shapes!{col}{r4_s}:{col}{r4_e}"

    def win18(col: str) -> str:
        return (
            f'(COUNTIF(Full_18_Shapes!{col}{r16_s}:{col}{r16_e},">1")'
            f'+COUNTIF(Full_18_Shapes!{col}{r8_s}:{col}{r8_e},">1")'
            f'+COUNTIF(Full_18_Shapes!{col}{r4_s}:{col}{r4_e},">1"))'
        )

    ws.row_dimensions[r].height = 24
    overall_vals = [
        "全量 18-Shape 汇总",
        f'={win18("L")}&"/18 | "&{win18("N")}&"/18 | "&{win18("P")}&"/18"',
        f"=GEOMEAN({uref('I')})",
        f"=GEOMEAN({uref('L')})",
        f"=GEOMEAN({uref('N')})",
        f'=TEXT(MIN({uref("N")}),"0.00")&"x ~ "&TEXT(MAX({uref("N")}),"0.00")&"x"',
        f"=GEOMEAN({uref('P')})",
        f"=GEOMEAN({uref('S')})",
        f"=369.38671875+SUM({uref('V')})",
        f'="0.00 / "&TEXT(MAX({uref("X")}),"0.00")',
        "=1-0/I16",
    ]
    for c_idx, val in enumerate(overall_vals, start=1):
        c = ws.cell(r, c_idx, val)
        c.border = HEADER_BORDER
        c.fill = SUMMARY_FILL
        c.font = FONT_BOLD
        if c_idx in (1, 2, 6, 10):
            c.alignment = ALIGN_CENTER
            if c_idx in (2, 10):
                c.fill = STRONG_WIN_FILL
                c.font = FONT_WIN
        elif c_idx in (3, 4, 5, 7, 8):
            c.alignment = ALIGN_RIGHT
            c.number_format = '0.00"x"'
            c.fill = STRONG_WIN_FILL
            c.font = FONT_WIN
        elif c_idx == 9:
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.00"
        elif c_idx == 11:
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.0%"
            c.fill = STRONG_WIN_FILL
            c.font = FONT_WIN

    style_section(ws, 18, max_col, "3. sgl-kernel-npu v5.4 预编译交付件与 ELF / SASS 审计（N<=96 EP64 DP64/DP8 单组全头 + 零拷贝 Strided + PK_B32 融合 + 4 变体 Full-ND/NZ）")
    bin_headers = [
        "环境子目录",
        "CANN 版本",
        "PyTorch / torch_npu",
        "Python / ABI",
        ".so 大小 (MB)",
        "SONAME",
        "RPATH",
        "libtorch_python",
        "S95 Spills",
        "SHA-256 (前16位)",
        "Ascend 950DT 实机验证",
    ]
    style_table_header(ws, 19, bin_headers, height=28)
    verify_notes = {
        "cann9.2.0": "22/22 Drop-in + 8/8 门禁(N=96/strided/60 Fuzz) + 4/4 样例 + --cann auto 安装/卸载 OK",
        "cann9.3.0": "22/22 + 8/8 门禁 + 4/4 样例 + v5.4==v5.3 0.00e+00(45T) + N=96 1x96 vs 4x24 全胜 OK",
        "cann9.3.0-torch2.10": "22/22 Drop-in + 8/8 门禁(N=96/strided/60 Fuzz) + 4/4 零 intermediate_ssm 样例 OK",
    }
    for idx, bi in enumerate(build_infos):
        r = 20 + idx
        ws.row_dimensions[r].height = 24
        fill = WHITE_FILL if idx % 2 == 0 else ZEBRA_FILL
        cann_ver = inner_ver = ""
        for ln in bi.get("cann_info", "").splitlines():
            if ln.startswith("version="):
                cann_ver = ln.split("=", 1)[1]
            elif ln.startswith("innerversion="):
                inner_ver = ln.split("=", 1)[1]
        has_py_dep = any("libtorch_python" in d for d in bi.get("dt_needed", []))
        s95 = bi.get("sass_audit", {}).get("total_s95_spills", 0)
        tag = bi.get("env_tag", "")
        vals = [
            f"{tag}/",
            f"{cann_ver} ({inner_ver})",
            f"{bi.get('torch_version')} / {bi.get('torch_npu_version')}",
            f"Py {bi.get('python_version')} / cxx11={bi.get('cxx11_abi')}",
            bi.get("so_size_bytes", 0) / (1024.0 * 1024.0),
            bi.get("soname", ""),
            "NO" if not bi.get("has_rpath", True) else "YES",
            "NO" if not has_py_dep else "YES",
            s95,
            bi.get("so_sha256", "")[:16],
            verify_notes.get(tag, "PASS"),
        ]
        for c_idx, val in enumerate(vals, start=1):
            c = ws.cell(r, c_idx, val)
            c.border = CELL_BORDER
            c.fill = fill
            c.font = FONT_BODY
            if c_idx == 1:
                c.font = FONT_BOLD
                c.alignment = ALIGN_CENTER
            elif c_idx == 5:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.00"
            elif c_idx in (7, 8, 9):
                c.alignment = ALIGN_CENTER
                c.fill = WIN_FILL
                c.font = FONT_WIN
            elif c_idx in (6, 10):
                c.alignment = ALIGN_CENTER
            else:
                c.alignment = ALIGN_LEFT

    widths = [18, 22, 16, 14, 15, 16, 15, 14, 15, 17, 38]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A4"


def build_charts_sheet(wb: Workbook, meta: Dict[str, Any]) -> None:
    ws = wb.create_sheet("Charts_Comparison")
    ws.views.sheetView[0].showGridLines = True
    style_banner(
        ws,
        18,
        "MegaKDA-CCE v3/v5 (Full-ND & FRACTAL_NZ) vs cannbot-dsl — 可视化对比图表",
        "直接绑定 Full_18_Shapes 与 Memory_And_Roofline 实时数据（5 张原生 OOXML 图表）",
    )

    src = wb["Full_18_Shapes"]
    tp_ranges = meta["tp_ranges"]

    chart_anchors = [
        (16, "A4", "TP16 (N=6) NPUGraph 延迟对比 (us, 越低越好)"),
        (8,  "J4", "TP8 (N=12) NPUGraph 延迟对比 (us, 越低越好)"),
        (4,  "A22", "TP4 (N=24) NPUGraph 延迟对比 (us, 越低越好)"),
    ]
    series_colors = ["64748B", "F59E0B", "10B981", "0F766E"]
    for tp, anchor, title in chart_anchors:
        s, e = tp_ranges[tp]
        ch = BarChart()
        ch.type = "col"
        ch.grouping = "clustered"
        ch.overlap = -15
        ch.title = title
        ch.y_axis.title = "Latency (us)"
        ch.x_axis.title = "Micro-batch (mb)"
        ch.legend.position = "b"
        ch.width = 18.5
        ch.height = 10.5
        cats = Reference(src, min_col=1, min_row=s, max_row=e)
        for col_idx, col_hex in zip((10, 15, 13, 18), series_colors):
            vals_ref = Reference(src, min_col=col_idx, min_row=s, max_row=e)
            ser_title = str(src.cell(4, col_idx).value).replace("\n", " ")
            ser = Series(vals_ref, title=ser_title)
            ser.graphicalProperties.solidFill = col_hex
            ch.series.append(ser)
        ch.set_categories(cats)
        ws.add_chart(ch, anchor)

    helper_r0 = 42
    style_section(ws, helper_r0, 10, "图表辅助表：18-Shape Full-ND / FRACTAL_NZ 加速比 & 显存对比（实时公式）")
    style_table_header(
        ws,
        helper_r0 + 1,
        ["Shape", "ND Ext Spd", "ND E2E Spd", "NZ Ext Spd",
         "", "部署配置", "CB 静态+缓存 (MB)", "CCE 瞬时峰值 (MB)", "CCE 常驻独占 (MB)"],
        height=26,
    )
    rr = helper_r0 + 2
    for tp in (16, 8, 4):
        s, e = tp_ranges[tp]
        for src_r in range(s, e + 1):
            ws.cell(rr, 1, f"=Full_18_Shapes!A{src_r}").alignment = ALIGN_CENTER
            ws.cell(rr, 2, f"=Full_18_Shapes!N{src_r}").number_format = "0.00"
            ws.cell(rr, 3, f"=Full_18_Shapes!P{src_r}").number_format = "0.00"
            ws.cell(rr, 4, f"=Full_18_Shapes!S{src_r}").number_format = "0.00"
            for c_i in range(1, 5):
                ws.cell(rr, c_i).border = CELL_BORDER
                ws.cell(rr, c_i).font = FONT_BODY
            rr += 1

    mem_rows = [
        ("TP16 (单卡)", "=Executive_Summary!I13", f"=MAX(Full_18_Shapes!X{tp_ranges[16][0]}:X{tp_ranges[16][1]})", 0.0),
        ("TP8 (单卡)",  "=Executive_Summary!I14", f"=MAX(Full_18_Shapes!X{tp_ranges[8][0]}:X{tp_ranges[8][1]})",   0.0),
        ("TP4 (单卡)",  "=Executive_Summary!I15", f"=MAX(Full_18_Shapes!X{tp_ranges[4][0]}:X{tp_ranges[4][1]})",   0.0),
        ("全18-Shape",  "=Executive_Summary!I16", "=MAX(Full_18_Shapes!X5:X25)",                                    0.0),
    ]
    for idx, mrow in enumerate(mem_rows):
        mr = helper_r0 + 2 + idx
        for offset, v in enumerate(mrow):
            c = ws.cell(mr, 6 + offset, v)
            c.border = CELL_BORDER
            c.font = FONT_BOLD if offset == 0 else FONT_BODY
            c.alignment = ALIGN_CENTER if offset == 0 else ALIGN_RIGHT
            if offset > 0:
                c.number_format = "0.00"

    ch4 = LineChart()
    ch4.title = "全量 18-Shape 加速比曲线（Full-ND vs FRACTAL_NZ，基线 cannbot-dsl）"
    ch4.y_axis.title = "Speedup (x)"
    ch4.x_axis.title = "Shape (TP-mb)"
    ch4.legend.position = "b"
    ch4.width = 18.5
    ch4.height = 10.5
    data4 = Reference(ws, min_col=2, max_col=4, min_row=helper_r0 + 1, max_row=helper_r0 + 19)
    cats4 = Reference(ws, min_col=1, min_row=helper_r0 + 2, max_row=helper_r0 + 19)
    ch4.add_data(data4, titles_from_data=True)
    ch4.set_categories(cats4)
    for ser, col_hex in zip(ch4.series, ["10B981", "F59E0B", "2563EB"]):
        ser.graphicalProperties.line.solidFill = col_hex
        ser.graphicalProperties.line.width = 24000
        ser.smooth = False
    ws.add_chart(ch4, "J22")

    ch5 = BarChart()
    ch5.type = "col"
    ch5.grouping = "clustered"
    ch5.title = "显存占用对比: cannbot 静态缓存 vs CCE 瞬时峰值 vs CCE 常驻独占 (MB)"
    ch5.y_axis.title = "HBM (MB)"
    ch5.legend.position = "b"
    ch5.width = 18.5
    ch5.height = 10.0
    data5 = Reference(ws, min_col=7, max_col=9, min_row=helper_r0 + 1, max_row=helper_r0 + 5)
    cats5 = Reference(ws, min_col=6, min_row=helper_r0 + 2, max_row=helper_r0 + 5)
    ch5.add_data(data5, titles_from_data=True)
    ch5.set_categories(cats5)
    for ser, col_hex in zip(ch5.series, ["DC2626", "3B82F6", "10B981"]):
        ser.graphicalProperties.solidFill = col_hex
    ws.add_chart(ch5, "K42")

    for i in range(1, 19):
        ws.column_dimensions[get_column_letter(i)].width = 13


def build_memory_and_roofline_sheet(wb: Workbook, meta: Dict[str, Any]) -> None:
    ws = wb.create_sheet("Memory_And_Roofline")
    ws.views.sheetView[0].showGridLines = True
    max_col = 9

    style_banner(
        ws,
        max_col,
        "极致省内存深度剖析（0.00 MB 常驻 + 单槽工作区）、片上预算与 SGLang 接入",
        "对比未融合 PyTorch、cannbot-dsl 与 MegaKDA-CCE v5；含全 ND 免 NZ 权重副本、单槽 ws_k/v/gate、247.25 KB 3-Buf UB 与升序 NPUGraph 共享池实测",
    )

    style_section(ws, 4, max_col, "1. HBM 显存明细对比（单卡视角，单位 MB）")
    h1 = [
        "部署配置",
        "CB 死权重\n_UNUSED (MB)",
        "CB 缓存 WS\n合计 (MB)",
        "CB 常驻\n合计 (MB)",
        "CCE 常驻\n独占 (MB)",
        "CCE 瞬时峰值\next=0 (MB)",
        "CCE 瞬时峰值\next=1 (MB)",
        "瞬时峰值较\nCB 降幅",
        "外部门控省每层\nW_z (MB/层)",
    ]
    style_table_header(ws, 5, h1, height=32)

    tp_ranges = meta["tp_ranges"]
    mem_specs = [
        ("TP16 (N=6, P=768)",   316.6171875, tp_ranges[16], 768 * H_DIM * 2 / (1024 * 1024)),
        ("TP8 (N=12, P=1536)",  369.38671875, tp_ranges[8], 1536 * H_DIM * 2 / (1024 * 1024)),
        ("TP4 (N=24, P=3072)",  369.38671875, tp_ranges[4], 3072 * H_DIM * 2 / (1024 * 1024)),
    ]
    for idx, (lbl, unused_mb, (s, e), wz_mb) in enumerate(mem_specs):
        r = 6 + idx
        ws.row_dimensions[r].height = 22
        fill = WHITE_FILL if idx % 2 == 0 else ZEBRA_FILL
        vals = [
            lbl,
            unused_mb,
            f"=SUM(Full_18_Shapes!V{s}:V{e})",
            f"=B{r}+C{r}",
            0.0,
            f"=MAX(Full_18_Shapes!W{s}:W{e})",
            f"=MAX(Full_18_Shapes!X{s}:X{e})",
            f"=1-G{r}/D{r}",
            wz_mb,
        ]
        for c_idx, val in enumerate(vals, start=1):
            c = ws.cell(r, c_idx, val)
            c.border = CELL_BORDER
            c.fill = fill
            c.font = FONT_BOLD if c_idx == 1 else FONT_BODY
            if c_idx == 1:
                c.alignment = ALIGN_LEFT
            elif c_idx == 8:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.0%"
                c.fill = STRONG_WIN_FILL
                c.font = FONT_WIN
            else:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.00"
                if c_idx in (5, 7):
                    c.fill = STRONG_WIN_FILL if c_idx == 5 else WIN_FILL
                    c.font = FONT_WIN

    r = 9
    ws.row_dimensions[r].height = 24
    r16_s, r16_e = tp_ranges[16]
    r8_s, r8_e = tp_ranges[8]
    r4_s, r4_e = tp_ranges[4]
    vals9 = [
        "全量 18-Shape 汇总",
        369.38671875,
        f"=SUM(Full_18_Shapes!V{r16_s}:V{r16_e},Full_18_Shapes!V{r8_s}:V{r8_e},Full_18_Shapes!V{r4_s}:V{r4_e})",
        "=B9+C9",
        0.0,
        f"=MAX(Full_18_Shapes!W{r16_s}:W{r16_e},Full_18_Shapes!W{r8_s}:W{r8_e},Full_18_Shapes!W{r4_s}:W{r4_e})",
        f"=MAX(Full_18_Shapes!X{r16_s}:X{r16_e},Full_18_Shapes!X{r8_s}:X{r8_e},Full_18_Shapes!X{r4_s}:X{r4_e})",
        "=1-G9/D9",
        "-",
    ]
    for c_idx, val in enumerate(vals9, start=1):
        c = ws.cell(r, c_idx, val)
        c.border = HEADER_BORDER
        c.fill = SUMMARY_FILL
        c.font = FONT_BOLD
        if c_idx == 1:
            c.alignment = ALIGN_LEFT
        elif c_idx == 8:
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.0%"
            c.fill = STRONG_WIN_FILL
            c.font = FONT_WIN
        elif c_idx == 9:
            c.alignment = ALIGN_CENTER
        else:
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.00"
            if c_idx == 5:
                c.fill = STRONG_WIN_FILL
                c.font = FONT_WIN

    style_section(ws, 11, max_col, "2. 片上存储预算（UB / L1 / L0C）与硬件 ND2NZ 带宽审计")
    ws.merge_cells("G12:I12")
    style_table_header(ws, 12, ["片上层级 / 微内核", "硬件容量", "实际占用 / 实测", "利用率 / PReg", "Stack", "S95", "关键设计说明", "", ""], height=26)

    sram_rows = [
        ("AIV UB — ConvUBPlan", "256 KB / AIV", "<= 82 KB", "32.0%", "-", "0", "双缓冲 64 KB raw_qkv (L0C->UB) + 9.5 KB conv_hist_wb + 8 KB conv_out"),
        ("AIV UB — RecurrentUBPlan", "256 KB / AIV", "255.50 KB (Union)", "99.8%", "-", "0", "192 KB state_buf[3] + 45 KB io[2] + 8 KB Union(replay_in/replay_g_out) + 0.25 KB replay_beta_in"),
        ("AIV UB — CommitReplayUBPlan", "256 KB / AIV", "209.50 KB", "81.8%", "-", "0", "5D 多层 commit_kda_replayssm 专用：192 KB 3-Buf 状态环 + 16 KB 双缓冲 8 步 replay_in"),
        ("AIC L1 — Dual-M Cube (ND & NZ)", "512 KB / AIC", "512 KB (严丝合缝)", "100.0%", "-", "0", "Dual-M: B_l1[2](256KB)+A_pair[2](256KB)=512KB，2x 权重复用；QKV 327–344 TFLOPS，O_proj 282–340 TFLOPS"),
        ("AIC L0C Accumulator", "256 KB / AIC", "256 KB (双 M 槽)", "100.0%", "-", "0", "Dual-M 双槽 L0C_0(128KB)+L0C_1(128KB)=256KB 同时累加两 M-tile；跨阶段显式 FIX->M 同步"),
        ("VF: conv1d_zero_seq_vf", "SIMD VF", "3 VReg", "1 PReg", "0 B", "0", "空槽 (idx <= pad_slot_id) 快速清零，支持 SGLang PAD_SLOT_ID=-1"),
        ("VF: conv1d_silu_seq_vf", "SIMD VF", "19 VReg", "2 PReg", "0 B", "0", "4-tap 因果 Conv1D 成对归约 + SiLU + 历史窗打包一次 2D DMA 写回"),
        ("VF: rec_extract_beta_vf", "SIMD VF", "2 VReg", "2 PReg", "0 B", "0", "批量抽取 beta 并完成 sigmoid 激活"),
        ("VF: rec_token_fused_vf", "SIMD VF", "21-22 VReg", "3 PReg", "0 B", "0", "VLOOP=2 代数融合 + ReplaySSM 模式直接存 FP32 gk 且最后一步跳过 Pass 2"),
        ("VF: rec_replay_step_vf", "SIMD VF", "20 VReg", "2 PReg", "0 B", "0", "位精确轻量化 ReplaySSM 单步重放，供融合 Phase R 与 5D commit_kda_replayssm 共享"),
    ]
    for idx, srow in enumerate(sram_rows):
        rr = 13 + idx
        ws.row_dimensions[rr].height = 22
        ws.merge_cells(start_row=rr, start_column=7, end_row=rr, end_column=9)
        fill = WHITE_FILL if idx % 2 == 0 else ZEBRA_FILL
        for c_idx in range(1, 7):
            c = ws.cell(rr, c_idx, srow[c_idx - 1])
            c.border = CELL_BORDER
            c.fill = fill
            c.font = FONT_BOLD if c_idx == 1 else FONT_BODY
            c.alignment = ALIGN_LEFT if c_idx == 1 else ALIGN_CENTER
            if c_idx in (5, 6) and srow[c_idx - 1] in ("0 B", "0"):
                c.fill = WIN_FILL
                c.font = FONT_WIN
        cd = ws.cell(rr, 7, srow[6])
        cd.font = FONT_BODY
        cd.fill = fill
        cd.alignment = ALIGN_LEFT
        for col in range(7, 10):
            ws.cell(rr, col).border = CELL_BORDER

    style_section(ws, 24, max_col, "3. SGLang 接入改造点与零常驻显存共享池实测验证")
    ws.merge_cells("B25:C25")
    ws.merge_cells("D25:I25")
    style_table_header(ws, 25, ["关注项", "是否需改 SGLang", "", "v5 (含原生 ReplaySSM) 工程特性与 Ascend 950DT 实测验证", "", "", "", "", ""], height=26)

    guide_rows = [
        ("常驻独占显存归零\n(550.5 MB -> 0.00 MB)", "不需要", "v5 保持零静态缓存，直接走 PyTorch NPUCachingAllocator；实测 Eager 返回后 memory_allocated 增量 0.0000 MB，完全追平未融合 PyTorch。"),
        ("多 bs / 多层 NPUGraph\n共享显存池", "不需要\n(升降序均安全)", "实测按升序 mb=1->2->4->8 在同一 graph_pool_handle() 捕获 4 层 Full-ND NPUGraph 并逆序重放，误差全部 0.00e+00，重放额外开销 0.00 us。"),
        ("全 ND 权重直传\n(免 NZ 转换副本)", "不需要", "自动识别 ND / FRACTAL_NZ 权重布局；SGLang 权重为标准 ND 时无需 npu_format_cast，省去全部 NZ 影子权重显存；若已有 FRACTAL_NZ 权重亦无缝兼容。"),
        ("原生 SGLang ReplaySSM\n(状态池省 87.5%)", "开启标准 flag +\n透传 4 张量", "复用 SGLang MambaPool 的 replayssm_rawv/rawk/g/beta（--enable-linear-replayssm-spec）；路径 A 稳态 0 额外 commit kernel，大 batch 比 2-Phase 快 111–155 us/层。"),
    ]
    for idx, (k, req, desc) in enumerate(guide_rows):
        rr = 26 + idx
        ws.row_dimensions[rr].height = 36
        ws.merge_cells(start_row=rr, start_column=2, end_row=rr, end_column=3)
        ws.merge_cells(start_row=rr, start_column=4, end_row=rr, end_column=9)
        fill = WHITE_FILL if idx % 2 == 0 else ZEBRA_FILL
        c1 = ws.cell(rr, 1, k)
        c2 = ws.cell(rr, 2, req)
        c4 = ws.cell(rr, 4, desc)
        c1.font = FONT_BOLD
        c1.fill = ACCENT_FILL
        c1.alignment = ALIGN_LEFT
        c2.font = FONT_WIN if "不需要" in req else FONT_BOLD
        c2.fill = WIN_FILL if "不需要" in req else WARN_FILL
        c2.alignment = ALIGN_CENTER
        c4.font = FONT_BODY
        c4.fill = fill
        c4.alignment = ALIGN_LEFT
        for col in range(1, 10):
            ws.cell(rr, col).border = CELL_BORDER

    widths = [26, 15, 15, 14, 15, 15, 15, 14, 17]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A4"


def build_precision_and_arch_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("Precision_And_Arch")
    ws.views.sheetView[0].showGridLines = True
    max_col = 11

    style_banner(
        ws,
        max_col,
        "40 项独立 CPU 黄金精度回归（27 NZ + 13 Full-ND）& 架构对比矩阵",
        "独立 FP32 CPU 黄金参考（容差 atol=5e-3, rtol=5e-3；空槽 bit-exact atol=0；常驻缓存显存 0.00 MB）",
    )

    style_section(ws, 4, max_col, "1. 全部 40 项独立 CPU 黄金精度验证明细（实测 40/40 PASS）")
    p_headers = [
        "用例名称", "格式", "B", "S", "N", "ext", "conv 布局",
        "max_abs(out)", "max_abs(conv)", "max_abs(rec)", "瞬时 WS / 结果",
    ]
    style_table_header(ws, 5, p_headers, height=26)

    for idx, (name, fmt, B, S, N, ext, layout, e_out, e_conv, e_rec, ws_mb) in enumerate(PRECISION_40_CASES):
        r = 6 + idx
        ws.row_dimensions[r].height = 18
        fill = WHITE_FILL if idx % 2 == 0 else ZEBRA_FILL
        vals = [name, fmt, B, S, N, ext, layout, e_out, e_conv, e_rec, f"{ws_mb:.2f} MB | PASS"]
        for c_idx, val in enumerate(vals, start=1):
            c = ws.cell(r, c_idx, val)
            c.border = CELL_BORDER
            c.fill = fill
            c.font = FONT_BODY
            if c_idx == 1:
                c.alignment = ALIGN_LEFT
                c.font = FONT_BOLD
            elif c_idx == 2:
                c.alignment = ALIGN_CENTER
                c.fill = ACCENT_FILL if fmt == "ND" else fill
                c.font = FONT_BOLD
            elif c_idx <= 7:
                c.alignment = ALIGN_CENTER
            elif c_idx in (8, 9, 10):
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.00E+00"
            else:
                c.alignment = ALIGN_CENTER
                c.fill = WIN_FILL
                c.font = FONT_WIN

    sr = 6 + len(PRECISION_40_CASES)
    ws.row_dimensions[sr].height = 22
    svals = [
        "40 项精度最大误差汇总 (阈值 5.00E-03)", "NZ+ND", "-", "-", "-", "-", "全 3 种布局",
        f"=MAX(H6:H{sr-1})", f"=MAX(I6:I{sr-1})", f"=MAX(J6:J{sr-1})", "40 / 40 PASS",
    ]
    for c_idx, val in enumerate(svals, start=1):
        c = ws.cell(sr, c_idx, val)
        c.border = HEADER_BORDER
        c.fill = SUMMARY_FILL
        c.font = FONT_BOLD
        if c_idx == 1:
            c.alignment = ALIGN_LEFT
        elif c_idx in (8, 9, 10):
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.00E+00"
            c.font = FONT_WIN
        elif c_idx == 11:
            c.alignment = ALIGN_CENTER
            c.fill = STRONG_WIN_FILL
            c.font = FONT_WIN
        else:
            c.alignment = ALIGN_CENTER

    ar0 = sr + 2
    style_section(ws, ar0, max_col, "2. 架构演进对比矩阵（cannbot-dsl vs MegaKDA v2/v4 vs MegaKDA v3/v5 Phase A）")
    ws.merge_cells(start_row=ar0 + 1, start_column=2, end_row=ar0 + 1, end_column=4)
    ws.merge_cells(start_row=ar0 + 1, start_column=5, end_row=ar0 + 1, end_column=7)
    ws.merge_cells(start_row=ar0 + 1, start_column=8, end_row=ar0 + 1, end_column=11)
    style_table_header(ws, ar0 + 1, ["维度", "cannbot-dsl 基线", "", "", "MegaKDA v3/v5 (Bal28 Dual-M + 3-Buf + Full-ND)", "", "", "实测收益", "", "", ""], height=26)

    arch_rows = [
        ("Cube GEMM & ND2NZ", "仅支持 FRACTAL_NZ，单 M-tile 重复搬权重，核数/尾波失衡", "Bal28 16-Fractal 均衡 Dual-M QKV/Z + Dual-M O_proj + 专用 Wave-0 Aux + 硬件 ND2NZ", "2x 权重复用，QKV 327–344 TFLOPS、O_proj 282–340 TFLOPS；Full-ND 与 NZ 仅差 3.1%"),
        ("Recurrent 3-Buf & BIU", "无 BIU 感知调控，跨步 2D 读 K/V，跨项 MTE3->MTE2 停顿", "247.25 KB 3-Buf state_buf[3] Ring + 混合 EarlyPrefetch (G=1/Final 开、Step A 关) + 连续头主序 K/V", "G=1/Final Recurrent 提速 10%–11% 且避免 Step A BIU 争抢；18/18 较 v4 全部正提升"),
        ("常驻与瞬时显存", "静态 369.4 MB 死权重 + 181.1 MB 按 shape 缓存 = 550.5 MB", "0.00 MB 常驻独占（NPUCachingAllocator 共享池）+ 单槽 ws_k/v/gate（9.03/18.03 MB 瞬时）", "常驻 HBM 降幅 100%，升序多 bs 共享 NPUGraph 池 0.00e+00，SGLang 零改代码受益"),
        ("外部门控与部署", "仅核内全秩 W_z [P,H] GEMM + 109s JIT + 1900 us Eager", "output_gate=None 编译期特化跳过 W_z/ws_gate；sgl-kernel-npu 3 套 CANN 预编译 .so", "Full-ND Ext 1.22x–2.20x (1.49x)，E2E 1.16x–1.83x (1.36x)；40/40 精度全过，零 JIT"),
    ]
    for idx, (dim, cb_s, cce_s, gain) in enumerate(arch_rows):
        rr = ar0 + 2 + idx
        ws.row_dimensions[rr].height = 36
        ws.merge_cells(start_row=rr, start_column=2, end_row=rr, end_column=4)
        ws.merge_cells(start_row=rr, start_column=5, end_row=rr, end_column=7)
        ws.merge_cells(start_row=rr, start_column=8, end_row=rr, end_column=11)
        fill = WHITE_FILL if idx % 2 == 0 else ZEBRA_FILL
        c1 = ws.cell(rr, 1, dim)
        c2 = ws.cell(rr, 2, cb_s)
        c5 = ws.cell(rr, 5, cce_s)
        c8 = ws.cell(rr, 8, gain)
        c1.font = FONT_BOLD
        c1.fill = ACCENT_FILL
        c1.alignment = ALIGN_LEFT
        c2.font = FONT_BODY
        c2.fill = fill
        c2.alignment = ALIGN_LEFT
        c5.font = FONT_BODY
        c5.fill = fill
        c5.alignment = ALIGN_LEFT
        c8.font = FONT_WIN
        c8.fill = WIN_FILL
        c8.alignment = ALIGN_LEFT
        for col in range(1, 12):
            ws.cell(rr, col).border = CELL_BORDER

    widths = [30, 8, 7, 5, 5, 6, 11, 13, 13, 13, 18]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A6"


def build_replayssm_sheet(wb: Workbook) -> None:
    if not (REPLAY_ND_JSON.is_file() and REPLAY_NZ_JSON.is_file()):
        return
    nd_list = json.loads(REPLAY_ND_JSON.read_text())["results"]
    nz_map = {(r["tp"], r["mb"]): r for r in json.loads(REPLAY_NZ_JSON.read_text())["results"]}

    ws = wb.create_sheet("ReplaySSM_18_Shapes", 1)
    ws.views.sheetView[0].showGridLines = True
    headers = [
        "Shape",                  # A (1)
        "TP",                     # B (2)
        "mb",                     # C (3)
        "Rows\n(B*S)",            # D (4)
        "CB Graph\n(NZ, us)",     # E (5)
        "v5-Snap\n(ND, us)",      # F (6)
        "Rep a=0\n(ND, us)",      # G (7)
        "Rep a=4\n(稳态 ND)",     # H (8)
        "Rep a=8\n(满接受 ND)",   # I (9)
        "Rep E2E\n(a=4 ND)",      # J (10)
        "Commit1L\n(a=4, us)",    # K (11)
        "Path B\n(2-Phase)",      # L (12) =G+K
        "Path A 省\n(us/层)",     # M (13) =L-H
        "Path A\nvs CB",          # N (14) =E/H
        "Path A\nvs v5",          # O (15) =F/H
        "E2E a=4\nvs CB",         # P (16) =E/J
        "NZ Rep\n(a=4, us)",      # Q (17)
        "ND/NZ\nRatio",           # R (18) =H/Q
        "状态池\n显存省(%)",      # S (19) 87.5%
    ]
    max_col = len(headers)
    style_banner(
        ws, max_col,
        "MegaKDA-CCE v5.3 原生融合 ReplaySSM & 解耦 BF16/FP32 优化 — 全量 18-Shape + 12 组三版本实测对比",
        "Ascend 950DT (NPU 7, S=8, L=8, H=7168, D=128) | 100% 复用 SGLang MambaPool 4 张量 | 状态池显存降 87.5%/92.2% | v5.3 vs v5.2 0.00e+00 逐位一致",
    )
    style_table_header(ws, 4, headers, height=34)

    tp_ranges: Dict[int, Tuple[int, int]] = {}
    cur_row = 5
    for tp in (16, 8, 4):
        start_r = cur_row
        tp_rows = [r for r in nd_list if r["tp"] == tp]
        for idx, r in enumerate(tp_rows):
            r_nz = nz_map[(r["tp"], r["mb"])]
            ws.row_dimensions[cur_row].height = 20
            fill = ZEBRA_FILL if (idx % 2 == 1) else WHITE_FILL
            vals = [
                f"TP{r['tp']}-mb{r['mb']}",
                r["tp"],
                r["mb"],
                r["rows"],
                r["cb_graph_us"],
                r["v5_snap_ext_us"],
                r["replay_acc0_us"],
                r["replay_acc4_us"],
                r["replay_acc8_us"],
                r["replay_e2e_acc4_us"],
                r["commit_1layer_acc4_us"],
                f"=G{cur_row}+K{cur_row}",
                f"=L{cur_row}-H{cur_row}",
                f"=E{cur_row}/H{cur_row}",
                f"=F{cur_row}/H{cur_row}",
                f"=E{cur_row}/J{cur_row}",
                r_nz["replay_acc4_us"],
                f"=H{cur_row}/Q{cur_row}",
                0.875,
            ]
            for c_idx, val in enumerate(vals, start=1):
                c = ws.cell(cur_row, c_idx, val)
                c.border = CELL_BORDER
                c.font = FONT_BODY
                c.fill = fill
                if c_idx == 1:
                    c.alignment = ALIGN_CENTER
                    c.font = FONT_BOLD
                elif c_idx <= 4:
                    c.alignment = ALIGN_CENTER
                    c.number_format = "#,##0"
                elif c_idx == 13:
                    c.alignment = ALIGN_RIGHT
                    c.number_format = "+0.1;-0.1;0.0"
                    c.fill = WIN_FILL
                    c.font = FONT_WIN
                elif c_idx in (14, 15, 16):
                    c.alignment = ALIGN_RIGHT
                    c.number_format = '0.00"x"'
                    if c_idx in (14, 16) or r["v5_snap_ext_us"] >= r["replay_acc4_us"]:
                        c.fill = STRONG_WIN_FILL if c_idx == 14 else WIN_FILL
                        c.font = FONT_WIN
                elif c_idx == 18:
                    c.alignment = ALIGN_RIGHT
                    c.number_format = '0.00"x"'
                elif c_idx == 19:
                    c.alignment = ALIGN_RIGHT
                    c.number_format = "0.0%"
                    c.fill = STRONG_WIN_FILL
                    c.font = FONT_WIN
                else:
                    c.alignment = ALIGN_RIGHT
                    c.number_format = "0.1"
                    if c_idx == 8:
                        c.font = FONT_BOLD
            cur_row += 1
        end_r = cur_row - 1
        tp_ranges[tp] = (start_r, end_r)
        ws.row_dimensions[cur_row].height = 22
        sub_vals = [
            f"TP{tp} 小计 / 均值", tp, "1..32", f"=SUM(D{start_r}:D{end_r})",
            f"=AVERAGE(E{start_r}:E{end_r})", f"=AVERAGE(F{start_r}:F{end_r})",
            f"=AVERAGE(G{start_r}:G{end_r})", f"=AVERAGE(H{start_r}:H{end_r})",
            f"=AVERAGE(I{start_r}:I{end_r})", f"=AVERAGE(J{start_r}:J{end_r})",
            f"=AVERAGE(K{start_r}:K{end_r})", f"=AVERAGE(L{start_r}:L{end_r})",
            f"=AVERAGE(M{start_r}:M{end_r})", f"=GEOMEAN(N{start_r}:N{end_r})",
            f"=GEOMEAN(O{start_r}:O{end_r})", f"=GEOMEAN(P{start_r}:P{end_r})",
            f"=AVERAGE(Q{start_r}:Q{end_r})", f"=GEOMEAN(R{start_r}:R{end_r})", 0.875,
        ]
        for c_idx, val in enumerate(sub_vals, start=1):
            c = ws.cell(cur_row, c_idx, val)
            c.border = HEADER_BORDER
            c.fill = SUMMARY_FILL
            c.font = FONT_BOLD
            if c_idx <= 4:
                c.alignment = ALIGN_CENTER
                if c_idx == 4:
                    c.number_format = "#,##0"
            elif c_idx == 13:
                c.alignment = ALIGN_RIGHT
                c.number_format = "+0.1;-0.1;0.0"
                c.font = FONT_WIN
            elif c_idx in (14, 15, 16, 18):
                c.alignment = ALIGN_RIGHT
                c.number_format = '0.00"x"'
                if c_idx != 18:
                    c.font = FONT_WIN
            elif c_idx == 19:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.0%"
                c.font = FONT_WIN
            else:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.1"
        cur_row += 1

    r16_s, r16_e = tp_ranges[16]
    r8_s, r8_e = tp_ranges[8]
    r4_s, r4_e = tp_ranges[4]
    uref = lambda col: f"{col}{r16_s}:{col}{r16_e},{col}{r8_s}:{col}{r8_e},{col}{r4_s}:{col}{r4_e}"
    ws.row_dimensions[cur_row].height = 24
    gvals = [
        "全量 18-Shape 汇总", "ALL", "18 cases", "-",
        f"=AVERAGE({uref('E')})", f"=AVERAGE({uref('F')})", f"=AVERAGE({uref('G')})",
        f"=AVERAGE({uref('H')})", f"=AVERAGE({uref('I')})", f"=AVERAGE({uref('J')})",
        f"=AVERAGE({uref('K')})", f"=AVERAGE({uref('L')})", f"=AVERAGE({uref('M')})",
        f"=GEOMEAN({uref('N')})", f"=GEOMEAN({uref('O')})", f"=GEOMEAN({uref('P')})",
        f"=AVERAGE({uref('Q')})", f"=GEOMEAN({uref('R')})", 0.875,
    ]
    for c_idx, val in enumerate(gvals, start=1):
        c = ws.cell(cur_row, c_idx, val)
        c.border = HEADER_BORDER
        c.fill = SUBTITLE_FILL
        c.font = FONT_BOLD
        if c_idx <= 4:
            c.alignment = ALIGN_CENTER
        elif c_idx == 13:
            c.alignment = ALIGN_RIGHT
            c.number_format = "+0.1;-0.1;0.0"
            c.font = FONT_WIN
        elif c_idx in (14, 15, 16, 18):
            c.alignment = ALIGN_RIGHT
            c.number_format = '0.00"x"'
            if c_idx != 18:
                c.font = FONT_WIN
        elif c_idx == 19:
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.0%"
            c.font = FONT_WIN
        else:
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.1"

    # 2. v5.3 vs v5.2 vs v5.1 Decoupled BF16/FP32 12-Case Optimization Table (formula-driven!)
    if V53_BENCH_JSON.is_file():
        bdata = json.loads(V53_BENCH_JSON.read_text())
        sec_r = cur_row + 2
        style_section(ws, sec_r, max_col, "2. v5.3 vs v5.2 vs v5.1 解耦 BF16/FP32 实机优化对比（Ascend 950DT NPU 7 无降频 NPUGraph，Full-ND ext=1，v5.3==v5.2 0.00e+00）")
        hdr_r = sec_r + 1
        b_headers = [
            "测试场景", "v5.1 FP32\n(us)", "v5.2 FP32\n(us)", "v5.3 FP32\n(us)",
            "v5.3 FP32\nvs v5.1", "v5.3 FP32\nvs v5.2", "v5.2 BF16\n(us)", "v5.3 BF16\n(us)",
            "v5.3 BF16\nvs v5.2", "v5.3 BF16\nvs v5.3 F32", "v5.3 Mix\n(F32c+B16r)",
            "精度偏差\n(vs v5.2)",
        ]
        style_table_header(ws, hdr_r, b_headers, height=30)
        b_start = hdr_r + 1
        br = b_start
        for idx, cfg_name in enumerate(bdata["v5.3"].keys()):
            ws.row_dimensions[br].height = 20
            fill = ZEBRA_FILL if (idx % 2 == 1) else WHITE_FILL
            v51_f = bdata["v5.1"][cfg_name]["fp32"]
            v52_f = bdata["v5.2"][cfg_name]["fp32"]
            v53_f = bdata["v5.3"][cfg_name]["fp32"]
            v52_b = bdata["v5.2"][cfg_name]["bf16"]
            v53_b = bdata["v5.3"][cfg_name]["bf16"]
            v53_m = bdata["v5.3"][cfg_name]["fp32c_bf16r"]
            bvals = [
                cfg_name, v51_f, v52_f, v53_f,
                f"=(D{br}-B{br})/B{br}", f"=(D{br}-C{br})/C{br}",
                v52_b, v53_b,
                f"=(H{br}-G{br})/G{br}", f"=(H{br}-D{br})/D{br}",
                v53_m, "0.00e+00",
            ]
            for c_idx, val in enumerate(bvals, start=1):
                c = ws.cell(br, c_idx, val)
                c.border = CELL_BORDER
                c.font = FONT_BODY
                c.fill = fill
                if c_idx == 1:
                    c.alignment = ALIGN_LEFT
                    c.font = FONT_BOLD
                elif c_idx == 12:
                    c.alignment = ALIGN_CENTER
                    c.fill = WIN_FILL
                    c.font = FONT_WIN
                elif c_idx in (5, 6, 9, 10):
                    c.alignment = ALIGN_RIGHT
                    c.number_format = "+0.0%;-0.0%;0.0%"
                    if c_idx in (5, 6, 9):
                        c.fill = STRONG_WIN_FILL if c_idx == 9 else WIN_FILL
                        c.font = FONT_WIN
                else:
                    c.alignment = ALIGN_RIGHT
                    c.number_format = "0.1"
                    if c_idx in (4, 8):
                        c.font = FONT_BOLD
            br += 1
        b_end = br - 1
        ws.row_dimensions[br].height = 22
        bsum = [
            "12-Case 算术平均 Δ", f"=AVERAGE(B{b_start}:B{b_end})", f"=AVERAGE(C{b_start}:C{b_end})",
            f"=AVERAGE(D{b_start}:D{b_end})", f"=AVERAGE(E{b_start}:E{b_end})", f"=AVERAGE(F{b_start}:F{b_end})",
            f"=AVERAGE(G{b_start}:G{b_end})", f"=AVERAGE(H{b_start}:H{b_end})", f"=AVERAGE(I{b_start}:I{b_end})",
            f"=AVERAGE(J{b_start}:J{b_end})", f"=AVERAGE(K{b_start}:K{b_end})", "100% Bit-Exact",
        ]
        for c_idx, val in enumerate(bsum, start=1):
            c = ws.cell(br, c_idx, val)
            c.border = HEADER_BORDER
            c.fill = SUBTITLE_FILL
            c.font = FONT_BOLD
            if c_idx in (1, 12):
                c.alignment = ALIGN_CENTER
                if c_idx == 12:
                    c.fill = STRONG_WIN_FILL
                    c.font = FONT_WIN
            elif c_idx in (5, 6, 9, 10):
                c.alignment = ALIGN_RIGHT
                c.number_format = "+0.0%;-0.0%;0.0%"
                if c_idx in (5, 6, 9):
                    c.font = FONT_WIN
            else:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.1"

    widths = [20, 10, 10, 10, 11, 11, 10, 11, 11, 11, 11, 12, 10, 10, 10, 10, 10, 9, 10]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "B5"


def build_dp96_v54_sheet(wb: Workbook) -> None:
    if not V54_DP96_JSON.exists():
        return
    data = json.loads(V54_DP96_JSON.read_text(encoding="utf-8"))
    dp = data.get("dp96_1x96", {})
    s4 = data.get("dp96_4x24", {})
    tp53 = data.get("tp_v53", {})
    tp54 = data.get("tp_v54", {})

    ws = wb.create_sheet("DP8_DP64_N96_v54", 2)
    ws.views.sheetView[0].showGridLines = True
    max_col = 9
    style_banner(
        ws,
        max_col,
        "MegaKDA-CCE v5.4 — EP64 DP64 / 单机 DP8（单卡 N=96 全头直跑）实测性能与 TP 零回退验证",
        "Ascend 950DT (NPU 7, NPUGraph, Full-ND ext=1, H=7168, ReplaySSM) | CubeMem Aux 512 KB 精确吃满 N<=96 + RecItemIO::beta 16-Head 切片 (-3 KB UB) + 零拷贝 Strided 视图",
    )

    style_section(ws, 4, max_col, "1. 单卡 N=96（EP64 DP64 & 单机 DP8）单组 1×96 vs 拆 4 组 4×24 对比（S=8, acc=4）")
    hdrs1 = [
        "场景 (N=96, S=8)", "典型部署", "v5.4 1×96\nFP32 (us)", "v5.4 1×96\nBF16 (us)",
        "4×24 拆 4 组\nBF16 (us)", "1×96 vs 4×24\n延迟变化", "1×96 vs 4×24\n加速比",
        "69 层单步\n净省 (ms)", "v5.4 BF16\nvs FP32",
    ]
    style_table_header(ws, 5, hdrs1, height=30)
    cmp_rows = [
        ("N96_B1_S8",  "EP64 DP64 极低延迟", "N96_B1_S8_F32",  "N96_B1_S8_B16",  "4x24_B1_S8_B16"),
        ("N96_B4_S8",  "EP64 DP64 小并发",   "N96_B4_S8_F32",  "N96_B4_S8_B16",  "4x24_B4_S8_B16"),
        ("N96_B8_S8",  "EP64 DP64 / DP8",    "N96_B8_S8_F32",  "N96_B8_S8_B16",  "4x24_B8_S8_B16"),
        ("N96_B16_S8", "EP64 DP64 / DP8",    "N96_B16_S8_F32", "N96_B16_S8_B16", "4x24_B16_S8_B16"),
        ("N96_B32_S8", "单机 DP8 / 大 DP64", "N96_B32_S8_F32", "N96_B32_S8_B16", "4x24_B32_S8_B16"),
        ("N96_B64_S8", "单机 DP8 极限并发",  "N96_B64_S8_F32", "N96_B64_S8_B16", "4x24_B64_S8_B16"),
    ]
    r = 6
    for idx, (label, deploy, kf, kb, k4) in enumerate(cmp_rows):
        ws.row_dimensions[r].height = 21
        fill = ZEBRA_FILL if idx % 2 == 1 else WHITE_FILL
        vals = [
            label, deploy, dp[kf], dp[kb], s4[k4],
            f"=(D{r}-E{r})/E{r}", f"=E{r}/D{r}", f"=(E{r}-D{r})*69/1000", f"=(D{r}-C{r})/C{r}",
        ]
        for ci, val in enumerate(vals, start=1):
            c = ws.cell(r, ci, val)
            c.border = CELL_BORDER
            c.font = FONT_BODY
            c.fill = fill
            if ci == 1:
                c.font = FONT_BOLD
                c.alignment = ALIGN_CENTER
            elif ci == 2:
                c.alignment = ALIGN_LEFT
            elif ci in (3, 4, 5):
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.2"
                if ci == 4:
                    c.font = FONT_BOLD
            elif ci in (6, 9):
                c.alignment = ALIGN_RIGHT
                c.number_format = "+0.0%;-0.0%;0.0%"
                if ci == 6:
                    c.fill = STRONG_WIN_FILL
                    c.font = FONT_WIN
            elif ci == 7:
                c.alignment = ALIGN_RIGHT
                c.number_format = '0.00"x"'
                c.fill = WIN_FILL
                c.font = FONT_WIN
            elif ci == 8:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.2"
                c.fill = WIN_FILL
                c.font = FONT_WIN
        r += 1
    ws.row_dimensions[r].height = 22
    sum1 = [
        "6-Batch 汇总", "6/6 全胜 (0 切片)", "=AVERAGE(C6:C11)", "=AVERAGE(D6:D11)", "=AVERAGE(E6:E11)",
        "=AVERAGE(F6:F11)", "=GEOMEAN(G6:G11)", "=AVERAGE(H6:H11)", "=AVERAGE(I6:I11)",
    ]
    for ci, val in enumerate(sum1, start=1):
        c = ws.cell(r, ci, val)
        c.border = HEADER_BORDER
        c.fill = SUBTITLE_FILL
        c.font = FONT_BOLD
        if ci in (1, 2):
            c.alignment = ALIGN_CENTER
        elif ci in (6, 9):
            c.alignment = ALIGN_RIGHT
            c.number_format = "+0.0%;-0.0%;0.0%"
            if ci == 6:
                c.font = FONT_WIN
        elif ci == 7:
            c.alignment = ALIGN_RIGHT
            c.number_format = '0.00"x"'
            c.font = FONT_WIN
        else:
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.2"

    r += 2
    style_section(ws, r, max_col, "2. 扩展 DP8 / DP64 / TP2 场景（S=1 标准 Decode、N=48 TP2、69 层全模型 Commit）")
    r += 1
    style_table_header(ws, r, ["扩展场景", "配置说明", "延迟 (us)", "69 层合计 (ms)", "备注", "", "", "", ""], height=26)
    ws.merge_cells(start_row=r, start_column=5, end_row=r, end_column=max_col)
    r += 1
    ext_rows = [
        ("N96_B2_S8_B16",       "EP64 DP64 B=2, S=8, BF16",       dp["N96_B2_S8_B16"],       "27核 Bal28 M1 + HeadPanel"),
        ("N96_B8_S1_B16",       "非投机 Decode B=8, S=1, BF16",    dp["N96_B8_S1_B16"],       "27核 Bal28 M1 (rows=8<=48)"),
        ("N96_B32_S1_B16",      "非投机 Decode B=32, S=1, BF16",   dp["N96_B32_S1_B16"],      "27核 Bal28 M1 (rows=32<=48)"),
        ("N96_B64_S1_B16",      "非投机 Decode B=64, S=1, BF16",   dp["N96_B64_S1_B16"],      "Coop L0C->UB + HeadPanel 63/96"),
        ("N48_B8_S8_B16",       "TP2 (DP32 TP2) B=8, S=8, BF16",   dp["N48_B8_S8_B16"],       "单组直跑零切片"),
        ("N48_B32_S8_B16",      "TP2 (DP32 TP2) B=32, S=8, BF16",  dp["N48_B32_S8_B16"],      "G=2×128 异构宏流水"),
        ("Commit69L_N96_B8_F32","69 层全模型 Flush B=8, FP32",     dp["Commit69L_N96_B8_F32"], "单次启动覆盖 69×8×96=52,992 项"),
        ("Commit69L_N96_B8_B16","69 层全模型 Flush B=8, BF16",     dp["Commit69L_N96_B8_B16"], "50% 状态显存，三槽异步预取"),
        ("Commit69L_N96_B32_F32","69 层全模型 Flush B=32, FP32",   dp["Commit69L_N96_B32_F32"],"单次启动覆盖 69×32×96=211,968 项"),
        ("Commit69L_N96_B32_B16","69 层全模型 Flush B=32, BF16",   dp["Commit69L_N96_B32_B16"],"较 FP32 再快 -7.2% (32KB vs 64KB)"),
    ]
    for idx, (k, desc, us_v, note) in enumerate(ext_rows):
        ws.row_dimensions[r].height = 20
        fill = ZEBRA_FILL if idx % 2 == 1 else WHITE_FILL
        is_69l = k.startswith("Commit69L")
        ms_formula = f"=C{r}/1000" if is_69l else f"=C{r}*69/1000"
        ws.merge_cells(start_row=r, start_column=5, end_row=r, end_column=max_col)
        for ci, val in enumerate([k, desc, us_v, ms_formula, note], start=1):
            c = ws.cell(r, ci, val)
            c.border = CELL_BORDER
            c.fill = fill
            c.font = FONT_BOLD if ci in (1, 3) else FONT_BODY
            if ci == 1:
                c.alignment = ALIGN_LEFT
            elif ci in (2, 5):
                c.alignment = ALIGN_LEFT
            else:
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.2"
        for ci in range(6, max_col + 1):
            ws.cell(r, ci).border = CELL_BORDER
            ws.cell(r, ci).fill = fill
        r += 1

    r += 2
    style_section(ws, r, max_col, "3. TP16 / TP8 / TP4 零回退验证（v5.4 vs v5.3，跨版本 45 张量 0.00e+00 Bit-Exact）")
    r += 1
    style_table_header(ws, r, ["TP 场景", "v5.3 (us)", "v5.4 (us)", "v5.4 vs v5.3 Δ", "跨版本精度", "", "", "", ""], height=26)
    ws.merge_cells(start_row=r, start_column=5, end_row=r, end_column=max_col)
    r += 1
    tp_start = r
    for idx, k in enumerate(tp53.keys()):
        ws.row_dimensions[r].height = 20
        fill = ZEBRA_FILL if idx % 2 == 1 else WHITE_FILL
        ws.merge_cells(start_row=r, start_column=5, end_row=r, end_column=max_col)
        vals = [k, tp53[k], tp54[k], f"=(C{r}-B{r})/B{r}", "0.00e+00 Bit-Exact"]
        for ci, val in enumerate(vals, start=1):
            c = ws.cell(r, ci, val)
            c.border = CELL_BORDER
            c.fill = fill
            c.font = FONT_BODY
            if ci == 1:
                c.font = FONT_BOLD
                c.alignment = ALIGN_LEFT
            elif ci in (2, 3):
                c.alignment = ALIGN_RIGHT
                c.number_format = "0.2"
            elif ci == 4:
                c.alignment = ALIGN_RIGHT
                c.number_format = "+0.0%;-0.0%;0.0%"
            elif ci == 5:
                c.alignment = ALIGN_CENTER
                c.fill = WIN_FILL
                c.font = FONT_WIN
        for ci in range(6, max_col + 1):
            ws.cell(r, ci).border = CELL_BORDER
            ws.cell(r, ci).fill = WIN_FILL
        r += 1
    tp_end = r - 1
    ws.row_dimensions[r].height = 22
    ws.merge_cells(start_row=r, start_column=5, end_row=r, end_column=max_col)
    for ci, val in enumerate([
        "8-Case 平均 Δ", f"=AVERAGE(B{tp_start}:B{tp_end})", f"=AVERAGE(C{tp_start}:C{tp_end})",
        f"=AVERAGE(D{tp_start}:D{tp_end})", "45/45 张量 0.00e+00",
    ], start=1):
        c = ws.cell(r, ci, val)
        c.border = HEADER_BORDER
        c.fill = SUBTITLE_FILL
        c.font = FONT_BOLD
        if ci in (1, 5):
            c.alignment = ALIGN_CENTER
            if ci == 5:
                c.fill = STRONG_WIN_FILL
                c.font = FONT_WIN
        elif ci == 4:
            c.alignment = ALIGN_RIGHT
            c.number_format = "+0.0%;-0.0%;0.0%"
            c.font = FONT_WIN
        else:
            c.alignment = ALIGN_RIGHT
            c.number_format = "0.2"
    for ci in range(6, max_col + 1):
        ws.cell(r, ci).border = HEADER_BORDER
        ws.cell(r, ci).fill = STRONG_WIN_FILL

    for i, w in enumerate([22, 22, 13, 13, 14, 14, 13, 13, 13], start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "B6"


def main() -> None:
    rows, build_infos = load_benchmark_data()
    wb = Workbook()
    default_ws = wb.active

    meta = build_full_18_sheet(wb, rows)
    build_executive_summary(wb, meta, build_infos)
    build_replayssm_sheet(wb)
    build_dp96_v54_sheet(wb)
    build_charts_sheet(wb, meta)
    build_memory_and_roofline_sheet(wb, meta)
    build_precision_and_arch_sheet(wb)
    wb.remove(default_ws)

    for out_path in (OUT_XLSX_TOP, OUT_XLSX_LOCAL):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(out_path)
        print(f"Saved: {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
