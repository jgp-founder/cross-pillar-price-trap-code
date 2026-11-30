"""Generate publication-grade, JIE-accessible figures (vector PDF + 600-DPI PNG).

Visuals produced (4 Figures + 4 Tables in manuscript = 8 total visuals, the JIE limit):
  - figures/fig1_rec20_audit_and_exiobase_space.{pdf,png}
  - figures/fig2_ai_paradox_and_social_backfire.{pdf,png}
  - figures/fig3_ternary_smaa_simplex.{pdf,png}
  - figures/fig4_completeness_surface_and_regions.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

# Okabe-Ito colorblind-safe academic palette (high-contrast darkened variants for text)
PALETTE = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "teal_text": "#006B4E",
    "amber": "#E69F00",
    "vermilion": "#D55E00",
    "vermilion_text": "#9B2226",
    "purple": "#CC79A7",
    "grey": "#6C757D",
    "lightgrey": "#E9ECEF",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


JIE_WIDTH_IN = 174.0 / 25.4  # journal two-column figure width


def save_fig(fig: plt.Figure, stem: str) -> None:
    """Save at exactly 174 mm wide: crop tightly, then centre the content on the journal width."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.04)
    assert tight.width <= JIE_WIDTH_IN, f"{stem}: content is {tight.width * 25.4:.1f} mm wide"
    page = Bbox.from_bounds(tight.x0 - (JIE_WIDTH_IN - tight.width) / 2.0, tight.y0, JIE_WIDTH_IN, tight.height)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches=page)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600, bbox_inches=page)
    plt.close(fig)
    print(f"Saved {stem}.pdf & {stem}.png")


def make_fig1() -> None:
    rec20 = json.loads((DATA_DIR / "unece_rec20_summary.json").read_text(encoding="utf-8"))
    exio = pd.read_csv(DATA_DIR / "exiobase_2024_9800_sectors_lcsa.csv")
    active = exio[(exio["gross_output_meur"] > 1.0) & (exio["ghg_kgco2e_per_eur"] > 1e-5) & (exio["work_hours_total_per_eur"] > 1e-5)].copy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 8.9), gridspec_kw={"height_ratios": [1.0, 1.1]})  # JIE: <=174 mm wide incl. labels
    fig.subplots_adjust(hspace=0.30)

    # Panel A: Horizontal bar breakdown of 2,162 UN/ECE Rec 20 + 21 unit codes
    categories = [
        ("Technical Units and Rates\n(degrees, volts, %, ...)", rec20["class_counts"]["INTENSIVE_RATE_OR_TECHNICAL"], PALETTE["grey"], "///"),
        ("Count Traps: Counts, Lots,\nPackages, Money (piece, lump sum)", rec20["class_counts"]["SYNTACTIC_COUNT_PACKAGING_TRAP"], PALETTE["vermilion"], "xxx"),
        ("Calendar, Rental or Machine Time\n(day, month, year; no worker count)", rec20["class_counts"]["NON_LABOUR_TIME_DURATION"], "#B8B8B8", "|||"),
        ("Length, Area, Transport Distance\n(m, m², km, tonne-km)", rec20["class_counts"]["PHYSICAL_EXTENT_TRANSPORT"], PALETTE["blue"], "..."),
        ("Mass\n(kg, tonne, gram, pound)", rec20["class_counts"]["PHYSICAL_MASS"], PALETTE["teal"], "\\\\\\"),
        ("Volume\n(litre, m³, gallon, barrel)", rec20["class_counts"]["PHYSICAL_VOLUME"], PALETTE["sky"], "ooo"),
        ("Energy\n(kWh, MWh, GJ, joule)", rec20["class_counts"]["PHYSICAL_ENERGY"], PALETTE["purple"], "+++"),
        ("People\'s Working Time\n(hour, labour hour, working day)", rec20["class_counts"]["LABOR_TIME_DURATION"], PALETTE["amber"], "---"),
    ]
    y_pos = np.arange(len(categories))
    counts = [c[1] for c in categories]
    colors = [c[2] for c in categories]
    hatches = [c[3] for c in categories]
    labels = [c[0] for c in categories]

    bars = ax1.barh(y_pos, counts, color=colors, height=0.66, edgecolor="#222222", linewidth=0.65)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.set_xlabel("Number of Units of Measure Allowed in Peppol E-Invoices (N = 2,162)")
    ax1.set_xlim(0, 1650)
    ax1.set_title("a", loc="left", pad=6, fontsize=11.0, fontweight="bold")

    for b, cnt in zip(bars, counts):
        pct = 100.0 * cnt / rec20["total_codes"]
        ax1.text(b.get_width() + 18, b.get_y() + b.get_height() / 2, f"{cnt:,} ({pct:.1f}%)", va="center", fontsize=8.2, fontweight="bold" if pct > 10 else "normal")

    n_unusable = rec20["syntactic_valid_but_lcsa_unusable_total"]
    pct_unusable = rec20["syntactic_valid_but_lcsa_unusable_pct"]
    ax1.axvspan(0, 1650, ymin=1.0 - 3.0 / len(categories), ymax=1.0, color="#FDECEC", alpha=0.30, zorder=0)
    ax1.text(
        640,
        4.9,
        f"{pct_unusable:.1f}% of the code list\n({n_unusable:,} valid codes) carries\nno extensive physical or\nworker-hour quantity",
        fontsize=8.1,
        color=PALETTE["vermilion_text"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFF5F5", edgecolor="#D55E00", lw=0.85),
    )

    # Panel B: EXIOBASE v3.11.2 (2024) positive active country-product cells in log-log GHG vs. Work Hours space
    global_south = {"WA", "ID", "IN", "CN", "BR", "MX", "ZA", "WL", "WM", "WF"}
    is_gs = active["region"].isin(global_south)
    n_oecd = int((~is_gs).sum())
    n_gs = int(is_gs.sum())

    ax2.scatter(
        active.loc[~is_gs, "ghg_kgco2e_per_eur"],
        active.loc[~is_gs, "work_hours_total_per_eur"],
        s=9,
        alpha=0.24,
        marker="o",
        color=PALETTE["blue"],
        label=f"OECD / EU / Rest of World (n = {n_oecd:,})",
        rasterized=True,
    )
    ax2.scatter(
        active.loc[is_gs, "ghg_kgco2e_per_eur"],
        active.loc[is_gs, "work_hours_total_per_eur"],
        s=12,
        alpha=0.38,
        marker="^",
        color=PALETTE["amber"],
        label=f"ASEAN / RoW APAC & Global South (n = {n_gs:,})",
        rasterized=True,
    )

    # Highlight the 4 WA benchmark archetypes with distinct diamond marker
    wa_arch = [
        ("Vegetables, fruit, nuts", "A1 Agri-Food", (0.9, 1.5)),
        ("Paper and paper products", "A2 Packaging", (0.0004, 0.5)),
        ("Other land transportation services", "A3 Land Freight", (1.0, 0.012)),
        ("Other business services (74)", "A4 Business/IT", (0.0003, 0.012)),
    ]
    for idx_w, (sec_name, short_lbl, (tx, ty)) in enumerate(wa_arch):
        r = active[(active["region"] == "WA") & (active["sector"] == sec_name)].iloc[0]
        x0, y0 = float(r["ghg_kgco2e_per_eur"]), float(r["work_hours_total_per_eur"])
        ax2.scatter(
            [x0], [y0], s=70, marker="D", color=PALETTE["vermilion"], edgecolor="black", linewidth=0.9, zorder=6,
            label="Product groups studied (A1–A4)" if idx_w == 0 else None,
        )
        ax2.annotate(
            f"{short_lbl} (WA)",
            xy=(x0, y0),
            xytext=(tx, ty),
            fontsize=8.0,
            fontweight="bold",
            color="#7F1D1D",
            arrowprops=dict(arrowstyle="->", color="#7F1D1D", lw=0.8),
            zorder=7,
        )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1e-4, 1e2)
    ax2.set_ylim(1e-4, 3.0)
    ax2.set_xlabel("Greenhouse Gas Emissions per Euro (kg CO$_2$e / EUR, EXIOBASE 2024)")
    ax2.set_ylabel("Working Hours per Euro (hours / EUR)")
    ax2.set_title("b", loc="left", pad=6, fontsize=11.0, fontweight="bold")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
    ax2.grid(True, which="major", ls=":", alpha=0.4)

    save_fig(fig, "fig1_rec20_audit_and_exiobase_space")


def make_fig2() -> None:
    ai_df = pd.read_csv(DATA_DIR / "sim_tier05_ai_accuracy_sweep.csv")
    bf_df = pd.read_csv(DATA_DIR / "sim_tier2_social_backfire_curve.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.7, 8.4))  # JIE: <=174 mm wide
    fig.subplots_adjust(hspace=0.32)

    # Panel A: Tier 0.5 AI Accuracy Sweep (mean across 4 archetypes)
    ai_agg = ai_df.groupby("classifier_accuracy", as_index=False).mean(numeric_only=True)
    x_acc = ai_agg["classifier_accuracy"] * 100.0

    l1 = ax1.plot(x_acc, ai_agg["decision_inversion_rate"] * 100.0, "-o", color=PALETTE["vermilion"], lw=2.2, ms=5, label="Wrong supplier choices (%)")
    l2 = ax1.plot(x_acc, (1.0 - ai_agg["b1_S1_lowcost"]) * 100.0, "--s", color=PALETTE["navy"], lw=1.8, ms=4.5, label="S1 (low-cost, low-standard) not chosen (%)")
    ax1.set_xlabel("AI Classification Accuracy of Ledger Entries (%)")
    ax1.set_ylabel("Share of Tenders (%)")
    ax1.set_ylim(0, 105)
    ax1.set_xlim(48, 102)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l3 = ax1_r.plot(x_acc, ai_agg["malar_S_sector_level"], ":^", color=PALETTE["teal_text"], lw=2.0, ms=5, label="Social-score error, conventional supplier (right)")
    ax1_r.set_ylabel("Conventional Supplier Social Error |ln($\\hat{S}/S$)|", color=PALETTE["teal_text"])
    ax1_r.tick_params(axis="y", colors=PALETTE["teal_text"])
    ax1_r.set_ylim(0.0, 0.90)

    lines = l1 + l2 + l3
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)
    ax1.set_title("a", loc="left", pad=6, fontsize=11.0, fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.4)
    ax1.annotate(
        "Precision–Inversion Paradox:\nat 100% accuracy, S1 wins\n(Cross-Pillar Price Trap)",
        xy=(100, 99.5),
        xytext=(64, 74),
        fontsize=8.0,
        color=PALETTE["vermilion_text"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion_text"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F5", edgecolor="#D55E00", lw=0.7),
    )

    # Panel B: Corollary 1 — Social-Weighting Backfire in Tier 2 (Agri-Food, pQ=1, pL=0)
    tier_styles = [
        ("Truth", "True data", PALETTE["navy"], "-", "o"),
        ("Tier3_UBL_ItemProp", "Tier 3: item details", PALETTE["teal_text"], "--", "s"),
        ("Tier2_UBL_Quantity", "Tier 2: supplier footprints, social score from spending", PALETTE["vermilion"], "-", "^"),
        ("Tier1_UBL_Monetary", "Tier 1: itemized amounts (Price Trap)", PALETTE["grey"], ":", "d"),
    ]
    for t_key, lbl, col, ls, mk in tier_styles:
        sub = bf_df[bf_df["tier"] == t_key]
        ax2.plot(sub["w_S"], sub["s5_win_prob_5supplier"] * 100.0, linestyle=ls, marker=mk, color=col, lw=2.1, ms=4.5, label=lbl)

    ax2.set_xlabel("Weight on Social Impact ($w_S$; environment weight twice the cost weight)")
    ax2.set_ylabel("Tenders Won by S5, Both Improvements (%)")
    ax2.set_ylim(-4, 105)
    ax2.set_xlim(0.03, 0.87)
    ax2.set_title("b", loc="left", pad=6, fontsize=11.0, fontweight="bold")
    ax2.legend(loc="center left", bbox_to_anchor=(0.19, 0.63), frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
    ax2.grid(True, ls=":", alpha=0.4)
    ax2.annotate(
        "Social-Weighting Backfire:\nsocial weight displacing\nenvironmental weight drives\nS5\'s Tier 2 wins to 0%",
        xy=(0.65, 0.5),
        xytext=(0.43, 24),
        fontsize=8.0,
        color=PALETTE["vermilion_text"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion_text"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F5", edgecolor="#D55E00", lw=0.7),
    )

    save_fig(fig, "fig2_ai_paradox_and_social_backfire")


def barycentric_to_xy(w_e: np.ndarray, w_c: np.ndarray, w_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map (w_E, w_C, w_S) on simplex to 2D equilateral triangle:
    Bottom-left = Cost (w_C=1): (0, 0)
    Bottom-right = Social (w_S=1): (1, 0)
    Top = Environment (w_E=1): (0.5, sqrt(3)/2)
    """
    x = 0.5 * w_e + 1.0 * w_s
    y = (np.sqrt(3.0) / 2.0) * w_e
    return x, y


def make_fig3() -> None:
    """4-panel barycentric ternary simplex showing winning supplier across stakeholder weights."""
    from src.run_lcsa_smaa_simulation import simulate_archetype, evaluate_smaa_winners, SUPPLIERS

    rng = np.random.default_rng(20261126)
    exio = pd.read_csv(DATA_DIR / "exiobase_2024_9800_sectors_lcsa.csv")
    # Use A1 Agri-Food (82% KGM in Tier 2) with 600 trials per grid point so Tier 2's partial recovery AND S-backfire are vividly visible!
    sim = simulate_archetype(rng, exio, "WA", "A1_AgriFood", n_trials=600)

    # Generate fine simplex grid
    steps = 45
    pts_w = []
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            k = steps - i - j
            w_e = i / steps
            w_c = j / steps
            w_s = k / steps
            pts_w.append((w_e, w_c, w_s))
    W_grid = np.array(pts_w)
    gx, gy = barycentric_to_xy(W_grid[:, 0], W_grid[:, 1], W_grid[:, 2])

    sup_colors = {
        0: PALETTE["vermilion"],  # S1 Low-cost, low-standard
        1: PALETTE["grey"],       # S2 Baseline
        2: PALETTE["blue"],       # S3 Green-Tech Only
        3: PALETTE["amber"],      # S4 Fair-Wage Only
        4: PALETTE["teal"],       # S5 Integrated Fair+Clean MSME
    }
    sup_hatches = {
        0: "///",
        1: "...",
        2: "\\\\\\",
        3: "xxx",
        4: "",
    }
    sup_codes = {0: "S1", 1: "S2", 2: "S3", 3: "S4", 4: "S5"}

    panels = [
        ("Truth", "a"),
        ("Tier1_UBL_Monetary", "b"),
        ("Tier2_UBL_Quantity", "c"),
        ("Tier3_UBL_ItemProp", "d"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(6.7, 7.9))  # JIE: <=174 mm wide
    fig.subplots_adjust(hspace=0.16, wspace=0.10, bottom=0.17)

    h = np.sqrt(3.0) / 2.0
    for ax, (t_key, panel_letter) in zip(axes.flat, panels):
        E_m, C_m, S_m = sim[t_key]
        dom_winner = np.zeros(len(W_grid), dtype=int)
        for idx, wv in enumerate(W_grid):
            w_rep = np.tile(wv, (E_m.shape[0], 1))
            wins = evaluate_smaa_winners(E_m, C_m, S_m, w_rep)
            counts = np.bincount(wins, minlength=5)
            dom_winner[idx] = int(np.argmax(counts))

        # Filled ternary contour regions with distinct hatches AND dark boundary contours
        ax.tricontourf(
            gx, gy, dom_winner,
            levels=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
            colors=[sup_colors[k] for k in range(5)],
            hatches=[sup_hatches[k] for k in range(5)],
            alpha=0.88,
        )
        if len(np.unique(dom_winner)) > 1:
            ax.tricontour(
                gx, gy, dom_winner,
                levels=[0.5, 1.5, 2.5, 3.5],
                colors="#111111",
                linewidths=1.0,
            )

        # Draw triangle boundary and grid lines
        tri_outline = Polygon([[0, 0], [1, 0], [0.5, h]], closed=True, fill=False, edgecolor="#111111", lw=1.4)
        ax.add_patch(tri_outline)
        for frac in [0.25, 0.50, 0.75]:
            x1, y1 = barycentric_to_xy(frac, 1 - frac, 0)
            x2, y2 = barycentric_to_xy(frac, 0, 1 - frac)
            ax.plot([x1, x2], [y1, y2], color="white", lw=0.6, alpha=0.55)
            x1, y1 = barycentric_to_xy(1 - frac, frac, 0)
            x2, y2 = barycentric_to_xy(0, frac, 1 - frac)
            ax.plot([x1, x2], [y1, y2], color="white", lw=0.6, alpha=0.55)
            x1, y1 = barycentric_to_xy(1 - frac, 0, frac)
            x2, y2 = barycentric_to_xy(0, 1 - frac, frac)
            ax.plot([x1, x2], [y1, y2], color="white", lw=0.6, alpha=0.55)

        # Direct region labels (S1..S5) at zone centroids for colorblind/grayscale readability
        for k in range(5):
            mask_k = dom_winner == k
            if int(mask_k.sum()) >= 15:
                cx, cy = float(np.mean(gx[mask_k])), float(np.mean(gy[mask_k]))
                ax.text(
                    cx, cy, sup_codes[k],
                    ha="center", va="center", fontsize=8.8, fontweight="bold", color="#111111",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#222222", lw=0.8, alpha=0.92),
                    zorder=6,
                )

        ax.text(0.5, h + 0.035, "Environment ($w_E = 1$)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.text(-0.04, -0.035, "Cost ($w_C = 1$)", ha="left", va="top", fontsize=8.8, fontweight="bold")
        ax.text(1.04, -0.035, "Social ($w_S = 1$)", ha="right", va="top", fontsize=8.8, fontweight="bold")

        # Annotate pro-sustainability share on panel
        pro_share = 100.0 * float(np.mean(np.isin(dom_winner, [2, 3, 4])))
        sweat_share = 100.0 * float(np.mean(dom_winner == 0))
        ax.text(
            -0.06,
            0.73,
            f"Improved suppliers (S3–S5): {pro_share:.1f}%\nS1 (low-cost, low-standard): {sweat_share:.1f}%",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CCCCCC", alpha=0.94),
        )

        ax.text(-0.07, h + 0.04, panel_letter, fontsize=11.0, fontweight="bold", ha="left", va="bottom")
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.09, h + 0.09)
        ax.set_aspect("equal")
        ax.axis("off")

    legend_handles = [
        Patch(facecolor=PALETTE["vermilion"], hatch="///", edgecolor="#222222", label="S1: Low-cost, low-standard (12% cheaper, more emissions, lower pay)"),
        Patch(facecolor=PALETTE["grey"], hatch="...", edgecolor="#222222", label="S2: Conventional (sector average)"),
        Patch(facecolor=PALETTE["blue"], hatch="\\\\\\", edgecolor="#222222", label="S3: Green technology (36% fewer emissions, 13% dearer)"),
        Patch(facecolor=PALETTE["amber"], hatch="xxx", edgecolor="#222222", label="S4: Fair wages (46% less social risk, 14% dearer)"),
        Patch(facecolor=PALETTE["teal"], edgecolor="#222222", label="S5: Fair and clean small firm (34% and 44% lower, 18% dearer)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=1, frameon=True, facecolor="white", fontsize=8.0, bbox_to_anchor=(0.5, 0.0))

    save_fig(fig, "fig3_ternary_smaa_simplex")


def make_fig4() -> None:
    grid_df = pd.read_csv(DATA_DIR / "sim_completeness_grid_pQpL.csv")
    reg_df = pd.read_csv(DATA_DIR / "sim_cross_regional_robustness.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.7, 8.9))  # JIE: <=174 mm wide
    fig.subplots_adjust(hspace=0.30)

    # Panel A: 2D Completeness Heatmap (p_Q vs p_L)
    piv = grid_df.pivot(index="p_L", columns="p_Q", values="ranking_credibility_match_rate")
    X, Y = np.meshgrid(piv.columns.values * 100.0, piv.index.values * 100.0)
    Z = piv.values * 100.0

    cf = ax1.contourf(X, Y, Z, levels=np.linspace(0, 100, 11), cmap="YlGnBu")
    cs = ax1.contour(X, Y, Z, levels=[50, 80, 90], colors=["#555555", "#1B365D", "#D55E00"], linewidths=[1.0, 1.4, 2.0], linestyles=["--", "-.", "-"])
    ax1.clabel(cs, fmt="%d%%", fontsize=8.0)
    cbar = fig.colorbar(cf, ax=ax1, pad=0.02)
    cbar.set_label("Draws with True First Choice (%)")

    # Overlay the packaging Tier 2 position (the surface is computed for packaging) and the Tier 3 target
    pts_t2 = [
        ("A2 Packaging\n(Tier 2: count trap)", 18, 0, (6, 22), "s"),
    ]
    for lbl, px, py, (ox, oy), mk in pts_t2:
        ax1.scatter([px], [py], s=70, marker=mk, color=PALETTE["vermilion"], edgecolor="white", linewidth=1.1, zorder=6)
        ax1.annotate(
            lbl,
            xy=(px, py),
            xytext=(px + ox, py + oy),
            fontsize=8.0,
            fontweight="bold",
            color="#7F1D1D",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#D55E00", alpha=0.9),
            arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.8),
            zorder=7,
        )

    # Overlay empirical 2025-2026 OCDS public-procurement coordinates if available
    ocds_json = DATA_DIR / "ocds_empirical_unit_summary.json"
    if ocds_json.exists():
        ocds = json.loads(ocds_json.read_text(encoding="utf-8"))["by_jurisdiction"]
        # Expenditure-weighted completeness (Proposition 3 defines p_Q, p_L as shares of spend)
        de_pq = float(ocds["DE_BMI_2026"]["spend_weighted_p_Q_pct"])
        de_pl = float(ocds["DE_BMI_2026"]["spend_weighted_p_L_pct"])
        th_pq = float(ocds["TH_BMA_2026"]["spend_weighted_p_Q_pct"])
        th_pl = float(ocds["TH_BMA_2026"]["spend_weighted_p_L_pct"])
        ax1.scatter([de_pq], [de_pl], s=80, marker="P", color="#1B365D", edgecolor="white", linewidth=1.1, zorder=8)
        ax1.annotate(
            f"Upper bound from units, EU eForms\n(DE 2026: {de_pq:.1f}%, {de_pl:.1f}%)",
            xy=(de_pq, de_pl),
            xytext=(34, 6),
            fontsize=8.0,
            fontweight="bold",
            color="#1B365D",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#F0F4F8", edgecolor="#1B365D", alpha=0.94),
            arrowprops=dict(arrowstyle="->", color="#1B365D", lw=0.85),
            zorder=8,
        )
        ax1.scatter([max(th_pq, 0.35)], [max(th_pl, 0.35)], s=75, marker="X", color="#1B365D", edgecolor="white", linewidth=1.0, zorder=8)
        ax1.annotate(
            f"Upper bound from units, OCDS\nTH: {th_pq:.2f}%, {th_pl:.2f}%\nUS: 0%, 0%",
            xy=(max(th_pq, 0.35), max(th_pl, 0.35)),
            xytext=(1.5, 52.5),
            fontsize=8.0,
            fontweight="bold",
            color="#1B365D",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#F0F4F8", edgecolor="#1B365D", alpha=0.94),
            arrowprops=dict(arrowstyle="->", color="#1B365D", lw=0.85),
            zorder=8,
        )

    ax1.scatter([95], [95], s=95, marker="*", color="#FFD166", edgecolor="black", linewidth=0.9, zorder=7)
    ax1.annotate("Tier 3 Target\n(95%, 95%)", xy=(95, 95), xytext=(52, 85), fontsize=8.0, fontweight="bold", color="#1B365D", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#1B365D", alpha=0.92), arrowprops=dict(arrowstyle="->", color="#1B365D", lw=0.9))

    ax1.set_xlabel("Spending with Supplier Environmental Data, $p_Q$ (%)")
    ax1.set_ylabel("Spending with Working-Time and Wage Data, $p_L$ (%)")
    ax1.set_title("a", loc="left", pad=6, fontsize=11.0, fontweight="bold")

    # Panel B: Cross-Regional Robustness across 6 EXIOBASE 2024 Regions
    reg_agg = reg_df.groupby(["region", "tier"], as_index=False)["decision_inversion_rate"].mean()
    region_order = ["WA", "ID", "IN", "CN", "DE", "US"]
    region_labels = ["WA\n(Rest of\nAsia-Pacific)", "ID\n(Indonesia)", "IN\n(India)", "CN\n(China)", "DE\n(Germany)", "US\n(USA)"]

    tier_bars = [
        ("Tier0_GL_Gross", "Tier 0: raw ledger", PALETTE["grey"], "///"),
        ("Tier1_UBL_Monetary", "Tier 1: itemized amounts", PALETTE["vermilion"], "xxx"),
        ("Tier2_UBL_Quantity", "Tier 2: supplier env. data", PALETTE["amber"], "..."),
        ("Tier3_UBL_ItemProp", "Tier 3: item details", PALETTE["teal"], ""),
    ]
    x_idx = np.arange(len(region_order))
    width = 0.19
    for k, (t_key, t_lbl, col, ht) in enumerate(tier_bars):
        vals = [
            100.0 * float(reg_agg[(reg_agg["region"] == r) & (reg_agg["tier"] == t_key)]["decision_inversion_rate"].iloc[0])
            for r in region_order
        ]
        bars = ax2.bar(x_idx + (k - 1.5) * width, vals, width=width, color=col, label=t_lbl, edgecolor="#222222", linewidth=0.55)
        if ht:
            for b in bars:
                b.set_hatch(ht)


    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(region_labels, fontsize=8.2)
    ax2.set_ylabel("Wrong Supplier Choices (%)")
    ax2.set_ylim(0, 114)
    ax2.set_title("b", loc="left", pad=6, fontsize=11.0, fontweight="bold")
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
    ax2.grid(True, axis="y", ls=":", alpha=0.4)

    save_fig(fig, "fig4_completeness_surface_and_regions")


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT))
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 JIE figures generated cleanly.")


if __name__ == "__main__":
    main()
