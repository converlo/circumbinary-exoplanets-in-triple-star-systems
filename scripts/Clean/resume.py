import numpy as np
import matplotlib.pyplot as plt
import circumbinary_triples as ct
from datetime import datetime
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ============================================================
# SYSTEM
# ============================================================

system = ct.get("WDS08403+1921")

a_AB = system.binary.orbit.a
a_C = system.companion.orbit.a
a_p = system.planet.orbit.a

m_A = system.binary.m_A
m_B = system.binary.m_B
m_C = system.companion.m_C

e_AB = system.binary.orbit.e
e_C = system.companion.orbit.e

# ============================================================
# BOUNDS (AU)
# ============================================================

a_SZ_in = 1.40 # ±0.01
a_SZ_out = 6.52 # ±0.01
delta_a_sz = 0.01

a_PHZ_in = 1.7
a_PHZ_out = 3.0

HW_in, HW_out = system.Holman_Wiegert()
a_MER = 2.4
a_MER_Gianuzzi = system.Gianuzzi()
#a_MTR = 2.4

# ============================================================
# FIGURE LAYOUT
# ============================================================

fig = plt.figure(figsize=(15, 4))

gs = fig.add_gridspec(
    3, 1,
    height_ratios=[0.4, 3, 3],
    hspace=0
)

# ============================================================
# TITLE AND SYSTEM INFORMATION
# ============================================================

ax_info = fig.add_subplot(gs[0])
ax_info.axis("off")

info = (
    rf"{system.name} system"   
    "\n"
    rf"Earth-like planet  $m_p=10^{{-6}}\,\mathrm{{M}}_\odot$"
    r"  ;  Bond albedo $A=0.3$"
)

ax_info.text(
    0, 0.5, info,
    transform=ax_info.transAxes,
    ha="left",
    va="bottom",
    fontsize=10
)

# ============================================================
# MAIN PLOT
# ============================================================

ax = fig.add_subplot(gs[1])

# Stability zone
ax.axvspan(
    a_SZ_in, a_SZ_out,
#    ymin=0.45, ymax=0.55,
    color="green",
    alpha=0.20,
    label="Stability Zone"
)

# Permanently habitable zone
ax.axvspan(
    a_PHZ_in, a_PHZ_out,
#    ymin=0, ymax=0.35,
    color="blue",
    alpha=0.20,
    label="Permanent Habitable Zone"
)

# Reference boundaries
ax.axvline(HW_in, color="green", linestyle="--", label=f"H&W limit $a_{{in}}=1.05\,\mathrm{{AU}}$  ; $a_{{out}}= 6.34\,\mathrm{{AU}}")
ax.axvline(HW_out, color="green", linestyle="--")
ax.axvline(a_MER, color="blue", linestyle="--", label="MER")
ax.axvline(a_MER_Gianuzzi, color="red", linestyle="--", label="MER_Gianuzzi")
#ax.axvline(a_MTR, color="red", linestyle="--", label="MTR")


x_A = -a_AB * m_B / (m_A + m_B)
x_B =  a_AB * m_A / (m_A + m_B)
x_C = a_C

# Stars
ax.scatter(
    x_A, 0,
    color="red",
    s=m_A * 20,
    zorder=5,
    label=rf"$m_A={m_A}\,\mathrm{{M}}_\odot$"
)

ax.scatter(
    x_B, 0,
    color="orange",
    s=m_B * 20,
    zorder=5,
    label=rf"$m_B={m_B}\,\mathrm{{M}}_\odot$  ;  $a_{{AB}} = 0.38\,\mathrm{{AU}}$  ; $e_{{AB}} = 0.11$"
)

ax.scatter(
    x_C, 0,
    color="gold",
    s=m_C * 20,
    zorder=5,
    label=rf"$m_C={m_C}\,\mathrm{{M}}_\odot$  ;  $a_C=26.17\,\mathrm{{AU}}$  ;  $e_C=0.17$"
)

# Binary orbit: minimum and maximum distances from the barycentre

# Star A
ax.plot(
    [-m_B / (m_A + m_B) * a_AB * (1 + e_AB),
     -m_B / (m_A + m_B) * a_AB * (1 - e_AB)],
    [0, 0],
    color="red",
    linewidth=2,
    solid_capstyle="round"
)

# Star B
ax.plot(
    [m_A / (m_A + m_B) * a_AB * (1 - e_AB),
     m_A / (m_A + m_B) * a_AB * (1 + e_AB)],
    [0, 0],
    color="orange",
    linewidth=2,
    solid_capstyle="round"
)

# Companion orbit: minimum and maximum distance
ax.plot(
    [a_C * (1 - e_C), a_C * (1 + e_C)],
    [0, 0],
    color="gold",
    linewidth=2,
    solid_capstyle="round"
)


# Star labels
ax.text(x_A, 0.06, "A", ha="center", fontsize=10)
ax.text(x_B, 0.06, "B", ha="center", fontsize=10)
ax.text(x_C, 0.06, "C", ha="center", fontsize=10)

# Axes formatting
ax.set_xlabel("Distance from binary's barycenter (AU)")
ax.set_yticks([])
ax.set_ylim(-0.2, 0.3)

ax.set_xlim(
    -1,
    max(a_C * (1 + e_C), a_SZ_out, a_PHZ_out) * 1.08
)

ax.spines["left"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

# ============================================================
# LEGEND
# ============================================================

ax_legend = fig.add_subplot(gs[2])
ax_legend.axis("off")

# Points (stars)
points = [
    Line2D([], [], marker="o", linestyle="None",
           color="red", label=rf"$m_A={m_A}\,\mathrm{{M}}_\odot$"),
    Line2D([], [], marker="o", linestyle="None",
           color="orange", label=rf"$m_B={m_B}\,\mathrm{{M}}_\odot$  ;  $a_{{AB}} = 0.38\,\mathrm{{AU}}$  ;  $e_{{AB}} = 0.11$"),
    Line2D([], [], marker="o", linestyle="None",
           color="gold", label=rf"$m_C={m_C}\,\mathrm{{M}}_\odot$  ;  $a_C=26.17\,\mathrm{{AU}}$  ;  $e_C=0.17$")
]
a_SZ_in = 1.40 # ±0.01
a_SZ_out = 6.52 # ±0.01
# Zones
zones = [
    Patch(facecolor="green", alpha=0.20, label=f"Stability Zone (SZ) \n $a_{{SZ,in}} = {a_SZ_in:.2f}\pm{delta_a_sz:.2f}\,\mathrm{{AU}}$  ;  $a_{{SZ,out}} = {a_SZ_out:.2f}\pm{delta_a_sz:.2f}\,\mathrm{{AU}}$"),
    Patch(facecolor="blue", alpha=0.20, label="Permanent Habitable Zone (PHZ)")
]

# Vertical lines
vlines = [
    Line2D([], [], color="green", linestyle="--", label=rf"H&W limit" "\n" rf"$a_{{HW,in}}=1.05\,\mathrm{{AU}}$  ;  $a_{{HW,out}}= 6.34\,\mathrm{{AU}}$"),
    Line2D([], [], color="blue", linestyle="--", label=rf"Minimum Eccentricity variation Region (MER)" "\n" rf"$a_{{ME}} = 2.40\,\mathrm{{AU}}$"),
    Line2D([], [], color="red", linestyle="--", label="Predicted MER (Gianuzzi et al. 2026)\n" rf"$a_{{\mathrm{{ME, Gianuzzi}}}} = {a_MER_Gianuzzi:.2f}\,\mathrm{{AU}}$")
]

# Three separate legends
ax_legend.axis("off")

for handles, x in zip([points, zones, vlines], [0.17, 0.50, 0.83]):
    legend = ax_legend.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(x, 0.65),
        frameon=False
    )
    ax_legend.add_artist(legend)

# ============================================================
# SAVE FIGURE
# ============================================================

stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

outdir = (
    Path(f"/Users/loic/repository/circumbinary_triples/data/{system.name}")
    / f"resume_{stamp}"
)

outdir.mkdir(parents=True, exist_ok=True)

fig.savefig(
    outdir / "resume.png",
    dpi=300,
)

# plt.show()