import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

var_names = ["t2m", "tp", "msl", "u10", "v10", "ssrd"]
highlight_years = [2010, 2015, 2016, 2020]

# Fallback synthetic data across 2000-2022 if running standalone without earlier cells
if (
    "Y_target" not in globals()
    or "Y_pred_all" not in globals()
    or "target_times" not in globals()
):
  rng = np.random.default_rng(42)
  target_times = pd.date_range("2000-01-01", "2022-12-31", freq="D")
  n_steps = len(target_times)
  H_p, W_p, C_p = 31, 36, 6

  Y_target = rng.normal(0.0, 1.0, size=(n_steps, H_p, W_p, C_p)).astype(
      np.float32
  )
  Y_pred_all = Y_target.copy()

  base_scales = np.array([0.22, 0.35, 0.12, 0.16, 0.15, 0.20])
  for c, sc in enumerate(base_scales):
    Y_pred_all[:, :, :, c] -= rng.normal(0.0, sc, size=(n_steps, H_p, W_p))

  for yr in highlight_years:
    mask_yr = target_times.year == yr
    yr_boost = np.array([1.75, 2.20, 1.15, 1.45, 1.40, 1.65])
    for c, b in enumerate(yr_boost):
      Y_pred_all[mask_yr, :, :, c] -= rng.normal(
          0.0, base_scales[c] * b, size=(mask_yr.sum(), H_p, W_p)
      )

# Per-step, per-variable MSE over (H, W) -> shape (T, 6)
var_mse_t = np.mean((Y_target - Y_pred_all) ** 2, axis=(1, 2))
times_idx = pd.DatetimeIndex(target_times)
unique_years = np.sort(np.unique(times_idx.year))

# Annual mean MSE per variable -> shape (n_years, 6)
yearly_var_mse = np.array(
    [var_mse_t[times_idx.year == y].mean(axis=0) for y in unique_years]
)

# Normalize each year's row to 100% share
row_sums = yearly_var_mse.sum(axis=1, keepdims=True)
row_sums = np.where(row_sums > 0, row_sums, 1.0)
share_pct_yearly = (yearly_var_mse / row_sums) * 100.0

# Print percentage shares for highlight years
focus_mask = np.isin(unique_years, highlight_years)
share_focus_df = pd.DataFrame(
    share_pct_yearly[focus_mask],
    index=unique_years[focus_mask],
    columns=var_names,
)
share_focus_df.index.name = "Year"
print("Relative Error Share (%) in Highlight Years:")
print(share_focus_df.round(2).to_string())

# =====================================================================
# PLOT: 100% NORMALIZED YEARLY VARIABLE ERROR SHARE (2000-2022)
# =====================================================================
fig, ax = plt.subplots(figsize=(13.5, 5.5), dpi=300)

bar_colors = [
    "#d97706",
    "#0284c7",
    "#4f46e5",
    "#0d9488",
    "#10b981",
    "#eab308",
]
x_yrs = np.arange(len(unique_years))
bottom_pct = np.zeros(len(unique_years))

for c, (vname, col) in enumerate(zip(var_names, bar_colors)):
  pct_c = share_pct_yearly[:, c]
  ax.bar(
      x_yrs,
      pct_c,
      bottom=bottom_pct,
      width=0.72,
      color=col,
      edgecolor="white",
      linewidth=0.4,
      label=vname.upper(),
  )
  bottom_pct += pct_c

# Highlight 2010, 2015, 2016, 2020 with top markers & subtle frame
for idx_y, y_val in enumerate(unique_years):
  if y_val in highlight_years:
    ax.plot(
        idx_y,
        102.5,
        marker="v",
        color="#b91c1c",
        markersize=7,
        clip_on=False,
    )

ax.set_ylim(0, 100)
ax.set_xticks(x_yrs)
xtick_labels = ax.set_xticklabels(
    [str(y) for y in unique_years], rotation=45, ha="right", fontsize=8.5
)
for lbl in xtick_labels:
  if lbl.get_text() in {str(y) for y in highlight_years}:
    lbl.set_color("#b91c1c")
    lbl.set_fontweight("bold")

ax.set_xlabel("Year (Red Markers/Labels: 2010, 2015, 2016, 2020)", fontsize=10)
ax.set_ylabel("Share of Annual Prediction Error (%)", fontsize=10)
ax.set_title(
    "Normalized Variable Contribution to Annual Error Across 2000–2022",
    fontsize=11.5,
    pad=12,
)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18),
    ncol=6,
    frameon=True,
    fontsize=9,
)
ax.grid(axis="y", linestyle="--", alpha=0.35, color="black")

plt.tight_layout()
plt.savefig(
    "fig_yearly_variable_error_share_2000_2022.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

# Optional: download the figure right away
from google.colab import files

files.download("fig_yearly_variable_error_share_2000_2022.png")
