import matplotlib.pyplot as plt
import os

# Data from experiment results
search_ranges = [4, 8, 16, 32, 64]
entropies = [1.6964, 1.5728, 1.4992, 1.4905, 1.4806]  # BPP
times = [1.24, 4.19, 15.92, 58.33, 229.95]  # seconds

# Create dual-axis plot
fig, ax1 = plt.subplots(figsize=(10, 6))

# Left Y-axis: Execution Time (red)
time_color = 'tab:red'
ax1.set_xlabel('Search Range (p)', fontsize=11)
ax1.set_ylabel('Execution Time (seconds)', color=time_color, fontsize=11)
ax1.plot(search_ranges, times, color=time_color, marker='o', linewidth=2, label='Execution Time')
ax1.tick_params(axis='y', labelcolor=time_color)
ax1.set_xticks(search_ranges)
ax1.grid(True, alpha=0.3, linestyle='--')

# Right Y-axis: Residual Entropy (blue)
ax2 = ax1.twinx()
entropy_color = 'tpaab:blue'
ax2.set_ylabel('Residual Entropy (bpp)', color=entropy_color, fontsize=11)
ax2.plot(search_ranges, entropies, color=entropy_color, marker='s', linestyle='--', linewidth=2, label='Entropy')
ax2.tick_params(axis='y', labelcolor=entropy_color)

plt.title("The Cost of Searching: Search Range vs Time vs Compression Quality", fontsize=12, fontweight='bold')
fig.tight_layout()

# Save plot to figures directory
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/parameter_sweep_plot.png", dpi=150, bbox_inches='tight')
print("Plot saved to: figures/parameter_sweep_plot.png")

plt.show()
