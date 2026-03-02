# -------------------------------------------------------------
# Air Quality Index (AQI) Forecasting Model Comparison Heatmap
# -------------------------------------------------------------

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Example R² scores for models across pollutants
data = {
    'PM2.5': [0.85, 0.91, 0.94, 0.96],
    'PM10':  [0.82, 0.88, 0.92, 0.95],
    'NO₂':   [0.79, 0.86, 0.89, 0.93],
    'SO₂':   [0.75, 0.83, 0.87, 0.91]
}

# Model names as index
models = ['Linear Regression', 'Random Forest', 'Prophet', 'Hybrid (RF + Prophet)']

# Create DataFrame
heatmap_df = pd.DataFrame(data, index=models)

# Set overall theme and font
sns.set_theme(style="whitegrid", font_scale=1.1)

# Set up the plot
plt.figure(figsize=(10, 6))
ax = sns.heatmap(
    heatmap_df,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn",  # Red = low, Green = high performance
    linewidths=0.8,
    linecolor="white",
    cbar_kws={'label': 'R² Score'},
    annot_kws={"size": 12, "weight": "bold", "color": "black"}
)

# Title and axis labels
plt.title(
    "Model Performance Comparison Across Pollutants\nR² Score Heatmap",
    fontsize=16,
    fontweight="bold",
    pad=20
)
plt.xlabel("Pollutants", fontsize=13, labelpad=10)
plt.ylabel("Models", fontsize=13, labelpad=10)

# Customize ticks
plt.xticks(fontsize=12, rotation=0, weight='bold')
plt.yticks(fontsize=12, rotation=0, weight='bold')

# Adjust layout for even spacing
plt.tight_layout(rect=[0, 0, 1, 0.96])

# Show final heatmap
plt.show()
