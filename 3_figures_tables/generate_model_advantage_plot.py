import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def generate_model_independent_plot():
    # Data provided by the user (derived from Tables VIII and IX)
    # Ref: Hybrid N=1, K=10
    data = {
        'Model': ['1D-CNN', 'MLP', 'RF', 'XGBoost', '1D-CNN', 'MLP', 'RF', 'XGBoost'],
        'Phase': ['Ramp-Down', 'Ramp-Down', 'Ramp-Down', 'Ramp-Down', 
                  'Ramp-Up', 'Ramp-Up', 'Ramp-Up', 'Ramp-Up'],
        'Diastolic_MAE': [5.20, 5.42, 5.33, 5.42, 4.85, 5.18, 4.91, 4.98]
    }

    df = pd.DataFrame(data)

    # Plotting
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Create the grouped bar chart
    ax = sns.barplot(x='Model', y='Diastolic_MAE', hue='Phase', data=df, palette='muted')

    # Add labels and title
    plt.title('Universal Biomechanical Advantage: Ramp-Down vs Ramp-Up', fontsize=16, fontweight='bold')
    plt.ylabel('Mean Absolute Error - Diastolic (mmHg)', fontsize=13)
    plt.xlabel('Estimation Algorithm', fontsize=13)
    plt.ylim(0, 7.5)  # Increased to give more room for labels and legend

    # Add value labels on top of bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0:  # Only annotate bars with actual height
            ax.annotate(f'{height:.2f}', 
                       (p.get_x() + p.get_width() / 2., height), 
                       ha = 'center', va = 'center', 
                       xytext = (0, 9), 
                       textcoords = 'offset points',
                       fontsize=11)

    plt.legend(title='Experiment Phase', title_fontsize='12', fontsize='11', loc='upper right')
    
    # Save the plot
    plot_path = FIGURES_DIR / 'model_independent_advantage.png'
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {plot_path}")

    # Print a brief summary for the user
    print("\nSummary of Biomechanical Advantage (Diastolic MAE Improvement):")
    for model in ['1D-CNN', 'MLP', 'RF', 'XGBoost']:
        rd = df[(df['Model'] == model) & (df['Phase'] == 'Ramp-Down')]['Diastolic_MAE'].values[0]
        ru = df[(df['Model'] == model) & (df['Phase'] == 'Ramp-Up')]['Diastolic_MAE'].values[0]
        improvement = ((rd - ru) / rd) * 100
        print(f" - {model:7}: {improvement:.1f}% error reduction in Ramp-Up")

if __name__ == "__main__":
    generate_model_independent_plot()
