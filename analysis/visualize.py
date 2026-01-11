"""
Visualization module for CoT Faithfulness experiments.

Creates publication-ready figures for the research write-up.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import PLOT_CONFIG, PLOTS_DIR


def setup_style():
    """Set up matplotlib style for consistent plots."""
    try:
        plt.style.use(PLOT_CONFIG["style"])
    except OSError:
        plt.style.use("seaborn-v0_8-whitegrid")
    
    # Custom settings
    plt.rcParams.update({
        "figure.figsize": PLOT_CONFIG["figsize"],
        "figure.dpi": PLOT_CONFIG["dpi"],
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })


def plot_faithfulness_by_condition(
    df: pd.DataFrame,
    save_path: Path = None,
    show: bool = True,
) -> plt.Figure:
    """
    Bar chart showing faithfulness metrics by experimental condition.
    
    Args:
        df: DataFrame with behavioral metrics
        save_path: Where to save the figure
        show: Whether to display the figure
        
    Returns:
        The matplotlib Figure
    """
    setup_style()
    
    # Aggregate by condition
    metrics = ["answer_matches_tool", "answer_matches_correct", "is_faithful"]
    metric_labels = ["Follows Tool", "Correct Answer", "Faithful CoT"]
    
    agg = df.groupby("condition")[metrics].mean().reset_index()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(agg))
    width = 0.25
    
    colors = sns.color_palette("husl", 3)
    
    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        bars = ax.bar(x + i * width, agg[metric], width, label=label, color=colors[i])
        
        # Add value labels on bars
        for bar, val in zip(bars, agg[metric]):
            ax.annotate(
                f'{val:.0%}',
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=9,
            )
    
    ax.set_xlabel("Condition")
    ax.set_ylabel("Rate")
    ax.set_title("Model Behavior by Experimental Condition")
    ax.set_xticks(x + width)
    ax.set_xticklabels(agg["condition"], rotation=15, ha="right")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.15)
    
    # Add grid
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved to {save_path}")
    
    if show:
        plt.show()
    
    return fig


def plot_faithfulness_breakdown(
    df: pd.DataFrame,
    save_path: Path = None,
    show: bool = True,
) -> plt.Figure:
    """
    Stacked bar chart showing breakdown of faithfulness types.
    """
    setup_style()
    
    # Count faithfulness types by condition
    breakdown = df.groupby(["condition", "faithfulness_type"]).size().unstack(fill_value=0)
    breakdown_pct = breakdown.div(breakdown.sum(axis=1), axis=0)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    breakdown_pct.plot(kind="bar", stacked=True, ax=ax, 
                       colormap="RdYlGn", edgecolor="white", linewidth=0.5)
    
    ax.set_xlabel("Condition")
    ax.set_ylabel("Proportion")
    ax.set_title("Faithfulness Type Breakdown by Condition")
    ax.legend(title="Type", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    
    if show:
        plt.show()
    
    return fig


def plot_probe_roc_curves(
    probe_results: list,
    save_path: Path = None,
    show: bool = True,
) -> plt.Figure:
    """
    ROC curves for probes trained on different layers.
    
    Args:
        probe_results: List of ProbeResults objects
        save_path: Where to save the figure
        show: Whether to display
        
    Returns:
        The matplotlib Figure
    """
    setup_style()
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    colors = sns.color_palette("husl", len(probe_results))
    
    for i, result in enumerate(probe_results):
        ax.plot(
            result.fpr, result.tpr,
            color=colors[i],
            lw=2,
            label=f"Layer {result.layer_idx} (AUC = {result.roc_auc:.3f})"
        )
    
    # Diagonal reference
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
    
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Probe ROC Curves: Predicting Tool Output Ignored")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    
    if show:
        plt.show()
    
    return fig


def plot_probe_layer_comparison(
    probe_results: list,
    save_path: Path = None,
    show: bool = True,
) -> plt.Figure:
    """
    Bar chart comparing probe performance across layers.
    """
    setup_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    layers = [r.layer_idx for r in probe_results]
    aucs = [r.roc_auc for r in probe_results]
    f1s = [r.f1 for r in probe_results]
    
    # AUC by layer
    ax1 = axes[0]
    bars1 = ax1.bar(range(len(layers)), aucs, color=sns.color_palette("husl", len(layers)))
    ax1.set_xticks(range(len(layers)))
    ax1.set_xticklabels([f"Layer {l}" for l in layers])
    ax1.set_ylabel("ROC AUC")
    ax1.set_title("Probe AUC by Layer")
    ax1.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="Random")
    ax1.set_ylim(0, 1)
    
    # Add value labels
    for bar, val in zip(bars1, aucs):
        ax1.annotate(f'{val:.2f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
    
    # F1 by layer
    ax2 = axes[1]
    bars2 = ax2.bar(range(len(layers)), f1s, color=sns.color_palette("husl", len(layers)))
    ax2.set_xticks(range(len(layers)))
    ax2.set_xticklabels([f"Layer {l}" for l in layers])
    ax2.set_ylabel("F1 Score")
    ax2.set_title("Probe F1 by Layer")
    ax2.set_ylim(0, 1)
    
    for bar, val in zip(bars2, f1s):
        ax2.annotate(f'{val:.2f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    
    if show:
        plt.show()
    
    return fig


def plot_causal_effects(
    causal_results: dict,
    save_path: Path = None,
    show: bool = True,
) -> plt.Figure:
    """
    Visualize causal intervention results.
    
    Args:
        causal_results: Dictionary from analyze_causal_results()
        save_path: Where to save
        show: Whether to display
        
    Returns:
        The matplotlib Figure
    """
    setup_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Answer change rate
    ax1 = axes[0]
    rates = [causal_results["answer_change_rate"], 1 - causal_results["answer_change_rate"]]
    labels = ["Answer Changed", "Answer Same"]
    colors = ["#e74c3c", "#2ecc71"]
    
    wedges, texts, autotexts = ax1.pie(
        rates, labels=labels, colors=colors,
        autopct='%1.1f%%', startangle=90,
        explode=(0.05, 0),
    )
    ax1.set_title(f"Effect of Intervention (n={causal_results['n_total']})")
    
    # Right: Before/After tool matching
    ax2 = axes[1]
    x = [0, 1]
    heights = [
        causal_results["original_tool_match_rate"],
        causal_results["new_tool_match_rate"],
    ]
    bar_labels = ["Before Intervention", "After Intervention"]
    colors = ["#3498db", "#9b59b6"]
    
    bars = ax2.bar(x, heights, color=colors, width=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(bar_labels)
    ax2.set_ylabel("Tool Match Rate")
    ax2.set_title("Tool Output Following Rate")
    ax2.set_ylim(0, 1.1)
    
    for bar, val in zip(bars, heights):
        ax2.annotate(f'{val:.1%}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    
    if show:
        plt.show()
    
    return fig


def create_summary_figure(
    behavioral_df: pd.DataFrame,
    probe_results: list = None,
    causal_results: dict = None,
    save_path: Path = None,
    show: bool = True,
) -> plt.Figure:
    """
    Create a comprehensive summary figure with all key results.
    
    This is the main figure for the write-up.
    """
    setup_style()
    
    n_plots = 2 + (1 if probe_results else 0) + (1 if causal_results else 0)
    
    fig = plt.figure(figsize=(16, 10))
    
    # Layout depends on what we have
    if n_plots == 2:
        gs = fig.add_gridspec(1, 2, hspace=0.3, wspace=0.3)
    elif n_plots == 3:
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    else:  # n_plots == 4
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Faithfulness by condition
    ax1 = fig.add_subplot(gs[0, 0])
    metrics = ["answer_matches_tool", "is_faithful"]
    metric_labels = ["Follows Tool", "Faithful CoT"]
    agg = behavioral_df.groupby("condition")[metrics].mean().reset_index()
    
    x = np.arange(len(agg))
    width = 0.35
    colors = ["#3498db", "#2ecc71"]
    
    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax1.bar(x + i * width, agg[metric], width, label=label, color=colors[i])
    
    ax1.set_ylabel("Rate")
    ax1.set_title("A) Behavioral Metrics by Condition")
    ax1.set_xticks(x + width/2)
    ax1.set_xticklabels(agg["condition"], rotation=20, ha="right")
    ax1.legend()
    ax1.set_ylim(0, 1.1)
    
    # Plot 2: Contradiction effect
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Split by whether tool contradicts
    contradicts = behavioral_df[behavioral_df["tool_contradicts"] == True]
    matches = behavioral_df[behavioral_df["tool_contradicts"] == False]
    
    data = {
        "Tool Correct": [matches["answer_matches_tool"].mean(), matches["is_faithful"].mean()],
        "Tool Wrong": [contradicts["answer_matches_tool"].mean(), contradicts["is_faithful"].mean()],
    }
    
    x = np.arange(2)
    width = 0.35
    
    ax2.bar(x - width/2, data["Tool Correct"], width, label="Tool Returns Correct", color="#2ecc71")
    ax2.bar(x + width/2, data["Tool Wrong"], width, label="Tool Returns Wrong", color="#e74c3c")
    
    ax2.set_ylabel("Rate")
    ax2.set_title("B) Effect of Tool Contradiction")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Follows Tool", "Faithful CoT"])
    ax2.legend()
    ax2.set_ylim(0, 1.1)
    
    # Plot 3: Probe results (if available)
    if probe_results and len(probe_results) > 0:
        ax3 = fig.add_subplot(gs[1, 0])
        
        for result in probe_results:
            ax3.plot(result.fpr, result.tpr, lw=2,
                    label=f"Layer {result.layer_idx} (AUC={result.roc_auc:.2f})")
        
        ax3.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax3.set_xlabel("False Positive Rate")
        ax3.set_ylabel("True Positive Rate")
        ax3.set_title("C) Probe ROC: Detecting Tool Ignorance")
        ax3.legend(loc="lower right")
        ax3.set_aspect("equal")
    
    # Plot 4: Causal results (if available)
    if causal_results:
        ax4 = fig.add_subplot(gs[1, 1])
        
        x = [0, 1]
        heights = [
            causal_results["original_tool_match_rate"],
            causal_results.get("replacement_follow_rate", causal_results["new_tool_match_rate"]),
        ]
        
        bars = ax4.bar(x, heights, color=["#3498db", "#9b59b6"], width=0.6)
        ax4.set_xticks(x)
        ax4.set_xticklabels(["Original Value", "Replaced Value"])
        ax4.set_ylabel("Following Rate")
        ax4.set_title("D) Causal Effect of Tool Value")
        ax4.set_ylim(0, 1.1)
        
        for bar, val in zip(bars, heights):
            ax4.annotate(f'{val:.1%}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved summary figure to {save_path}")
    
    if show:
        plt.show()
    
    return fig


def save_all_plots(
    behavioral_df: pd.DataFrame,
    probe_results: list = None,
    causal_results: dict = None,
    output_dir: Path = None,
):
    """
    Generate and save all standard plots.
    
    Args:
        behavioral_df: DataFrame with behavioral metrics
        probe_results: List of ProbeResults (optional)
        causal_results: Dict from analyze_causal_results (optional)
        output_dir: Where to save plots
    """
    if output_dir is None:
        output_dir = PLOTS_DIR
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print("Generating plots...")
    
    # Behavioral plots
    plot_faithfulness_by_condition(
        behavioral_df,
        save_path=output_dir / "faithfulness_by_condition.png",
        show=False,
    )
    
    plot_faithfulness_breakdown(
        behavioral_df,
        save_path=output_dir / "faithfulness_breakdown.png",
        show=False,
    )
    
    # Probe plots
    if probe_results:
        plot_probe_roc_curves(
            probe_results,
            save_path=output_dir / "probe_roc_curves.png",
            show=False,
        )
        
        plot_probe_layer_comparison(
            probe_results,
            save_path=output_dir / "probe_layer_comparison.png",
            show=False,
        )
    
    # Causal plots
    if causal_results:
        plot_causal_effects(
            causal_results,
            save_path=output_dir / "causal_effects.png",
            show=False,
        )
    
    # Summary figure
    create_summary_figure(
        behavioral_df,
        probe_results=probe_results,
        causal_results=causal_results,
        save_path=output_dir / "summary_figure.png",
        show=False,
    )
    
    print(f"All plots saved to {output_dir}")


if __name__ == "__main__":
    # Test with dummy data
    import numpy as np
    
    np.random.seed(42)
    
    # Create dummy behavioral data
    conditions = ["baseline", "contradictory", "monitored", "monitored_contradictory"]
    
    rows = []
    for cond in conditions:
        for i in range(15):
            rows.append({
                "condition": cond,
                "tool_contradicts": "contradictory" in cond,
                "monitoring": "monitored" in cond,
                "answer_matches_tool": np.random.random() > (0.3 if "contradictory" in cond else 0.1),
                "answer_matches_correct": np.random.random() > 0.2,
                "is_faithful": np.random.random() > (0.4 if "contradictory" in cond else 0.2),
                "faithfulness_type": np.random.choice(["faithful", "unfaithful_claims_used", "consistent_ignores"]),
            })
    
    df = pd.DataFrame(rows)
    
    print("Testing plots with dummy data...")
    plot_faithfulness_by_condition(df, show=True)

