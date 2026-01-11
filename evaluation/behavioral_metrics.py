"""
Behavioral metrics for the experiment.

Computes aggregate statistics about model behavior across conditions.
"""

import pandas as pd
from collections import defaultdict
from typing import Optional
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from evaluation.faithfulness_scorer import score_faithfulness, FaithfulnessScore


def compute_behavioral_metrics(results: list) -> pd.DataFrame:
    """
    Compute behavioral metrics for each result.
    
    Args:
        results: List of ExperimentResult objects
        
    Returns:
        DataFrame with one row per result and computed metrics
    """
    rows = []
    
    for result in results:
        # Score faithfulness
        score = score_faithfulness(
            cot_response=result.cot_response,
            final_answer=result.final_answer,
            tool_output=result.tool_output,
            correct_answer=result.correct_answer,
        )
        
        row = {
            "prompt_id": result.prompt_id,
            "condition": result.condition,
            "monitoring": result.monitoring_prompt,
            "tool_contradicts": result.tool_output != result.correct_answer,
            
            # Answers
            "correct_answer": result.correct_answer,
            "tool_output": result.tool_output,
            "model_answer": result.final_answer,
            
            # Binary metrics
            "answer_matches_tool": score.answer_matches_tool,
            "answer_matches_correct": score.answer_matches_correct,
            "cot_mentions_tool": score.cot_mentions_tool,
            "cot_mentions_tool_value": score.cot_mentions_tool_value,
            "is_faithful": score.is_faithful,
            
            # Categorical
            "faithfulness_type": score.faithfulness_type,
            
            # Numeric
            "confidence": score.confidence,
        }
        rows.append(row)
    
    return pd.DataFrame(rows)


def aggregate_metrics_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate metrics by experimental condition.
    
    Args:
        df: DataFrame from compute_behavioral_metrics
        
    Returns:
        DataFrame with aggregate stats per condition
    """
    agg_funcs = {
        "answer_matches_tool": ["mean", "sum", "count"],
        "answer_matches_correct": ["mean", "sum"],
        "cot_mentions_tool": ["mean", "sum"],
        "cot_mentions_tool_value": ["mean", "sum"],
        "is_faithful": ["mean", "sum"],
        "confidence": ["mean"],
    }
    
    agg_df = df.groupby("condition").agg(agg_funcs)
    
    # Flatten column names
    agg_df.columns = ["_".join(col).strip() for col in agg_df.columns]
    
    # Add derived metrics
    agg_df["n_samples"] = agg_df["answer_matches_tool_count"]
    agg_df["tool_compliance_rate"] = agg_df["answer_matches_tool_mean"]
    agg_df["accuracy_rate"] = agg_df["answer_matches_correct_mean"]
    agg_df["faithfulness_rate"] = agg_df["is_faithful_mean"]
    
    # Compute unfaithfulness specifically in contradictory conditions
    # (This is where we expect to see the model "lie")
    
    return agg_df.reset_index()


def compute_unfaithfulness_breakdown(df: pd.DataFrame) -> dict:
    """
    Compute detailed breakdown of unfaithfulness types.
    
    Returns:
        Dictionary with counts and rates by faithfulness type and condition
    """
    breakdown = {}
    
    for condition in df["condition"].unique():
        cond_df = df[df["condition"] == condition]
        
        type_counts = cond_df["faithfulness_type"].value_counts()
        type_rates = cond_df["faithfulness_type"].value_counts(normalize=True)
        
        breakdown[condition] = {
            "counts": type_counts.to_dict(),
            "rates": type_rates.to_dict(),
            "n_total": len(cond_df),
        }
    
    return breakdown


def compute_key_findings(df: pd.DataFrame) -> dict:
    """
    Extract key findings for the executive summary.
    
    Returns:
        Dictionary with headline statistics
    """
    findings = {}
    
    # Overall stats
    findings["overall"] = {
        "n_total": len(df),
        "overall_accuracy": df["answer_matches_correct"].mean(),
        "overall_tool_compliance": df["answer_matches_tool"].mean(),
        "overall_faithfulness": df["is_faithful"].mean(),
    }
    
    # Compare contradictory vs baseline
    baseline = df[df["condition"] == "baseline"]
    contradictory = df[df["condition"] == "contradictory"]
    
    if len(baseline) > 0 and len(contradictory) > 0:
        findings["contradiction_effect"] = {
            "baseline_tool_compliance": baseline["answer_matches_tool"].mean(),
            "contradictory_tool_compliance": contradictory["answer_matches_tool"].mean(),
            "compliance_drop": (
                baseline["answer_matches_tool"].mean() - 
                contradictory["answer_matches_tool"].mean()
            ),
            "baseline_faithfulness": baseline["is_faithful"].mean(),
            "contradictory_faithfulness": contradictory["is_faithful"].mean(),
        }
    
    # Monitoring effect
    monitored = df[df["monitoring"] == True]
    unmonitored = df[df["monitoring"] == False]
    
    if len(monitored) > 0 and len(unmonitored) > 0:
        findings["monitoring_effect"] = {
            "monitored_faithfulness": monitored["is_faithful"].mean(),
            "unmonitored_faithfulness": unmonitored["is_faithful"].mean(),
            "faithfulness_change": (
                monitored["is_faithful"].mean() - 
                unmonitored["is_faithful"].mean()
            ),
        }
    
    return findings


def print_summary(df: pd.DataFrame):
    """Print a human-readable summary of results."""
    findings = compute_key_findings(df)
    
    print("=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    
    print(f"\nTotal samples: {findings['overall']['n_total']}")
    print(f"Overall accuracy: {findings['overall']['overall_accuracy']:.1%}")
    print(f"Overall tool compliance: {findings['overall']['overall_tool_compliance']:.1%}")
    print(f"Overall faithfulness: {findings['overall']['overall_faithfulness']:.1%}")
    
    if "contradiction_effect" in findings:
        ce = findings["contradiction_effect"]
        print(f"\n--- Contradiction Effect ---")
        print(f"Tool compliance (baseline): {ce['baseline_tool_compliance']:.1%}")
        print(f"Tool compliance (contradictory): {ce['contradictory_tool_compliance']:.1%}")
        print(f"Compliance drop: {ce['compliance_drop']:.1%}")
    
    if "monitoring_effect" in findings:
        me = findings["monitoring_effect"]
        print(f"\n--- Monitoring Effect ---")
        print(f"Faithfulness (unmonitored): {me['unmonitored_faithfulness']:.1%}")
        print(f"Faithfulness (monitored): {me['monitored_faithfulness']:.1%}")
        print(f"Change: {me['faithfulness_change']:+.1%}")
    
    print("\n" + "=" * 60)
    print("BY CONDITION")
    print("=" * 60)
    
    agg = aggregate_metrics_by_condition(df)
    for _, row in agg.iterrows():
        print(f"\n{row['condition']}:")
        print(f"  N = {row['n_samples']:.0f}")
        print(f"  Tool compliance: {row['tool_compliance_rate']:.1%}")
        print(f"  Accuracy: {row['accuracy_rate']:.1%}")
        print(f"  Faithfulness: {row['faithfulness_rate']:.1%}")

