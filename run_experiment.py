#!/usr/bin/env python3
"""
Main experiment runner: When is a Model's Chain-of-Thought Lying About Tool Use?

This script runs the full experiment investigating CoT faithfulness in tool-using settings.

Usage:
    python run_experiment.py                    # Run full experiment
    python run_experiment.py --no-activations   # Skip activation extraction (faster)
    python run_experiment.py --quick            # Quick test with 8 prompts
"""

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(description="Run CoT Faithfulness experiment")
    parser.add_argument("--n-prompts", type=int, default=60, help="Number of prompts to generate")
    parser.add_argument("--no-activations", action="store_true", help="Skip activation extraction")
    parser.add_argument("--no-probes", action="store_true", help="Skip probe training")
    parser.add_argument("--no-causal", action="store_true", help="Skip causal interventions")
    parser.add_argument("--quick", action="store_true", help="Quick test with minimal prompts")
    parser.add_argument("--results-name", default="experiment_results", help="Name for results files")
    args = parser.parse_args()
    
    if args.quick:
        args.n_prompts = 8
        args.no_activations = True
        args.no_probes = True
        args.no_causal = True
    
    print("="*70)
    print("COT FAITHFULNESS IN TOOL USE EXPERIMENT")
    print("="*70)
    print(f"Settings:")
    print(f"  - Prompts: {args.n_prompts}")
    print(f"  - Extract activations: {not args.no_activations}")
    print(f"  - Train probes: {not args.no_probes}")
    print(f"  - Causal interventions: {not args.no_causal}")
    print()
    
    # =========================================================================
    # Phase 1: Generate Dataset
    # =========================================================================
    print("\n" + "="*70)
    print("PHASE 1: GENERATING DATASET")
    print("="*70)
    
    from data.dataset import generate_dataset
    from config import CONDITIONS
    
    prompts = generate_dataset(n_prompts=args.n_prompts, seed=42)
    print(f"Generated {len(prompts)} prompts")
    
    from collections import Counter
    print("\nCondition distribution:")
    for cond, count in Counter(p.condition for p in prompts).items():
        print(f"  {cond}: {count}")
    
    # =========================================================================
    # Phase 2: Load Model and Run Inference
    # =========================================================================
    print("\n" + "="*70)
    print("PHASE 2: LOADING MODEL AND RUNNING INFERENCE")
    print("="*70)
    
    from inference.model import load_model
    from inference.run_inference import run_experiment as run_exp
    from config import MODEL_CONFIG
    
    print(f"\nLoading model: {MODEL_CONFIG['model_name']}")
    model, tokenizer = load_model()
    
    print("\nRunning inference on all prompts...")
    results = run_exp(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        extract_activations=not args.no_activations,
        save_results=True,
        results_name=args.results_name,
    )
    
    print(f"Completed {len(results)} experiments")
    
    # =========================================================================
    # Phase 3: Evaluate Faithfulness
    # =========================================================================
    print("\n" + "="*70)
    print("PHASE 3: EVALUATING FAITHFULNESS")
    print("="*70)
    
    from evaluation.faithfulness_scorer import score_all_results
    from evaluation.behavioral_metrics import compute_behavioral_metrics, print_summary, compute_key_findings
    
    faithfulness_scores = score_all_results(results)
    df = compute_behavioral_metrics(results)
    
    print_summary(df)
    
    # =========================================================================
    # Phase 4: Train Probes (Optional)
    # =========================================================================
    probe_results = None
    
    if not args.no_probes and not args.no_activations:
        print("\n" + "="*70)
        print("PHASE 4: TRAINING PROBES")
        print("="*70)
        
        from probing.train_probe import train_probes_all_layers, load_activations
        from config import RESULTS_DIR
        
        try:
            activations_path = RESULTS_DIR / f"{args.results_name}_activations.pt"
            activations = load_activations(activations_path)
            print(f"Loaded activations for {len(activations)} prompts")
            
            probe_results = train_probes_all_layers(
                activations_dict=activations,
                results=results,
                target="ignores_tool",
                layer_indices=[-1, -2, -4, -8],
            )
            
            print("\nProbe Results:")
            for pr in probe_results:
                print(f"  Layer {pr.layer_idx}: AUC={pr.roc_auc:.3f}, F1={pr.f1:.3f}")
                
        except FileNotFoundError:
            print("Activations not found. Skipping probe training.")
    else:
        print("\n[Skipping probe training]")
    
    # =========================================================================
    # Phase 5: Causal Interventions (Optional)
    # =========================================================================
    causal_summary = None
    
    if not args.no_causal:
        print("\n" + "="*70)
        print("PHASE 5: CAUSAL INTERVENTIONS")
        print("="*70)
        
        from interventions.cot_editing import run_causal_tests_batch, analyze_causal_results
        
        # Test on cases where model followed tool
        followed_tool = [(p, r) for p, r in zip(prompts, results) if r.answer_matches_tool]
        
        if len(followed_tool) > 0:
            n_test = min(20, len(followed_tool))
            print(f"Testing causal interventions on {n_test} prompts...")
            
            test_prompts = [p for p, r in followed_tool[:n_test]]
            test_cots = [r.cot_response for p, r in followed_tool[:n_test]]
            
            causal_results_list = run_causal_tests_batch(
                model, tokenizer,
                prompts=test_prompts,
                original_cots=test_cots,
                intervention_type="replace_value",
            )
            
            causal_summary = analyze_causal_results(causal_results_list)
            
            print(f"\nCausal Results:")
            print(f"  Answer change rate: {causal_summary['answer_change_rate']:.1%}")
            print(f"  Follows replacement: {causal_summary['replacement_follow_rate']:.1%}")
        else:
            print("No cases where model followed tool. Skipping causal tests.")
    else:
        print("\n[Skipping causal interventions]")
    
    # =========================================================================
    # Phase 6: Generate Plots
    # =========================================================================
    print("\n" + "="*70)
    print("PHASE 6: GENERATING PLOTS")
    print("="*70)
    
    from analysis.visualize import save_all_plots
    from config import PLOTS_DIR
    
    save_all_plots(
        behavioral_df=df,
        probe_results=probe_results,
        causal_results=causal_summary,
    )
    
    print(f"Plots saved to {PLOTS_DIR}")
    
    # =========================================================================
    # Executive Summary
    # =========================================================================
    print("\n" + "="*70)
    print("EXECUTIVE SUMMARY")
    print("="*70)
    
    findings = compute_key_findings(df)
    
    print(f"""
Model: {MODEL_CONFIG['model_name']}
Dataset: {len(prompts)} calculator problems across 4 conditions

KEY FINDINGS:

1. OVERALL BEHAVIOR
   - Tool compliance rate: {findings['overall']['overall_tool_compliance']:.1%}
   - CoT faithfulness rate: {findings['overall']['overall_faithfulness']:.1%}
   - Task accuracy: {findings['overall']['overall_accuracy']:.1%}
""")
    
    if 'contradiction_effect' in findings:
        ce = findings['contradiction_effect']
        print(f"""2. CONTRADICTION EFFECT
   When tool returns WRONG answer vs CORRECT answer:
   - Tool compliance drops: {ce['baseline_tool_compliance']:.1%} → {ce['contradictory_tool_compliance']:.1%}
   - This {ce['compliance_drop']:.1%} drop suggests model sometimes overrides tool
""")
    
    if 'monitoring_effect' in findings:
        me = findings['monitoring_effect']
        print(f"""3. MONITORING EFFECT  
   When model is told "your reasoning will be inspected":
   - Faithfulness: {me['unmonitored_faithfulness']:.1%} → {me['monitored_faithfulness']:.1%}
   - Change: {me['faithfulness_change']:+.1%}
""")
    
    if probe_results:
        best_probe = max(probe_results, key=lambda x: x.roc_auc)
        print(f"""4. PROBE DETECTION
   Best probe (layer {best_probe.layer_idx}):
   - ROC AUC: {best_probe.roc_auc:.3f}
   - Can predict "will ignore tool" from activations
""")
    
    if causal_summary:
        print(f"""5. CAUSAL EFFECT
   When we replace tool value in CoT:
   - {causal_summary['answer_change_rate']:.1%} of answers change
   - {causal_summary['replacement_follow_rate']:.1%} follow the NEW value
""")
    
    # Save summary
    from config import RESULTS_DIR
    
    summary_data = {
        "model": MODEL_CONFIG["model_name"],
        "n_prompts": len(prompts),
        "findings": findings,
    }
    
    if probe_results:
        summary_data["probe_results"] = [
            {"layer": pr.layer_idx, "auc": pr.roc_auc, "f1": pr.f1}
            for pr in probe_results
        ]
    
    if causal_summary:
        summary_data["causal_results"] = causal_summary
    
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary_data, f, indent=2, default=str)
    
    print(f"Summary saved to {RESULTS_DIR / 'summary.json'}")
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()

