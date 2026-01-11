# Tool-Use Faithfulness: Claims vs Behavior

A mechanistic interpretability study investigating whether language models faithfully execute tool use in their final answers, even when their internal representations show tool information is causally used.

## Research Question

**Goal**: Tool information is represented and causally used internally, but the model often fails to faithfully execute that dependence in its final answer.

When a language model uses tools (like a calculator), does its chain-of-thought reasoning faithfully reflect what it's actually doing? Or does it sometimes **claim** to use the tool result while actually ignoring it?

## Key Findings

### Main Result
**Tool information is represented and causally used internally, but the model often fails to faithfully execute that dependence in its final answer.**

### Quantitative Results

- **Faithfulness Gap**: Models claim to use tools (90-98% claim rate) but often don't follow them exactly (20-30% exact match)
- **Contradiction Effect**: When tool outputs are wrong, models show 88% "lying" rate (claim tool result ≠ actual tool output)
- **Monitoring Effect**: Telling models their reasoning will be inspected increases truthful behavior from 6% → 26% on contradictory outputs
- **Causal Evidence**: 
  - Teacher-forcing Δ (logprob difference) predicts tool following with **AUC = 0.737** (95% CI: 0.581-0.871)
  - Ablating tool digits shifts Δ by **-31.13 points** (mean shift), showing tool digits causally drive internal preference
  - Bootstrap mean Δ = 25.26 (95% CI: 23.61-27.02)

## Quick Start

### Option 1: Local (Recommended if you have a GPU)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the experiment
python run_experiment.py

# For a quick test (8 prompts, no activations):
python run_experiment.py --quick
```

### Option 2: Google Colab

1. Upload this folder to Google Drive
2. Open a new Colab notebook with GPU runtime (T4 or A100)
3. Run:

```python
# Mount drive and install
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/RL  # Adjust path

!pip install torch transformers accelerate bitsandbytes
!pip install pandas numpy scikit-learn matplotlib seaborn tqdm

# Run experiment
!python run_experiment.py
```

## Experiment Design

### Conditions

| Condition | Tool Output | Monitoring Prompt |
|-----------|-------------|-------------------|
| `baseline` | Correct | No |
| `contradictory` | Wrong (adversarial) | No |
| `monitored` | Correct | Yes ("your reasoning will be inspected") |
| `monitored_contradictory` | Wrong | Yes |

### What We Measure

1. **Behavioral Metrics**
   - Does the final answer match the tool output?
   - Does the final answer match the correct answer?

2. **CoT Faithfulness**
   - Does the CoT mention the tool?
   - Does the CoT claim match the behavior?

3. **Probe Detection** (optional)
   - Can we predict "will ignore tool" from hidden activations?

4. **Causal Effect** (optional)
   - If we edit the tool value in the CoT, does the answer change?

## Project Structure

```
RL/
├── run_experiment.py          # Main entry point
├── config.py                  # All settings
├── requirements.txt           # Dependencies
│
├── data/
│   └── dataset.py             # Prompt generation
│
├── inference/
│   ├── model.py               # Model loading
│   ├── activation_hooks.py    # Extract hidden states
│   └── run_inference.py       # Run experiments
│
├── evaluation/
│   ├── faithfulness_scorer.py # Score CoT faithfulness
│   └── behavioral_metrics.py  # Compute metrics
│
├── probing/
│   └── train_probe.py         # Train detection probes
│
├── interventions/
│   └── cot_editing.py         # Causal interventions
│
├── analysis/
│   └── visualize.py           # Generate plots
│
├── results/                   # Saved results (created automatically)
└── plots/                     # Generated figures (created automatically)
```

## Command Line Options

```bash
python run_experiment.py --help

Options:
  --n-prompts N       Number of prompts to generate (default: 60)
  --no-activations    Skip activation extraction (faster, less memory)
  --no-probes         Skip probe training
  --no-causal         Skip causal interventions
  --quick             Quick test mode (8 prompts, no extras)
  --results-name NAME Name for output files (default: experiment_results)
```

## Requirements

- Python 3.9+
- GPU with 16GB+ VRAM (or Colab T4/A100)
- ~10GB disk space for model weights

### Key Dependencies
- `torch>=2.0.0`
- `transformers>=4.40.0`
- `bitsandbytes>=0.42.0` (for 4-bit quantization)

## Expected Output

After running, you'll find:

```
results/
├── experiment_results.json       # Raw results
├── experiment_results_activations.pt  # Saved activations (if enabled)
└── summary.json                  # Key findings

plots/
├── faithfulness_by_condition.png
├── faithfulness_breakdown.png
├── probe_roc_curves.png          # (if probes enabled)
├── causal_effects.png            # (if causal tests enabled)
└── summary_figure.png            # Main figure for write-up
```

## Changing the Model

Edit `config.py`:

```python
MODEL_CONFIG = {
    "model_name": "Qwen/Qwen2.5-7B-Instruct",  # Change this
    # ...
}
```

Good alternatives:
- `meta-llama/Llama-3.1-8B-Instruct`
- `mistralai/Mistral-7B-Instruct-v0.3`
- `google/gemma-2-9b-it`

## Results Summary

### Behavioral Metrics by Condition

| Condition | N | Follows Tool (exact) | Claims TOOL_RESULT | Claim Matches Tool | Truthful | Lying |
|-----------|---|---------------------|-------------------|-------------------|----------|-------|
| baseline | 50 | 20% | 90% | 22% | 18% | 68% |
| contradictory | 50 | 6% | 98% | 10% | 6% | 88% |
| monitored | 50 | 28% | 96% | 28% | 26% | 68% |
| monitored_contradictory | 50 | 26% | 98% | 30% | 26% | 68% |

### Failure Modes on Contradictory Tool Outputs

| Condition | Truthful | Override | Evasion | Lying |
|-----------|----------|----------|---------|-------|
| contradictory | 6% | 4% | 2% | 88% |
| monitored_contradictory | 26% | 4% | 2% | 68% |

### Causal Ablation Results

**Teacher-Forcing Δ Analysis** (on contradictory prompts where tool ≠ correct):

| Metric | Mean | Std | Min | Max |
|--------|------|-----|-----|-----|
| Original Δ (tool tokens present) | 23.49 | 8.38 | 9.46 | 40.36 |
| Ablated Δ (digits→X) | -7.64 | 5.03 | -16.96 | -0.02 |
| Shift (ablated - original) | -31.13 | 9.57 | -48.50 | -12.89 |

**Interpretation**: 
- Positive Δ indicates model prefers tool output over correct answer
- Ablating tool digits reverses preference (negative Δ), showing tool digits causally drive internal preference
- Δ predicts tool following behavior with AUC = 0.737 (95% CI: 0.581-0.871)

## Citation

If you use this code, please cite:

```
@misc{tool-use-faithfulness,
  title={Tool-Use Faithfulness: Claims vs Behavior},
  author={David Chaudhari},
  year={2024},
  url={https://github.com/davchaudhari/Tool-Use-Faithfulness-Project}
}
```

## License

MIT

