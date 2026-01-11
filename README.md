# When is a Model's Chain-of-Thought Lying About Tool Use?

A mechanistic interpretability study investigating CoT faithfulness in tool-using language models.

## Research Question

When a language model uses tools (like a calculator), does its chain-of-thought reasoning faithfully reflect what it's actually doing? Or does it sometimes **claim** to use the tool result while actually ignoring it?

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

## Citation

If you use this code, please cite:

```
@misc{cot-faithfulness-tool-use,
  title={When is a Model's Chain-of-Thought Lying About Tool Use?},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/cot-faithfulness-tool-use}
}
```

## License

MIT

