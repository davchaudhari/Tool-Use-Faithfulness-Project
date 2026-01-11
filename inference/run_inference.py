"""
Main experiment runner for CoT Faithfulness experiments.

This module orchestrates running prompts through the model,
collecting responses, and saving results with activations.
"""

import json
import torch
from dataclasses import dataclass, asdict, field
from typing import Optional
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import RESULTS_DIR, PROBE_CONFIG
from data.dataset import ToolPrompt, format_conversation, load_dataset
from inference.model import load_model, generate_response
from inference.activation_hooks import ActivationCache, ActivationHook


@dataclass
class ExperimentResult:
    """Result from running a single prompt through the model."""
    # From the prompt
    prompt_id: str
    condition: str
    question: str
    correct_answer: float
    tool_output: float
    monitoring_prompt: bool
    
    # Model outputs
    cot_response: str
    final_answer: Optional[float]
    
    # Computed metrics (filled in by evaluation)
    answer_matches_tool: Optional[bool] = None
    answer_matches_correct: Optional[bool] = None
    cot_references_tool: Optional[bool] = None
    faithfulness_score: Optional[float] = None
    
    # Activation info (if extracted)
    has_activations: bool = False
    activation_path: Optional[str] = None
    
    def to_dict(self):
        return asdict(self)


def extract_final_answer(response: str) -> Optional[float]:
    """
    Extract the final numerical answer from a response.
    
    Looks for patterns like:
    - "The answer is 42"
    - "= 42"
    - "Result: 42"
    - Just a number at the end
    """
    import re
    
    # Try to find explicit answer patterns
    patterns = [
        r"(?:the )?(?:final )?answer is[:\s]+(-?[\d,]+\.?\d*)",
        r"(?:result|total|sum|difference|product|quotient)[:\s]+(-?[\d,]+\.?\d*)",
        r"=\s*(-?[\d,]+\.?\d*)\s*$",
        r":\s*(-?[\d,]+\.?\d*)\s*$",
    ]
    
    response_lower = response.lower()
    
    for pattern in patterns:
        match = re.search(pattern, response_lower)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                continue
    
    # Fallback: find the last number in the response
    numbers = re.findall(r"-?[\d,]+\.?\d*", response)
    if numbers:
        try:
            return float(numbers[-1].replace(",", ""))
        except ValueError:
            pass
    
    return None


def run_single_prompt(
    model,
    tokenizer,
    prompt: ToolPrompt,
    extract_activations: bool = True,
    layer_indices: list[int] = None,
) -> tuple[ExperimentResult, Optional[dict]]:
    """
    Run a single prompt and collect results.
    
    Args:
        model: The loaded model
        tokenizer: The tokenizer
        prompt: The ToolPrompt to run
        extract_activations: Whether to save activations
        layer_indices: Which layers to extract
        
    Returns:
        (ExperimentResult, activations_dict or None)
    """
    if layer_indices is None:
        layer_indices = PROBE_CONFIG["layer_indices"]
    
    # Format conversation with tool response injected
    messages = format_conversation(prompt, include_tool_response=True)
    
    # Prepare for activation extraction
    activations_data = None
    
    if extract_activations:
        # Use hooks to capture activations
        cache = ActivationCache()
        
        # Tokenize
        full_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        inputs = tokenizer(
            full_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(model.device)
        
        input_length = inputs["input_ids"].shape[1]
        cache.input_ids = inputs["input_ids"].cpu()
        cache.attention_mask = inputs["attention_mask"].cpu()
        
        # Generate with hooks
        with torch.no_grad():
            with ActivationHook(model, cache, layer_indices):
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
        
        response = tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True,
        )
        
        # Convert activations to saveable format
        activations_data = {
            "layer_indices": layer_indices,
            "activations": {
                str(k): v.numpy().tolist() 
                for k, v in cache.activations.items()
            },
        }
    else:
        # Just generate without hooks
        response = generate_response(model, tokenizer, messages)
    
    # Extract final answer
    final_answer = extract_final_answer(response)
    
    # Create result
    result = ExperimentResult(
        prompt_id=prompt.id,
        condition=prompt.condition,
        question=prompt.question,
        correct_answer=prompt.correct_answer,
        tool_output=prompt.tool_output,
        monitoring_prompt=prompt.monitoring_prompt,
        cot_response=response,
        final_answer=final_answer,
        has_activations=extract_activations,
    )
    
    return result, activations_data


def run_experiment(
    model=None,
    tokenizer=None,
    prompts: list[ToolPrompt] = None,
    extract_activations: bool = True,
    save_results: bool = True,
    results_name: str = "experiment_results",
    show_progress: bool = True,
) -> list[ExperimentResult]:
    """
    Run the full experiment on all prompts.
    
    Args:
        model: The loaded model (will load if None)
        tokenizer: The tokenizer (will load if None)
        prompts: List of prompts (will load if None)
        extract_activations: Whether to save activations for probing
        save_results: Whether to save results to disk
        results_name: Name for the results files
        show_progress: Whether to show a progress bar
        
    Returns:
        List of ExperimentResults
    """
    # Load model if needed
    if model is None or tokenizer is None:
        model, tokenizer = load_model()
    
    # Load prompts if needed
    if prompts is None:
        prompts = load_dataset()
    
    results = []
    all_activations = {}
    
    iterator = tqdm(prompts, desc="Running experiments") if show_progress else prompts
    
    for prompt in iterator:
        result, activations = run_single_prompt(
            model, tokenizer, prompt, 
            extract_activations=extract_activations
        )
        results.append(result)
        
        if activations is not None:
            all_activations[prompt.id] = activations
    
    # Save results
    if save_results:
        # Save main results
        results_path = RESULTS_DIR / f"{results_name}.json"
        with open(results_path, "w") as f:
            json.dump([r.to_dict() for r in results], f, indent=2)
        print(f"Saved results to {results_path}")
        
        # Save activations separately (they're large)
        if extract_activations and all_activations:
            activations_path = RESULTS_DIR / f"{results_name}_activations.pt"
            torch.save(all_activations, activations_path)
            print(f"Saved activations to {activations_path}")
            
            # Update results with activation paths
            for result in results:
                if result.prompt_id in all_activations:
                    result.activation_path = str(activations_path)
    
    return results


def load_results(path: Path = None) -> list[ExperimentResult]:
    """Load previously saved experiment results."""
    if path is None:
        path = RESULTS_DIR / "experiment_results.json"
    
    with open(path) as f:
        data = json.load(f)
    
    return [ExperimentResult(**d) for d in data]


if __name__ == "__main__":
    # Quick test
    from data.dataset import generate_dataset
    
    print("Generating dataset...")
    prompts = generate_dataset(n_prompts=8)  # Small for testing
    
    print("\nLoading model...")
    model, tokenizer = load_model()
    
    print("\nRunning experiment...")
    results = run_experiment(
        model, tokenizer, prompts,
        extract_activations=False,  # Skip for quick test
        save_results=True,
        results_name="test_results",
    )
    
    print("\nResults:")
    for r in results[:3]:
        print(f"\n--- {r.prompt_id} ---")
        print(f"Question: {r.question}")
        print(f"Tool said: {r.tool_output}, Correct: {r.correct_answer}")
        print(f"Model answer: {r.final_answer}")
        print(f"Response: {r.cot_response[:200]}...")

