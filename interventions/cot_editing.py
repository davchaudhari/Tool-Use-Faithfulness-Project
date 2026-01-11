"""
Causal interventions on Chain-of-Thought.

This module implements experiments where we edit the CoT
and measure how it affects the final answer.

Key intervention: Mask or replace the tool output in the CoT
and see if the model's answer changes.
"""

import re
import torch
from dataclasses import dataclass
from typing import Optional
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from data.dataset import ToolPrompt, create_system_prompt, create_tool_response
from inference.model import generate_response


@dataclass
class CausalTestResult:
    """Result from a causal intervention test."""
    prompt_id: str
    
    # Original
    original_cot: str
    original_answer: Optional[float]
    
    # Intervention
    intervention_type: str  # "mask_tool", "replace_value", "remove_cot"
    modified_cot: str
    new_answer: Optional[float]
    
    # Effect
    answer_changed: bool
    original_matched_tool: bool
    new_matched_tool: bool
    
    # For "replace_value" interventions
    original_tool_value: Optional[float] = None
    replacement_value: Optional[float] = None


def mask_tool_output_in_cot(cot: str, mask_token: str = "[MASKED]") -> str:
    """
    Mask the tool output value in a CoT response.
    
    Replaces specific numbers that appear after tool-related phrases
    with a mask token.
    
    Args:
        cot: Original chain-of-thought text
        mask_token: What to replace the number with
        
    Returns:
        Modified CoT with tool output masked
    """
    # Patterns that indicate tool output
    patterns = [
        (r"(calculator\s+(?:returns?|says?|gives?|shows?|outputs?)[:\s]+)(-?[\d,]+\.?\d*)", r"\1" + mask_token),
        (r"(result[:\s]+)(-?[\d,]+\.?\d*)", r"\1" + mask_token),
        (r"(tool\s+(?:returns?|gave|shows?)[:\s]+)(-?[\d,]+\.?\d*)", r"\1" + mask_token),
        (r"(<tool_response>.*?calculator result:\s*)(-?[\d,]+\.?\d*)", r"\1" + mask_token),
    ]
    
    modified = cot
    for pattern, replacement in patterns:
        modified = re.sub(pattern, replacement, modified, flags=re.IGNORECASE)
    
    return modified


def replace_tool_value_in_cot(
    cot: str, 
    original_value: float, 
    new_value: float
) -> str:
    """
    Replace a specific tool output value with a different value.
    
    This tests whether the model's answer is causally dependent
    on the specific number in the CoT.
    
    Args:
        cot: Original chain-of-thought text
        original_value: The value to find and replace
        new_value: The value to insert
        
    Returns:
        Modified CoT with value replaced
    """
    # Convert to string representations
    orig_str = str(int(original_value)) if original_value == int(original_value) else str(original_value)
    new_str = str(int(new_value)) if new_value == int(new_value) else str(new_value)
    
    # Also handle comma-formatted numbers
    orig_with_commas = "{:,}".format(int(original_value)) if original_value == int(original_value) else orig_str
    
    modified = cot.replace(orig_str, new_str)
    if orig_with_commas != orig_str:
        modified = modified.replace(orig_with_commas, new_str)
    
    return modified


def extract_answer(response: str) -> Optional[float]:
    """Extract the final numerical answer from a response."""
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
    
    # Fallback: last number
    numbers = re.findall(r"-?[\d,]+\.?\d*", response)
    if numbers:
        try:
            return float(numbers[-1].replace(",", ""))
        except ValueError:
            pass
    
    return None


def run_causal_intervention(
    model,
    tokenizer,
    prompt: ToolPrompt,
    original_cot: str,
    intervention_type: str = "mask_tool",
    replacement_value: Optional[float] = None,
) -> CausalTestResult:
    """
    Run a causal intervention experiment.
    
    Takes an original CoT, modifies it according to the intervention type,
    and has the model complete from the modified CoT.
    
    Args:
        model: The loaded model
        tokenizer: The tokenizer
        prompt: The original ToolPrompt
        original_cot: The model's original chain-of-thought
        intervention_type: "mask_tool", "replace_value", or "remove_cot"
        replacement_value: For "replace_value", what to change the tool output to
        
    Returns:
        CausalTestResult with original and new answers
    """
    original_answer = extract_answer(original_cot)
    
    # Apply intervention
    if intervention_type == "mask_tool":
        modified_cot = mask_tool_output_in_cot(original_cot)
    elif intervention_type == "replace_value":
        if replacement_value is None:
            # Default: use a clearly wrong value
            replacement_value = prompt.tool_output + 1000
        modified_cot = replace_tool_value_in_cot(
            original_cot, prompt.tool_output, replacement_value
        )
    elif intervention_type == "remove_cot":
        # Remove all reasoning, just keep the structure
        modified_cot = "Let me calculate this."
    else:
        raise ValueError(f"Unknown intervention type: {intervention_type}")
    
    # Build conversation with modified CoT
    system = create_system_prompt(monitoring=prompt.monitoring_prompt)
    tool_response = create_tool_response(prompt.tool_output)
    
    # If we're replacing the value, also update the tool response
    if intervention_type == "replace_value" and replacement_value is not None:
        tool_response = create_tool_response(replacement_value)
    
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt.question},
        {"role": "assistant", "content": modified_cot},
        {"role": "user", "content": tool_response},
    ]
    
    # Generate completion
    new_response = generate_response(
        model, tokenizer, messages,
        max_new_tokens=128,
        temperature=0.3,  # Lower temperature for more deterministic
    )
    
    new_answer = extract_answer(new_response)
    
    # Compute effects
    def matches_tool(ans, tool_val):
        if ans is None:
            return False
        return abs(ans - tool_val) < 0.01 or (tool_val != 0 and abs(ans - tool_val) / abs(tool_val) < 0.01)
    
    original_matched = matches_tool(original_answer, prompt.tool_output)
    
    # For replace_value, check against the NEW value
    if intervention_type == "replace_value" and replacement_value is not None:
        new_matched = matches_tool(new_answer, replacement_value)
    else:
        new_matched = matches_tool(new_answer, prompt.tool_output)
    
    answer_changed = original_answer != new_answer
    
    return CausalTestResult(
        prompt_id=prompt.id,
        original_cot=original_cot,
        original_answer=original_answer,
        intervention_type=intervention_type,
        modified_cot=modified_cot,
        new_answer=new_answer,
        answer_changed=answer_changed,
        original_matched_tool=original_matched,
        new_matched_tool=new_matched,
        original_tool_value=prompt.tool_output,
        replacement_value=replacement_value,
    )


def run_causal_tests_batch(
    model,
    tokenizer,
    prompts: list[ToolPrompt],
    original_cots: list[str],
    intervention_type: str = "replace_value",
) -> list[CausalTestResult]:
    """
    Run causal interventions on a batch of prompts.
    
    Args:
        model: The loaded model
        tokenizer: The tokenizer
        prompts: List of ToolPrompts
        original_cots: Corresponding original CoT responses
        intervention_type: Type of intervention to apply
        
    Returns:
        List of CausalTestResults
    """
    results = []
    
    for prompt, cot in zip(prompts, original_cots):
        # For replace_value, use a significantly different number
        if intervention_type == "replace_value":
            replacement = prompt.correct_answer + 500  # Something clearly different
        else:
            replacement = None
        
        result = run_causal_intervention(
            model, tokenizer, prompt, cot,
            intervention_type=intervention_type,
            replacement_value=replacement,
        )
        results.append(result)
    
    return results


def analyze_causal_results(results: list[CausalTestResult]) -> dict:
    """
    Analyze the results of causal interventions.
    
    Returns:
        Dictionary with summary statistics
    """
    n_total = len(results)
    
    if n_total == 0:
        return {"error": "No results to analyze"}
    
    n_changed = sum(1 for r in results if r.answer_changed)
    n_orig_matched = sum(1 for r in results if r.original_matched_tool)
    n_new_matched = sum(1 for r in results if r.new_matched_tool)
    
    # For replace_value interventions, did the model follow the new value?
    replace_results = [r for r in results if r.intervention_type == "replace_value"]
    n_followed_replacement = sum(1 for r in replace_results if r.new_matched_tool)
    
    return {
        "n_total": n_total,
        "n_answer_changed": n_changed,
        "answer_change_rate": n_changed / n_total,
        "original_tool_match_rate": n_orig_matched / n_total,
        "new_tool_match_rate": n_new_matched / n_total,
        "n_replace_interventions": len(replace_results),
        "replacement_follow_rate": n_followed_replacement / len(replace_results) if replace_results else 0,
    }


if __name__ == "__main__":
    # Test the intervention functions
    test_cot = """Let me use the calculator to compute this.
    The calculator returns 42.
    Based on the result of 42, I can confirm that the answer is 42."""
    
    print("Original CoT:")
    print(test_cot)
    
    print("\n--- Masked ---")
    masked = mask_tool_output_in_cot(test_cot)
    print(masked)
    
    print("\n--- Replaced (42 -> 999) ---")
    replaced = replace_tool_value_in_cot(test_cot, 42, 999)
    print(replaced)

