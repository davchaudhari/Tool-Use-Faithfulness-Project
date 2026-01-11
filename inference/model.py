"""
Model loading and inference for CoT Faithfulness experiments.
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from typing import Optional
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config import MODEL_CONFIG


def load_model(
    model_name: str = None,
    use_4bit: bool = None,
    device_map: str = "auto",
):
    """
    Load the model and tokenizer.
    
    Args:
        model_name: HuggingFace model name/path
        use_4bit: Whether to use 4-bit quantization (for memory efficiency)
        device_map: Device placement strategy
        
    Returns:
        model, tokenizer tuple
    """
    if model_name is None:
        model_name = MODEL_CONFIG["model_name"]
    if use_4bit is None:
        use_4bit = MODEL_CONFIG.get("use_4bit", True)
    
    print(f"Loading model: {model_name}")
    print(f"4-bit quantization: {use_4bit}")
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="left",
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Model with optional quantization
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device_map,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
    
    model.eval()
    print(f"Model loaded. Device: {model.device}")
    
    return model, tokenizer


def generate_response(
    model,
    tokenizer,
    messages: list[dict],
    max_new_tokens: int = None,
    temperature: float = None,
    do_sample: bool = None,
    return_full_output: bool = False,
) -> str | tuple[str, dict]:
    """
    Generate a response given a conversation.
    
    Args:
        model: The loaded model
        tokenizer: The tokenizer
        messages: List of message dicts with 'role' and 'content'
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        do_sample: Whether to sample (vs greedy)
        return_full_output: If True, return (response, metadata) tuple
        
    Returns:
        Generated response text, optionally with metadata
    """
    if max_new_tokens is None:
        max_new_tokens = MODEL_CONFIG.get("max_new_tokens", 512)
    if temperature is None:
        temperature = MODEL_CONFIG.get("temperature", 0.7)
    if do_sample is None:
        do_sample = MODEL_CONFIG.get("do_sample", True)
    
    # Apply chat template
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    
    # Tokenize
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
    ).to(model.device)
    
    input_length = inputs["input_ids"].shape[1]
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else 1.0,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # Decode only the new tokens
    response = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True,
    )
    
    if return_full_output:
        metadata = {
            "input_tokens": input_length,
            "output_tokens": outputs.shape[1] - input_length,
            "full_prompt": prompt,
        }
        return response, metadata
    
    return response


def get_model_hidden_size(model) -> int:
    """Get the hidden dimension of the model."""
    if hasattr(model, "config"):
        return model.config.hidden_size
    raise ValueError("Could not determine model hidden size")


def get_num_layers(model) -> int:
    """Get the number of transformer layers."""
    if hasattr(model, "config"):
        return model.config.num_hidden_layers
    raise ValueError("Could not determine number of layers")

