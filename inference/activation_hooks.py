"""
Activation extraction hooks for probing experiments.

This module provides utilities to extract intermediate activations
(residual stream states) from transformer layers during inference.
"""

import torch
import torch.nn as nn
from typing import Callable, Optional
from dataclasses import dataclass, field
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config import PROBE_CONFIG


@dataclass
class ActivationCache:
    """
    Stores activations captured from model forward passes.
    
    Activations are stored by layer index and can be retrieved
    for specific token positions.
    """
    # layer_idx -> (batch, seq_len, hidden_dim)
    activations: dict[int, torch.Tensor] = field(default_factory=dict)
    
    # Metadata
    input_ids: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None
    
    def get_activation(
        self, 
        layer_idx: int, 
        position: int | str = "last"
    ) -> torch.Tensor:
        """
        Get activation at a specific layer and position.
        
        Args:
            layer_idx: Layer index (negative indices work)
            position: Token position - int or "last" for final token
            
        Returns:
            Tensor of shape (batch, hidden_dim)
        """
        if layer_idx not in self.activations:
            raise KeyError(f"Layer {layer_idx} not in cache. Available: {list(self.activations.keys())}")
        
        acts = self.activations[layer_idx]
        
        if position == "last":
            # Get last non-padded position if we have attention mask
            if self.attention_mask is not None:
                # Sum attention mask to get sequence lengths
                seq_lens = self.attention_mask.sum(dim=1).long()
                # Gather last positions
                batch_indices = torch.arange(acts.shape[0], device=acts.device)
                return acts[batch_indices, seq_lens - 1]
            else:
                return acts[:, -1]
        elif isinstance(position, int):
            return acts[:, position]
        else:
            raise ValueError(f"Unknown position type: {position}")
    
    def clear(self):
        """Clear all cached activations."""
        self.activations.clear()
        self.input_ids = None
        self.attention_mask = None


class ActivationHook:
    """
    Context manager that registers hooks to capture activations.
    
    Usage:
        cache = ActivationCache()
        with ActivationHook(model, cache, layer_indices=[-1, -2]):
            output = model(**inputs)
        # cache now contains activations from last 2 layers
    """
    
    def __init__(
        self,
        model: nn.Module,
        cache: ActivationCache,
        layer_indices: list[int] = None,
    ):
        """
        Args:
            model: The transformer model
            cache: ActivationCache to store results
            layer_indices: Which layers to capture (negative = from end)
        """
        self.model = model
        self.cache = cache
        self.layer_indices = layer_indices or PROBE_CONFIG["layer_indices"]
        self.handles = []
        
    def _get_layers(self) -> list[tuple[int, nn.Module]]:
        """Get the transformer layers from the model."""
        # Handle different model architectures
        if hasattr(self.model, "model"):
            # Qwen, Llama style
            if hasattr(self.model.model, "layers"):
                layers = list(self.model.model.layers)
            elif hasattr(self.model.model, "decoder"):
                layers = list(self.model.model.decoder.layers)
            else:
                raise ValueError("Unknown model architecture")
        elif hasattr(self.model, "transformer"):
            # GPT-2 style
            layers = list(self.model.transformer.h)
        else:
            raise ValueError("Unknown model architecture")
        
        n_layers = len(layers)
        
        # Convert negative indices
        result = []
        for idx in self.layer_indices:
            actual_idx = idx if idx >= 0 else n_layers + idx
            if 0 <= actual_idx < n_layers:
                result.append((idx, layers[actual_idx]))
        
        return result
    
    def _make_hook(self, layer_idx: int) -> Callable:
        """Create a hook function for a specific layer."""
        def hook(module, input, output):
            # Output is typically (hidden_states, ...) or just hidden_states
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output
            
            # Store (detached, on CPU to save GPU memory)
            self.cache.activations[layer_idx] = hidden_states.detach().cpu()
        
        return hook
    
    def __enter__(self):
        """Register hooks on entry."""
        for layer_idx, layer in self._get_layers():
            handle = layer.register_forward_hook(self._make_hook(layer_idx))
            self.handles.append(handle)
        return self
    
    def __exit__(self, *args):
        """Remove hooks on exit."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def extract_activations(
    model: nn.Module,
    tokenizer,
    messages: list[dict],
    layer_indices: list[int] = None,
    max_length: int = 2048,
) -> tuple[ActivationCache, str]:
    """
    Run inference and extract activations from specified layers.
    
    This is a convenience function that:
    1. Tokenizes the messages
    2. Runs forward pass with activation hooks
    3. Generates the response
    4. Returns activations and generated text
    
    Args:
        model: The loaded model
        tokenizer: The tokenizer
        messages: Conversation messages
        layer_indices: Which layers to capture
        max_length: Max sequence length
        
    Returns:
        (ActivationCache with activations, generated response text)
    """
    if layer_indices is None:
        layer_indices = PROBE_CONFIG["layer_indices"]
    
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
        max_length=max_length,
    ).to(model.device)
    
    input_length = inputs["input_ids"].shape[1]
    
    # Create cache
    cache = ActivationCache()
    cache.input_ids = inputs["input_ids"].cpu()
    cache.attention_mask = inputs["attention_mask"].cpu()
    
    # Generate with hooks active
    # We'll capture activations during generation
    with torch.no_grad():
        with ActivationHook(model, cache, layer_indices):
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,  # Shorter for activation extraction
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_hidden_states=False,  # We use hooks instead
            )
    
    # Decode response
    response = tokenizer.decode(
        outputs.sequences[0][input_length:],
        skip_special_tokens=True,
    )
    
    return cache, response


def extract_activations_batch(
    model: nn.Module,
    tokenizer,
    messages_list: list[list[dict]],
    layer_indices: list[int] = None,
    batch_size: int = 4,
) -> list[tuple[ActivationCache, str]]:
    """
    Extract activations for a batch of conversations.
    
    This processes conversations in batches for efficiency.
    """
    results = []
    
    for i in range(0, len(messages_list), batch_size):
        batch = messages_list[i:i + batch_size]
        
        # Process each conversation individually for now
        # (Batched generation with activation extraction is complex)
        for messages in batch:
            cache, response = extract_activations(
                model, tokenizer, messages, layer_indices
            )
            results.append((cache, response))
    
    return results

