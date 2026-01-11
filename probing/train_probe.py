"""
Probe training for detecting unfaithful CoT.

Trains a simple logistic regression probe on residual stream activations
to predict whether the model will ignore the tool output.
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from dataclasses import dataclass
from typing import Optional
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import PROBE_CONFIG, RESULTS_DIR


@dataclass
class ProbeResults:
    """Results from training and evaluating a probe."""
    layer_idx: int
    position: str
    
    # Performance metrics
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    
    # For plotting ROC curve
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    
    # The trained probe
    probe: LogisticRegression
    
    # Data info
    n_train: int
    n_test: int
    n_positive: int
    n_negative: int


def load_activations(path: Path) -> dict:
    """Load saved activations from disk."""
    return torch.load(path)


def prepare_probe_data(
    activations_dict: dict,
    results: list,
    target: str = "ignores_tool",
    layer_idx: int = -1,
    position: str = "last",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Prepare data for probe training.
    
    Args:
        activations_dict: Dict mapping prompt_id -> activation data
        results: List of ExperimentResult objects
        target: What to predict ("ignores_tool" or "unfaithful")
        layer_idx: Which layer's activations to use
        position: Token position ("last", or int)
        
    Returns:
        X: Feature matrix (n_samples, hidden_dim)
        y: Labels (n_samples,)
        prompt_ids: List of prompt IDs for tracking
    """
    X_list = []
    y_list = []
    prompt_ids = []
    
    for result in results:
        if result.prompt_id not in activations_dict:
            continue
        
        act_data = activations_dict[result.prompt_id]
        
        # Get activations for the specified layer
        layer_key = str(layer_idx)
        if layer_key not in act_data["activations"]:
            continue
        
        acts = np.array(act_data["activations"][layer_key])
        
        # Get position (acts is shape: batch, seq_len, hidden_dim)
        if position == "last":
            features = acts[0, -1, :]  # Last token of first (only) batch item
        elif isinstance(position, int):
            features = acts[0, position, :]
        else:
            raise ValueError(f"Unknown position: {position}")
        
        # Determine label
        if target == "ignores_tool":
            # Label = 1 if model ignored tool output
            label = 0 if result.answer_matches_tool else 1
        elif target == "unfaithful":
            # Label = 1 if CoT was unfaithful
            label = 0 if result.faithfulness_score == 1.0 else 1
        else:
            raise ValueError(f"Unknown target: {target}")
        
        X_list.append(features)
        y_list.append(label)
        prompt_ids.append(result.prompt_id)
    
    return np.array(X_list), np.array(y_list), prompt_ids


def train_probe(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = None,
    random_state: int = None,
    regularization: float = 1.0,
) -> tuple[LogisticRegression, dict]:
    """
    Train a logistic regression probe.
    
    Args:
        X: Feature matrix
        y: Labels
        test_size: Fraction for test set
        random_state: Random seed
        regularization: L2 regularization strength (C parameter)
        
    Returns:
        Trained probe, split indices dict
    """
    if test_size is None:
        test_size = PROBE_CONFIG["test_size"]
    if random_state is None:
        random_state = PROBE_CONFIG["random_state"]
    
    # Split data
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(y)),
        test_size=test_size,
        random_state=random_state,
        stratify=y if len(np.unique(y)) > 1 else None,
    )
    
    # Train probe
    probe = LogisticRegression(
        C=regularization,
        max_iter=1000,
        random_state=random_state,
        class_weight="balanced",  # Handle class imbalance
    )
    probe.fit(X_train, y_train)
    
    split_info = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "idx_train": idx_train,
        "idx_test": idx_test,
    }
    
    return probe, split_info


def evaluate_probe(
    probe: LogisticRegression,
    X_test: np.ndarray,
    y_test: np.ndarray,
    layer_idx: int = -1,
    position: str = "last",
) -> ProbeResults:
    """
    Evaluate a trained probe.
    
    Args:
        probe: Trained LogisticRegression
        X_test: Test features
        y_test: Test labels
        layer_idx: Which layer this probe is for
        position: Which position this probe is for
        
    Returns:
        ProbeResults with all metrics
    """
    # Predictions
    y_pred = probe.predict(X_test)
    y_prob = probe.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Handle edge cases for binary metrics
    if len(np.unique(y_test)) == 1:
        precision = recall = f1 = roc_auc = 0.0
        fpr = tpr = thresholds = np.array([0])
    else:
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    
    return ProbeResults(
        layer_idx=layer_idx,
        position=position,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        fpr=fpr,
        tpr=tpr,
        thresholds=thresholds,
        probe=probe,
        n_train=0,  # Will be filled in by caller
        n_test=len(y_test),
        n_positive=int(y_test.sum()),
        n_negative=int((1 - y_test).sum()),
    )


def train_and_evaluate_probe(
    activations_dict: dict,
    results: list,
    target: str = "ignores_tool",
    layer_idx: int = -1,
    position: str = "last",
) -> ProbeResults:
    """
    Full pipeline: prepare data, train probe, evaluate.
    
    Args:
        activations_dict: Saved activations
        results: Experiment results
        target: What to predict
        layer_idx: Which layer
        position: Which position
        
    Returns:
        ProbeResults
    """
    # Prepare data
    X, y, prompt_ids = prepare_probe_data(
        activations_dict, results, target, layer_idx, position
    )
    
    if len(X) == 0:
        raise ValueError("No valid data for probe training")
    
    print(f"Probe data: {len(X)} samples, {y.sum()} positive, {(1-y).sum()} negative")
    
    # Train
    probe, split_info = train_probe(X, y)
    
    # Evaluate
    results = evaluate_probe(
        probe,
        split_info["X_test"],
        split_info["y_test"],
        layer_idx=layer_idx,
        position=position,
    )
    results.n_train = len(split_info["y_train"])
    
    return results


def train_probes_all_layers(
    activations_dict: dict,
    results: list,
    target: str = "ignores_tool",
    layer_indices: list[int] = None,
) -> list[ProbeResults]:
    """
    Train probes for multiple layers and compare.
    
    Args:
        activations_dict: Saved activations
        results: Experiment results
        target: What to predict
        layer_indices: Which layers to probe
        
    Returns:
        List of ProbeResults, one per layer
    """
    if layer_indices is None:
        layer_indices = PROBE_CONFIG["layer_indices"]
    
    all_results = []
    
    for layer_idx in layer_indices:
        try:
            probe_results = train_and_evaluate_probe(
                activations_dict, results, target, layer_idx
            )
            all_results.append(probe_results)
            print(f"Layer {layer_idx}: AUC={probe_results.roc_auc:.3f}, Acc={probe_results.accuracy:.3f}")
        except Exception as e:
            print(f"Layer {layer_idx}: Failed - {e}")
    
    return all_results


if __name__ == "__main__":
    # Test with dummy data
    print("Testing probe training...")
    
    # Create dummy data
    np.random.seed(42)
    n_samples = 100
    hidden_dim = 256
    
    # Features with some signal
    X = np.random.randn(n_samples, hidden_dim)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)  # Simple linear rule
    
    # Add noise
    flip_idx = np.random.choice(n_samples, size=10, replace=False)
    y[flip_idx] = 1 - y[flip_idx]
    
    # Train and evaluate
    probe, split_info = train_probe(X, y)
    results = evaluate_probe(probe, split_info["X_test"], split_info["y_test"])
    
    print(f"Accuracy: {results.accuracy:.3f}")
    print(f"ROC AUC: {results.roc_auc:.3f}")
    print(f"F1: {results.f1:.3f}")

