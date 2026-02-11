"""FedWAvgM (Federated Weighted Averaging with Momentum) implementation.

FedWAvgM improves upon FedAvgM by adding adaptive weighted aggregation while keeping
the momentum mechanism. Each client's model update is weighted by data quality,
sample size, and training progress so that higher-quality data contributes more to
the global model. An L2 regularization (proximal) term is added to prevent large
local updates from hurting the global model, especially under data imbalance and
label inconsistency.

Algorithm highlights:
- Keeps FedAvgM momentum for smoother updates
- Adaptive weighted aggregation with weights driven by:
  1. Data quality: measured by training accuracy
  2. Sample size: clients with more data get higher weight
  3. Training progress: measured by loss improvement (larger decrease -> higher weight)
- Combined weighting: w = alpha*quality_weight + beta*sample_weight + gamma*progress_weight
- L2 regularization (proximal term) to keep local updates from drifting too far from global
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from federated_utils import train_epoch, validate


def train_epoch_fedwavgm(model, train_loader, criterion, optimizer, device, 
                        global_model, mu, client_id=None, desc="Training", use_phase=False):
    """Run one training epoch for a single client (FedWAvgM with L2 regularization).
    
    Args:
        model: Client model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device
        global_model: Global model (for regularization term)
        mu: L2 regularization coefficient (how close local updates stay to global)
        client_id: Client ID (optional)
        desc: Progress bar description
        use_phase: Whether to use phase information
    
    Returns:
        avg_loss: Average loss
        accuracy: Accuracy
    """
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    progress_desc = f"Client {client_id + 1} {desc}" if client_id is not None else desc
    pbar = tqdm(train_loader, desc=progress_desc, leave=False, ncols=100)

    # Get global model parameters
    global_params = {name: param.data.clone() for name, param in global_model.named_parameters()}

    for batch_data in pbar:
        if use_phase:
            inputs, phase, labels = batch_data
            inputs, phase, labels = inputs.to(device), phase.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs, phase)
        else:
            inputs, labels = batch_data
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
        
        loss = criterion(outputs, labels)
        
        # Add L2 regularization (proximal term) to keep local updates close to global model
        reg_loss = 0.0
        for name, param in model.named_parameters():
            if name in global_params:
                reg_loss += torch.norm(param - global_params[name].to(device)) ** 2
        loss += (mu / 2) * reg_loss
        
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        preds = torch.sigmoid(outputs).detach().cpu()
        all_preds.append(preds.numpy())
        all_labels.append(labels.cpu().numpy())

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    from sklearn.metrics import accuracy_score
    avg_loss = running_loss / len(train_loader)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    pred_labels = (all_preds > 0.5).astype(int)
    accuracy = accuracy_score(all_labels, pred_labels)

    return avg_loss, accuracy


def compute_adaptive_weights(client_accuracies, data_sizes, client_losses, 
                             previous_losses=None, alpha=0.5, beta_weight=0.3, gamma=0.2):
    """Compute adaptive weight for each client.
    
    Args:
        client_accuracies: List of client training accuracies
        data_sizes: List of client data sizes
        client_losses: List of current-round client losses
        previous_losses: List of previous-round losses (for loss improvement); if None, use current loss only
        alpha: Data quality weight (accuracy), default 0.5
        beta_weight: Sample size weight, default 0.3 (distinct from momentum beta)
        gamma: Training progress weight (loss improvement), default 0.2
    
    Returns:
        weights: Normalized weight list (sum to 1)
    """
    num_clients = len(client_accuracies)
    weights = np.zeros(num_clients)
    
    # 1. Data quality weight (based on accuracy); higher accuracy -> higher weight
    quality_weights = np.array(client_accuracies)
    # Normalize to [0, 1]
    if quality_weights.max() > quality_weights.min():
        quality_weights = (quality_weights - quality_weights.min()) / (quality_weights.max() - quality_weights.min())
    else:
        quality_weights = np.ones(num_clients) / num_clients
    
    # 2. Sample size weight (more data -> higher weight)
    sample_weights = np.array(data_sizes, dtype=float)
    sample_weights = sample_weights / sample_weights.sum()
    
    # 3. Training progress weight (based on loss improvement)
    if previous_losses is not None and len(previous_losses) == num_clients:
        # Loss improvement: larger decrease -> higher weight
        loss_improvements = np.array(previous_losses) - np.array(client_losses)
        loss_improvements = np.maximum(loss_improvements, 0)
        if loss_improvements.max() > loss_improvements.min():
            progress_weights = (loss_improvements - loss_improvements.min()) / \
                              (loss_improvements.max() - loss_improvements.min() + 1e-8)
        else:
            progress_weights = np.ones(num_clients) / num_clients
    else:
        # No history: use inverse loss (lower loss -> higher weight)
        loss_inv = 1.0 / (np.array(client_losses) + 1e-8)
        progress_weights = loss_inv / loss_inv.sum()
    
    # Combined: w = alpha*quality + beta*sample + gamma*progress
    weights = alpha * quality_weights + beta_weight * (sample_weights * num_clients) + gamma * progress_weights
    
    # Normalize so weights sum to 1
    weights = weights / (weights.sum() + 1e-8)
    
    return weights.tolist()


def federated_weighted_averaging_with_momentum(models, weights, momentum_buffer=None, beta=0.9):
    """Federated weighted averaging with momentum (FedWAvgM core): aggregate client models by adaptive weights and momentum.
    
    Args:
        models: List of client models
        weights: Per-client weights (should be normalized, sum to 1)
        momentum_buffer: Previous global model params (momentum buffer); if None, use plain weighted average
        beta: Momentum coefficient, typically in [0.8, 0.99]
    
    Returns:
        Updated momentum buffer for next round
    """
    model_params = [model.state_dict() for model in models]
    weighted_params = model_params[0].copy()

    # Compute weighted average for current round
    for key in weighted_params:
        weighted_sum = torch.zeros_like(model_params[0][key].float())
        
        # Weighted aggregation: sum each client's params by weight
        for params, weight in zip(model_params, weights):
            weighted_sum += params[key].float() * weight
        
        # If momentum buffer exists, apply momentum; else use weighted average
        if momentum_buffer is not None and key in momentum_buffer:
            # Momentum update: new = (1-beta)*old + beta*current
            weighted_params[key] = (1 - beta) * momentum_buffer[key] + beta * weighted_sum
        else:
            weighted_params[key] = weighted_sum

    # Update all models
    for model in models:
        model.load_state_dict(weighted_params)

    # Return current global params as momentum buffer for next round
    return weighted_params.copy()


def federated_train(models, train_datasets, val_dataset, device, num_epochs=50, 
                   batch_size=32, beta=0.9, alpha=0.5, beta_weight=0.3, gamma=0.2, mu=0.01, use_phase=False, learning_rate=1e-3):
    """Train client models with FedWAvgM and return the global model.
    
    Args:
        models: List of client models
        train_datasets: List of client train datasets
        val_dataset: Validation dataset
        device: Device
        num_epochs: Number of training rounds
        batch_size: Batch size
        beta: Momentum coefficient, suggested [0.8, 0.99], default 0.9
        alpha: Data quality weight (accuracy), default 0.5
        beta_weight: Sample size weight, default 0.3 (distinct from momentum beta)
        gamma: Training progress weight (loss improvement), default 0.2
        mu: L2 regularization (proximity to global), default 0.01
        use_phase: Whether to use phase information
        learning_rate: Learning rate, default 1e-3
    
    Returns:
        Trained global model
    """
    print(f"\n{'=' * 60}")
    print("Step 5: Federated learning (FedWAvgM)")
    print(f"{'=' * 60}")
    print(f"Algorithm: FedWAvgM (Federated Weighted Averaging with Momentum)")
    print(f"Epochs: {num_epochs}")
    print(f"Clients: {len(models)}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Momentum (beta): {beta}")
    print(f"Weights - quality(alpha): {alpha}, sample(beta_weight): {beta_weight}, progress(gamma): {gamma}")
    print(f"L2 reg (mu): {mu}")
    print(f"{'=' * 60}\n")

    criterion = nn.BCEWithLogitsLoss()
    optimizers = [optim.Adam(model.parameters(), lr=learning_rate) for model in models]
    train_loaders = [DataLoader(dataset, batch_size=batch_size, shuffle=True) 
                     for dataset in train_datasets]
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Get per-client data sizes (for weighting)
    data_sizes = [len(dataset) for dataset in train_datasets]

    print("✓ Client and validation loaders created\n")

    # Global model copy for L2 regularization term
    import copy
    global_model = copy.deepcopy(models[0])
    global_model.eval()

    # Momentum buffer: None in first round, used from second round
    momentum_buffer = None
    previous_losses = None

    epoch_pbar = tqdm(range(num_epochs), desc="Training", ncols=100, position=0)
    
    train_losses = []
    val_losses = []

    for epoch in epoch_pbar:
        client_losses, client_accuracies = [], []

        # At start of each epoch, update global model copy for L2 term
        # First epoch: use current model as global
        # Later epochs: aggregate previous round then update global
        if epoch > 0:
            momentum_buffer = federated_weighted_averaging_with_momentum(
                models, weights, momentum_buffer, beta
            )
            global_model.load_state_dict(models[0].state_dict())
        else:
            global_model.load_state_dict(models[0].state_dict())

        # Local training on each client (with L2 regularization)
        for client_id, (model, train_loader, optimizer) in enumerate(zip(models, train_loaders, optimizers)):
            loss, accuracy = train_epoch_fedwavgm(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                global_model,
                mu,
                client_id,
                desc="Training",
                use_phase=use_phase
            )
            client_losses.append(loss)
            client_accuracies.append(accuracy)

        avg_loss = np.mean(client_losses)
        avg_accuracy = np.mean(client_accuracies)
        
        train_losses.append(avg_loss)
        
        # Compute adaptive weights
        weights = compute_adaptive_weights(
            client_accuracies, 
            data_sizes, 
            client_losses, 
            previous_losses,
            alpha=alpha,
            beta_weight=beta_weight,
            gamma=gamma
        )
        
        # Store current losses for next round
        previous_losses = client_losses.copy()
        
        # Federated averaging with weights and momentum (aggregate here for validation)
        momentum_buffer = federated_weighted_averaging_with_momentum(
            models, weights, momentum_buffer, beta
        )

        # Print client weights every 5 epochs
        if (epoch + 1) % 5 == 0:
            epoch_pbar.write(f"  Client weights: {[f'{w:.3f}' for w in weights]}")

        epoch_pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'acc': f'{avg_accuracy:.4f}'})

        if (epoch + 1) % 5 == 0:
            val_loss, val_accuracy, _, _ = validate(models[0], val_loader, criterion, device, desc="Validation", use_phase=use_phase)
            val_losses.append(val_loss)
            epoch_pbar.write(
                f"  Epoch [{epoch + 1}/{num_epochs}] - Train loss: {avg_loss:.4f}, "
                f"Train acc: {avg_accuracy:.4f} | Val loss: {val_loss:.4f}, Val acc: {val_accuracy:.4f}"
            )
        else:
            val_losses.append(None)

    epoch_pbar.close()
    print("\n✓ Training done.\n")

    return models[0], train_losses, val_losses

