import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, 
                             precision_score, recall_score, classification_report)
from tqdm import tqdm

from dataset import FrogDataset, load_data, split_data_to_clients
from FedAvg import federated_train as fedavg_train
from FedProx import federated_train as fedprox_train
from FedAvgM import federated_train as fedavgm_train
from FedWAvgM import federated_train as fedwavgm_train
from models import create_phase_guided_convnext_model


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


def test_model(model, test_dataset, device, save_path="./results", batch_size=32, use_phase=False):
    """Evaluate the global model on the held-out test set."""
    print(f"\n{'=' * 60}")
    print("Step 6: Testing model")
    print(f"{'=' * 60}\n")

    model.eval()
    all_preds, all_labels = [], []
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    test_pbar = tqdm(test_loader, desc="Testing", ncols=100)

    with torch.no_grad():
        for batch_data in test_pbar:
            if use_phase:
                inputs, phase, labels = batch_data
                inputs = inputs.to(device)
                phase = phase.to(device)
                outputs = model(inputs, phase)
            else:
                inputs, labels = batch_data
                inputs = inputs.to(device)
                outputs = model(inputs)
            preds = torch.sigmoid(outputs).cpu()
            all_preds.append(preds.numpy())
            all_labels.append(labels.numpy())

    test_pbar.close()
    print("✓ Test data collected\n")

    print("Computing metrics...")
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    pred_labels = (all_preds > 0.5).astype(int)

    class_names = ['zhaoshui', 'xiaotuan', 'nizi', 'noise']
    
    print("Computing per-class metrics...")
    class_metrics = []
    
    for i, class_name in enumerate(class_names):
        y_true = all_labels[:, i]
        y_pred = pred_labels[:, i]
        y_prob = all_preds[:, i]
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        acc = accuracy_score(y_true, y_pred)
        
        try:
            precision = precision_score(y_true, y_pred, zero_division=0)
        except:
            precision = 0.0
        
        try:
            recall = recall_score(y_true, y_pred, zero_division=0)
        except:
            recall = 0.0
        
        try:
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        except:
            specificity = 0.0
        
        try:
            f1 = f1_score(y_true, y_pred, zero_division=0)
        except:
            f1 = 0.0
        
        try:
            auc = roc_auc_score(y_true, y_prob)
        except:
            auc = 0.0
        
        balanced_acc = (recall + specificity) / 2.0
        
        class_metrics.append({
            'class': class_name,
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'specificity': specificity,
            'f1': f1,
            'auc': auc,
            'balanced_accuracy': balanced_acc
        })
    
    class_metrics_for_avg = class_metrics[:len(class_names)]
    macro_precision = np.mean([m['precision'] for m in class_metrics_for_avg])
    macro_recall = np.mean([m['recall'] for m in class_metrics_for_avg])
    macro_specificity = np.mean([m['specificity'] for m in class_metrics_for_avg])
    macro_f1 = np.mean([m['f1'] for m in class_metrics_for_avg])
    macro_auc = np.mean([m['auc'] for m in class_metrics_for_avg])
    macro_balanced_acc = np.mean([m['balanced_accuracy'] for m in class_metrics_for_avg])
    
    overall_accuracy = accuracy_score(all_labels, pred_labels)
    
    class_metrics.append({
        'class': 'macro_avg',
        'accuracy': overall_accuracy,
        'precision': macro_precision,
        'recall': macro_recall,
        'specificity': macro_specificity,
        'f1': macro_f1,
        'auc': macro_auc,
        'balanced_accuracy': macro_balanced_acc
    })
    
    metrics_df = pd.DataFrame(class_metrics)
    
    weighted_f1 = f1_score(all_labels, pred_labels, average='weighted', zero_division=0)
    try:
        weighted_auc = roc_auc_score(all_labels, all_preds, average='weighted', multi_class='ovr')
    except:
        aucs = []
        for i in range(all_labels.shape[1]):
            try:
                aucs.append(roc_auc_score(all_labels[:, i], all_preds[:, i]))
            except:
                pass
        weighted_auc = np.mean(aucs) if aucs else 0.0

    print(f"\n{'=' * 60}")
    print("Test results:")
    print(f"{'=' * 60}")
    print(f"  Overall Accuracy: {overall_accuracy:.4f}")
    print(f"  Weighted F1:      {weighted_f1:.4f}")
    print(f"  Weighted AUC:     {weighted_auc:.4f}")
    print(f"\nPer-class metrics:")
    print(metrics_df.to_string(index=False))
    print(f"{'=' * 60}\n")

    print("Saving results...")
    Path(save_path).mkdir(parents=True, exist_ok=True)

    pred_df = pd.DataFrame(all_preds, columns=['pred_zhaoshui', 'pred_xiaotuan', 'pred_nizi', 'pred_noise'])
    true_df = pd.DataFrame(all_labels, columns=['true_zhaoshui', 'true_xiaotuan', 'true_nizi', 'true_noise'])
    pred_labels_df = pd.DataFrame(pred_labels, columns=['pred_label_zhaoshui', 'pred_label_xiaotuan', 'pred_label_nizi', 'pred_label_noise'])
    result_df = pd.concat([pred_df, pred_labels_df, true_df], axis=1)
    result_df.to_csv(f"{save_path}/test_results.csv", index=False)

    metrics_df.to_csv(f"{save_path}/test_metrics.csv", index=False)

    np.save(f"{save_path}/test_predictions.npy", all_preds)
    np.save(f"{save_path}/test_labels.npy", all_labels)

    print(f"✓ Results saved to: {save_path}/")
    print("  - test_results.csv: predictions, predicted labels, true labels")
    print("  - test_metrics.csv: per-class and macro metrics")
    print("  - test_predictions.npy: prediction array")
    print("  - test_labels.npy: true labels array\n")

    return overall_accuracy, weighted_f1, weighted_auc, all_preds, all_labels


def main():
    print("\n" + "=" * 60)
    print("Frog sound classification - Federated learning training")
    print("=" * 60 + "\n")

    train_df, val_df, test_df = load_data()

    num_classes = 4
    
    use_phase = True

    print(f"{'=' * 60}")
    print("Step 2: Creating datasets")
    print(f"{'=' * 60}")
    print("Creating validation dataset...")
    val_dataset = FrogDataset(val_df, return_phase=use_phase)
    print(f"✓ Validation dataset created: {len(val_dataset)} samples")

    print("Creating test dataset...")
    test_dataset = FrogDataset(test_df, return_phase=use_phase)
    print(f"✓ Test dataset created: {len(test_dataset)} samples\n")

    num_clients = 5
    client_train_dfs = split_data_to_clients(train_df, num_clients)

    print("Creating client datasets...")
    client_train_datasets = []
    for i, df in enumerate(tqdm(client_train_dfs, desc="Client datasets", ncols=100)):
        client_dataset = FrogDataset(df, return_phase=use_phase)
        client_train_datasets.append(client_dataset)
        print(f"  Client {i + 1} dataset: {len(client_dataset)} samples")
    print("✓ All client datasets created\n")
    
    print(f"{'=' * 60}")
    print(f"Step 4: Creating {num_clients} client models")
    print(f"{'=' * 60}")
    print("Model: ConvNeXt + phase-guided")
    print("Creating ConvNeXt + phase-guided models...")
    create_model_fn = create_phase_guided_convnext_model

    models = []
    for i in tqdm(range(num_clients), desc="Creating models", ncols=100):
        model = create_model_fn(num_classes).to(device)
        models.append(model)
        print(f"  Client {i + 1} model created")

    print(f"✓ All models created and moved to device: {device}\n")

    # Algorithm: 'fedavg', 'fedprox', 'fedavgm', or 'fedwavgm'
    algorithm = 'fedwavgm'
    
    print(f"{'=' * 60}")
    print(f"Selected algorithm: {algorithm.upper()}")
    print(f"{'=' * 60}\n")
    
    if algorithm == 'fedavg':
        global_model, train_losses, val_losses = fedavg_train(
            models,
            client_train_datasets,
            val_dataset,
            device,
            num_epochs=50,
            batch_size=32
        )
        save_path = "./results/fedavg/"
    elif algorithm == 'fedprox':
        global_model, train_losses, val_losses = fedprox_train(
            models,
            client_train_datasets,
            val_dataset,
            device,
            num_epochs=50,
            batch_size=32,
            mu=0.01  # FedProx proximal term
        )
        save_path = "./results/fedprox/"
    elif algorithm == 'fedavgm':
        global_model, train_losses, val_losses = fedavgm_train(
            models,
            client_train_datasets,
            val_dataset,
            device,
            num_epochs=50,
            batch_size=32,
            beta=0.9  # FedAvgM momentum, suggested [0.8, 0.99]
        )
        save_path = "./results/fedavgm/"
    elif algorithm == 'fedwavgm':
        global_model, train_losses, val_losses = fedwavgm_train(
            models,
            client_train_datasets,
            val_dataset,
            device,
            num_epochs=50,
            batch_size=32,
            beta=0.8970792867400885,  # Momentum (tuned)
            alpha=0.45799140807641325,  # Data quality weight (tuned)
            beta_weight=0.4355217772557891,  # Sample size weight (tuned)
            gamma=0.2595989738158034,  # Training progress weight (tuned)
            mu=0.04275107533111678,  # L2 regularization (tuned)
            use_phase=use_phase,
            learning_rate=0.0001990015855098392  # Learning rate (tuned)
        )
        save_path = "./results/fedwavgm/phase_guided_convnext/"
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}. Supported: 'fedavg', 'fedprox', 'fedavgm', 'fedwavgm'")

    print("Saving train/val loss history...")
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    epochs = list(range(1, len(train_losses) + 1))
    loss_history = pd.DataFrame({
        'epoch': epochs,
        'train_loss': train_losses,
        'val_loss': val_losses  # Val loss computed every 5 epochs, else NaN
    })
    loss_history.to_csv(f"{save_path}/loss_history.csv", index=False)
    
    val_loss_history = []
    for i, (epoch, train_loss, val_loss) in enumerate(zip(epochs, train_losses, val_losses)):
        if val_loss is not None:
            val_loss_history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss
            })
    if val_loss_history:
        val_loss_df = pd.DataFrame(val_loss_history)
        val_loss_df.to_csv(f"{save_path}/val_loss_history.csv", index=False)
    
    print(f"✓ Loss history saved to: {save_path}/loss_history.csv")
    if val_loss_history:
        print(f"✓ Val loss history saved to: {save_path}/val_loss_history.csv")
    print()

    accuracy, f1, auc, _, _ = test_model(global_model, test_dataset, device, save_path=save_path, use_phase=use_phase)

    print("=" * 60)
    print("All tasks completed.")
    print("=" * 60)
    print("\nFinal results:")
    print(f"  Test accuracy: {accuracy:.4f}")
    print(f"  Test F1:       {f1:.4f}")
    print(f"  Test AUC:      {auc:.4f}")
    print(f"\nResults saved to {save_path}\n")


if __name__ == "__main__":
    main()

