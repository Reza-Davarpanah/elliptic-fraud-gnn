import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.data import Data
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import shutil
from tqdm import tqdm

warnings.filterwarnings('ignore')

# Configuration
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12
sns.set_style('whitegrid')
np.set_printoptions(precision=4, suppress=True)

# Device configuration - force CPU
device = torch.device('cpu')
print(f"Using device: {device}")
print("Full-graph training without batch loading")

def move_dataset_to_gdrive():
    """
    Move dataset from C: drive to G: drive to save space
    """
    old_paths = [
        'C:/Elliptic_Data/Elliptic',
        'C:/data/Elliptic',
        'C:/Users/hashclick/.cache/torch_geometric/EllipticBitcoinDataset',
        'C:/Users/hashclick/.cache/torch_geometric/datasets/EllipticBitcoinDataset'
    ]
    
    new_path = 'G:/Elliptic_Data/Elliptic'
    new_dir = 'G:/Elliptic_Data'
    
    # Check if dataset already exists on G:
    if os.path.exists(new_path):
        print(f"Dataset already exists on G: drive at {new_path}")
        return new_path
    
    # Check old paths and move if found
    for old_path in old_paths:
        if os.path.exists(old_path):
            print("=" * 80)
            print("دیتاست از درایو C به G منتقل می‌شود تا فضای C آزاد شود...")
            print("=" * 80)
            
            os.makedirs(new_dir, exist_ok=True)
            
            try:
                shutil.copytree(old_path, new_path)
                print(f"Successfully moved dataset from {old_path} to {new_path}")
                return new_path
            except Exception as e:
                print(f"Error moving dataset: {e}")
                return None
    
    print("No existing dataset found on C: drive. Will download to G: drive.")
    return new_path

def load_dataset():
    """
    Load Elliptic Bitcoin Transaction Dataset from G: drive
    """
    print("=" * 80)
    print("Loading Elliptic Bitcoin Transaction Dataset")
    print("=" * 80)
    
    # Get dataset path
    dataset_path = move_dataset_to_gdrive()
    if dataset_path is None:
        dataset_path = 'G:/Elliptic_Data/Elliptic'
    
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    
    # Load dataset
    dataset = EllipticBitcoinDataset(root=dataset_path)
    data = dataset[0]
    
    # Move data to CPU
    data = data.cpu()
    
    # Basic statistics
    print(f"Dataset loaded successfully!")
    print(f"Number of nodes: {data.num_nodes:,}")
    print(f"Number of edges: {data.num_edges:,}")
    print(f"Number of features per node: {data.num_node_features}")
    
    return data, dataset

def analyze_dataset(data):
    """
    Analyze dataset statistics and characteristics
    """
    print("\n" + "=" * 80)
    print("Dataset Analysis")
    print("=" * 80)
    
    # Label distribution
    labels = data.y.numpy()
    unique, counts = np.unique(labels, return_counts=True)
    
    label_names = {0: 'Licit (0)', 1: 'Illicit (1)', 2: 'Unknown (2)'}
    print("Label Distribution:")
    for label, count in zip(unique, counts):
        percentage = (count / len(labels)) * 100
        print(f"  {label_names[label]}: {count:,} nodes ({percentage:.2f}%)")
    
    # Train/Test split statistics
    train_count = data.train_mask.sum().item()
    test_count = data.test_mask.sum().item()
    print(f"\nTrain/Test Split:")
    print(f"  Training nodes: {train_count:,} ({train_count/len(labels)*100:.1f}%)")
    print(f"  Test nodes: {test_count:,} ({test_count/len(labels)*100:.1f}%)")
    
    # Persian comment: chronological split: جلوگیری از data leakage زمانی
    # English: Chronological split prevents temporal data leakage
    
    # Check chronological nature
    if data.x.shape[1] > 1:
        time_steps = data.x[:, 1].numpy()
        train_times = time_steps[data.train_mask.numpy()]
        test_times = time_steps[data.test_mask.numpy()]
        
        if len(train_times) > 0 and len(test_times) > 0:
            print(f"\nChronological Split Verification:")
            print(f"  Training time range: {train_times.min()} - {train_times.max()}")
            print(f"  Test time range: {test_times.min()} - {test_times.max()}")
    
    # Calculate class imbalance
    train_labels = data.y[data.train_mask].numpy()
    train_unique, train_counts = np.unique(train_labels[train_labels != 2], return_counts=True)
    
    if len(train_counts) == 2:
        imbalance_ratio = train_counts[0] / train_counts[1]
        print(f"\nClass Imbalance in Labeled Training Data:")
        print(f"  Licit:Illicit ratio = {imbalance_ratio:.1f}:1")
        print(f"  Illicit class percentage: {(train_counts[1]/train_counts.sum()*100):.1f}%")
        
        # Persian comment: imbalance شدید: illicit فقط 2.2% – weighted loss ضروری
        # English: Severe imbalance: illicit only 2.2% - weighted loss is essential
        
        return imbalance_ratio
    
    return None

class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted Cross Entropy Loss for class imbalance
    """
    def __init__(self, weight=None, reduction='mean'):
        super(WeightedCrossEntropyLoss, self).__init__()
        self.weight = weight
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        return F.cross_entropy(inputs, targets, weight=self.weight, reduction=self.reduction)

class GCN(nn.Module):
    """
    Optimized 2-layer GCN for full-graph training
    Persian comment: GNN قوی برای استفاده از ساختار گراف در گراف heterophilous
    """
    def __init__(self, in_channels, hidden_channels=128, out_channels=2, dropout=0.4):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = dropout
        
    def forward(self, x, edge_index):
        # Layer 1
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Layer 2 (output)
        x = self.conv2(x, edge_index)
        
        return x

class GAT(nn.Module):
    """
    Optimized 2-layer GAT for full-graph training
    Persian comment: Heterophily در Elliptic: تراکنش‌های غیرقانونی با قانونی مخلوط هستند – GAT بهتر عمل می‌کند
    """
    def __init__(self, in_channels, hidden_channels=64, out_channels=2, 
                 heads=4, dropout=0.5):
        super(GAT, self).__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, 
                            dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, 
                            dropout=dropout, concat=False)
        self.dropout = dropout
        
    def forward(self, x, edge_index):
        # Layer 1 with attention heads
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        
        # Layer 2 (output)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        
        return x

def create_validation_split(data):
    """
    Create validation split from training data (80% train, 20% validation)
    """
    # Get training indices
    train_indices = torch.where(data.train_mask)[0]
    n_train = int(0.8 * len(train_indices))
    
    # Create masks
    train_mask_split = torch.zeros_like(data.train_mask)
    val_mask = torch.zeros_like(data.train_mask)
    
    train_mask_split[train_indices[:n_train]] = True
    val_mask[train_indices[n_train:]] = True
    
    return train_mask_split, val_mask

def train_gnn_full_graph(model, data, criterion, epochs=80, patience=10, learning_rate=0.01):
    """
    Train GNN model on full graph without batch processing
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    
    # Create validation split
    train_mask_split, val_mask = create_validation_split(data)
    
    best_val_f1 = 0.0
    best_model_state = None
    patience_counter = 0
    
    train_losses = []
    val_f1_scores = []
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # Forward pass on full graph
        out = model(data.x, data.edge_index)
        
        # Calculate loss only on training nodes
        loss = criterion(out[train_mask_split], data.y[train_mask_split])
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            pred = out[val_mask].argmax(dim=1)
            val_f1 = f1_score(data.y[val_mask].numpy(), pred.numpy(), average='weighted')
        
        train_losses.append(loss.item())
        val_f1_scores.append(val_f1)
        
        # Check for improvement
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break
        
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch + 1}: Loss = {loss.item():.4f}, Val F1 = {val_f1:.4f}")
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, train_losses, val_f1_scores

def evaluate_model(model, data, mask, model_type='gnn'):
    """
    Evaluate model performance on specified mask
    """
    if model_type == 'gnn':
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            pred = out[mask].argmax(dim=1)
            
            y_true = data.y[mask].numpy()
            y_pred = pred.numpy()
    else:
        # For classical models
        X_test = data.x[mask].numpy()
        y_true = data.y[mask].numpy()
        y_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0)
    }
    
    return metrics, y_true, y_pred

def train_classical_models(data):
    """
    Train classical machine learning models
    """
    print("\n" + "=" * 80)
    print("Training Classical Machine Learning Models")
    print("=" * 80)
    
    # Prepare data
    X_train = data.x[data.train_mask].numpy()
    y_train = data.y[data.train_mask].numpy()
    X_test = data.x[data.test_mask].numpy()
    y_test = data.y[data.test_mask].numpy()
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {}
    
    # 1. Logistic Regression
    print("\n1. Training Logistic Regression...")
    try:
        lr_model = LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
        lr_model.fit(X_train_scaled, y_train)
        
        lr_metrics, y_true_lr, y_pred_lr = evaluate_model(
            lr_model, data, data.test_mask, model_type='classical'
        )
        results['LogisticRegression'] = {
            'model': lr_model,
            'metrics': lr_metrics,
            'y_true': y_true_lr,
            'y_pred': y_pred_lr
        }
        print(f"  Accuracy: {lr_metrics['accuracy']:.4f}, F1-weighted: {lr_metrics['f1_weighted']:.4f}")
    except Exception as e:
        print(f"  Error: {e}")
    
    # 2. Random Forest
    print("\n2. Training Random Forest...")
    try:
        rf_model = RandomForestClassifier(
            n_estimators=200,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train, y_train)
        
        rf_metrics, y_true_rf, y_pred_rf = evaluate_model(
            rf_model, data, data.test_mask, model_type='classical'
        )
        results['RandomForest'] = {
            'model': rf_model,
            'metrics': rf_metrics,
            'y_true': y_true_rf,
            'y_pred': y_pred_rf
        }
        print(f"  Accuracy: {rf_metrics['accuracy']:.4f}, F1-weighted: {rf_metrics['f1_weighted']:.4f}")
    except Exception as e:
        print(f"  Error: {e}")
    
    # 3. XGBoost
    print("\n3. Training XGBoost...")
    try:
        # Calculate scale_pos_weight
        n_licit = np.sum(y_train == 0)
        n_illicit = np.sum(y_train == 1)
        scale_pos_weight = n_licit / n_illicit if n_illicit > 0 else 50
        
        xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            scale_pos_weight=scale_pos_weight,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        
        xgb_model.fit(X_train, y_train)
        
        xgb_metrics, y_true_xgb, y_pred_xgb = evaluate_model(
            xgb_model, data, data.test_mask, model_type='classical'
        )
        results['XGBoost'] = {
            'model': xgb_model,
            'metrics': xgb_metrics,
            'y_true': y_true_xgb,
            'y_pred': y_pred_xgb
        }
        print(f"  Accuracy: {xgb_metrics['accuracy']:.4f}, F1-weighted: {xgb_metrics['f1_weighted']:.4f}")
    except Exception as e:
        print(f"  Error: {e}")
        print("  Note: Install XGBoost with: pip install xgboost")
    
    return results

def extract_gnn_embeddings(model, data):
    """
    Extract embeddings from GNN model for hybrid model
    """
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        return out.numpy()

def create_hybrid_model(gnn_model, data):
    """
    Create hybrid model: GNN embeddings + raw features → XGBoost
    """
    print("\n" + "=" * 80)
    print("Creating Hybrid Model: GNN Embeddings + Raw Features")
    print("=" * 80)
    
    # Extract GNN embeddings
    print("Extracting GNN embeddings...")
    gnn_embeddings = extract_gnn_embeddings(gnn_model, data)
    
    # Get raw features
    raw_features = data.x.numpy()
    
    # Combine features
    combined_features = np.hstack([raw_features, gnn_embeddings])
    
    # Prepare train/test data
    train_mask = data.train_mask.numpy()
    test_mask = data.test_mask.numpy()
    
    X_train = combined_features[train_mask]
    y_train = data.y[train_mask].numpy()
    X_test = combined_features[test_mask]
    y_test = data.y[test_mask].numpy()
    
    # Train XGBoost on combined features
    print("Training XGBoost on combined features...")
    
    try:
        # Calculate scale_pos_weight
        n_licit = np.sum(y_train == 0)
        n_illicit = np.sum(y_train == 1)
        scale_pos_weight = n_licit / n_illicit if n_illicit > 0 else 50
        
        hybrid_model = xgb.XGBClassifier(
            n_estimators=200,
            scale_pos_weight=scale_pos_weight,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        
        hybrid_model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = hybrid_model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_macro': f1_score(y_test, y_pred, average='macro'),
            'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0)
        }
        
        print(f"Hybrid model results:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1-weighted: {metrics['f1_weighted']:.4f}")
        
        return metrics, hybrid_model, y_test, y_pred
    except Exception as e:
        print(f"Error creating hybrid model: {e}")
        return None, None, None, None

def plot_training_history(train_losses, val_f1_scores, model_name):
    """
    Plot training history for GNN models
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Training loss
    ax1.plot(train_losses, 'b-', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title(f'{model_name} - Training Loss')
    ax1.grid(True, alpha=0.3)
    
    # Validation F1-score
    ax2.plot(val_f1_scores, 'g-', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation F1-Score')
    ax2.set_title(f'{model_name} - Validation F1-Score')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(f'{model_name} Training History', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'training_history_{model_name}.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_f1_comparison(results_df):
    """
    Plot bar chart comparing F1 scores of all models
    """
    # Sort by F1-weighted score
    results_df = results_df.sort_values('f1_weighted', ascending=False)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # F1-weighted scores
    models = results_df.index
    f1_weighted = results_df['f1_weighted'].values
    
    bars1 = ax1.bar(models, f1_weighted, color='skyblue', edgecolor='black')
    ax1.set_xlabel('Model')
    ax1.set_ylabel('F1-Weighted Score')
    ax1.set_title('Model Comparison - F1-Weighted Scores', fontsize=14, fontweight='bold')
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        if not np.isnan(height):
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=10)
    
    # F1-macro scores
    f1_macro = results_df['f1_macro'].values
    
    bars2 = ax2.bar(models, f1_macro, color='salmon', edgecolor='black')
    ax2.set_xlabel('Model')
    ax2.set_ylabel('F1-Macro Score')
    ax2.set_title('Model Comparison - F1-Macro Scores', fontsize=14, fontweight='bold')
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars2:
        height = bar.get_height()
        if not np.isnan(height):
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.suptitle('Model Performance Comparison on Elliptic Fraud Detection', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('f1_comparison_plot.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, model_name):
    """
    Plot confusion matrix for the best model
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Licit', 'Illicit'],
                yticklabels=['Licit', 'Illicit'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{model_name}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print classification report
    print(f"\nClassification Report for {model_name}:")
    print(classification_report(y_true, y_pred, 
                               target_names=['Licit', 'Illicit'],
                               zero_division=0))

def main():
    """
    Main execution function - Full graph training without batch dependencies
    """
    print("=" * 80)
    print("FULL-GRAPH TRAINING: Fraud Detection on Elliptic Bitcoin Dataset")
    print("2-layer GNNs with No Batch Loading Dependencies")
    print("=" * 80)
    
    # 1. Load and analyze dataset
    data, dataset = load_dataset()
    imbalance_ratio = analyze_dataset(data)
    
    # 2. Calculate class weights for loss
    if imbalance_ratio is not None:
        class_weights = torch.tensor([1.0, imbalance_ratio], dtype=torch.float32)
        print(f"\nClass weights for weighted loss: {class_weights.numpy()}")
    else:
        class_weights = None
    
    # 3. Train GNN models with full-graph processing
    gnn_results = {}
    
    print("\n" + "=" * 80)
    print("Training Graph Neural Networks (Full-Graph Mode)")
    print("=" * 80)
    
    # 3.1. Train GCN
    print("\n--- Training GCN (2 layers, hidden=128) ---")
    gcn_model = GCN(
        in_channels=data.num_node_features,
        hidden_channels=128,
        out_channels=2,
        dropout=0.4
    )
    
    criterion_gcn = WeightedCrossEntropyLoss(weight=class_weights)
    
    gcn_model, train_losses_gcn, val_f1_gcn = train_gnn_full_graph(
        gcn_model, data, criterion_gcn,
        epochs=80, patience=10, learning_rate=0.01
    )
    
    # Evaluate GCN
    gcn_metrics, y_true_gcn, y_pred_gcn = evaluate_model(
        gcn_model, data, data.test_mask, model_type='gnn'
    )
    gnn_results['GCN'] = {
        'model': gcn_model,
        'metrics': gcn_metrics,
        'y_true': y_true_gcn,
        'y_pred': y_pred_gcn
    }
    print(f"GCN Test Results:")
    print(f"  Accuracy: {gcn_metrics['accuracy']:.4f}")
    print(f"  F1-weighted: {gcn_metrics['f1_weighted']:.4f}")
    
    # Plot training history
    plot_training_history(train_losses_gcn, val_f1_gcn, 'GCN')
    
    # 3.2. Train GAT
    print("\n--- Training GAT (2 layers, heads=4, hidden=64) ---")
    gat_model = GAT(
        in_channels=data.num_node_features,
        hidden_channels=64,
        out_channels=2,
        heads=4,
        dropout=0.5
    )
    
    criterion_gat = WeightedCrossEntropyLoss(weight=class_weights)
    
    gat_model, train_losses_gat, val_f1_gat = train_gnn_full_graph(
        gat_model, data, criterion_gat,
        epochs=80, patience=10, learning_rate=0.01
    )
    
    # Evaluate GAT
    gat_metrics, y_true_gat, y_pred_gat = evaluate_model(
        gat_model, data, data.test_mask, model_type='gnn'
    )
    gnn_results['GAT'] = {
        'model': gat_model,
        'metrics': gat_metrics,
        'y_true': y_true_gat,
        'y_pred': y_pred_gat
    }
    print(f"GAT Test Results:")
    print(f"  Accuracy: {gat_metrics['accuracy']:.4f}")
    print(f"  F1-weighted: {gat_metrics['f1_weighted']:.4f}")
    
    # Plot training history
    plot_training_history(train_losses_gat, val_f1_gat, 'GAT')
    
    # 4. Train classical models
    classical_results = train_classical_models(data)
    
    # 5. Create hybrid model (GAT embeddings + XGBoost)
    hybrid_results = {}
    
    print("\n" + "=" * 80)
    print("Creating Hybrid Model")
    print("=" * 80)
    
    hybrid_metrics, hybrid_model, y_true_hybrid, y_pred_hybrid = create_hybrid_model(
        gat_model, data
    )
    
    if hybrid_metrics is not None:
        hybrid_results['GAT_XGBoost_Hybrid'] = {
            'metrics': hybrid_metrics,
            'model': hybrid_model,
            'y_true': y_true_hybrid,
            'y_pred': y_pred_hybrid
        }
    
    # 6. Combine all results
    all_results = {}
    
    # Add GNN results
    for model_name, result in gnn_results.items():
        all_results[model_name] = result['metrics']
    
    # Add classical results
    for model_name, result in classical_results.items():
        all_results[model_name] = result['metrics']
    
    # Add hybrid results
    for model_name, result in hybrid_results.items():
        all_results[model_name] = result['metrics']
    
    # Create comparison DataFrame
    results_df = pd.DataFrame(all_results).T
    
    # Reorder columns
    column_order = ['accuracy', 'f1_weighted', 'f1_macro', 'precision', 'recall']
    results_df = results_df.reindex(columns=column_order)
    
    # Sort by F1-weighted score
    results_df = results_df.sort_values('f1_weighted', ascending=False)
    
    # 7. Save results
    print("\n" + "=" * 80)
    print("Final Results Comparison")
    print("=" * 80)
    
    print("\nModel Performance Comparison (sorted by F1-weighted):")
    print(results_df.round(4).to_string())
    
    # Save to CSV
    results_df.to_csv('gnn_fullgraph_comparison.csv')
    print("\nResults saved to 'gnn_fullgraph_comparison.csv'")
    
    # 8. Generate plots
    print("\n" + "=" * 80)
    print("Generating Visualizations")
    print("=" * 80)
    
    # Plot F1 comparison
    plot_f1_comparison(results_df)
    
    # Plot confusion matrix for best model
    if len(results_df) > 0:
        best_model_name = results_df.index[0]
        
        # Get true and predicted labels for best model
        if best_model_name in gnn_results:
            y_true_best = gnn_results[best_model_name]['y_true']
            y_pred_best = gnn_results[best_model_name]['y_pred']
        elif best_model_name in classical_results:
            y_true_best = classical_results[best_model_name]['y_true']
            y_pred_best = classical_results[best_model_name]['y_pred']
        elif best_model_name in hybrid_results:
            y_true_best = hybrid_results[best_model_name]['y_true']
            y_pred_best = hybrid_results[best_model_name]['y_pred']
        else:
            print(f"Cannot find results for best model: {best_model_name}")
            y_true_best, y_pred_best = None, None
        
        if y_true_best is not None and y_pred_best is not None:
            plot_confusion_matrix(y_true_best, y_pred_best, best_model_name)
    
    # 9. Performance summary
    print("\n" + "=" * 80)
    print("Performance Summary")
    print("=" * 80)
    
    if len(results_df) > 0:
        best_model = results_df.index[0]
        best_f1 = results_df.loc[best_model, 'f1_weighted']
        
        print(f"\nBest Model: {best_model}")
        print(f"Best F1-weighted Score: {best_f1:.4f}")
        
        print("\nAll Models Ranked:")
        for i, (model_name, row) in enumerate(results_df.iterrows(), 1):
            print(f"{i}. {model_name}: F1-weighted = {row['f1_weighted']:.4f}, "
                  f"Accuracy = {row['accuracy']:.4f}")
    
    print("\n" + "=" * 80)
    print("Full-Graph Training Script Execution Complete")
    print("No batch loading dependencies required")
    print("=" * 80)
    
    return results_df, gnn_results, classical_results, hybrid_results

if __name__ == "__main__":
    results_df, gnn_results, classical_results, hybrid_results = main()