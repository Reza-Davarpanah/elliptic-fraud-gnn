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
    confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
from pathlib import Path

warnings.filterwarnings('ignore')

# Configuration
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10
sns.set_style('darkgrid')
np.set_printoptions(precision=4, suppress=True)

# Set device to CPU
device = torch.device('cpu')

# Persian comment: نسخه ۲: تمرکز اصلی روی مدل‌های کلاسیک به دلیل قدرت ویژگی‌های aggregated
# English: Version 2: Main focus on classical models due to power of aggregated features

def setup_environment():
    """Initialize environment and output directory"""
    print("=" * 70)
    print("ELLIPTIC BITCOIN FRAUD DETECTION - CLASSICAL ML FOCUS")
    print("=" * 70)
    
    # Create output directory
    output_path = Path('G:/projects/Classical_Focus_OUTPUT')
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory: {output_path}")
    print(f"Using device: {device}")
    
    return output_path

def load_dataset_complete():
    """Load and analyze the Elliptic dataset with comprehensive statistics"""
    print("\n" + "=" * 70)
    print("DATASET LOADING AND ANALYSIS")
    print("=" * 70)
    
    dataset_path = 'G:/Elliptic_Data/Elliptic'
    print(f"Loading from: {dataset_path}")
    
    # Load dataset
    dataset = EllipticBitcoinDataset(root=dataset_path)
    graph_data = dataset[0]
    graph_data = graph_data.to(device)
    
    # Persian comment: chronological split: جلوگیری از نشت اطلاعات زمانی
    # English: Chronological split prevents temporal information leakage
    
    # Display dataset statistics
    print(f"\nDataset Statistics:")
    print(f"• Total nodes: {graph_data.num_nodes:,}")
    print(f"• Total edges: {graph_data.num_edges:,}")
    print(f"• Node features: {graph_data.num_node_features}")
    
    # Label distribution analysis
    labels = graph_data.y.cpu().numpy()
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    
    print(f"\nLabel Distribution:")
    for label, count in zip(unique_labels, label_counts):
        percentage = (count / len(labels)) * 100
        label_name = {0: 'Licit', 1: 'Illicit', 2: 'Unknown'}[label]
        print(f"  {label_name} ({label}): {count:,} nodes ({percentage:.2f}%)")
    
    # Training/test split information
    train_count = graph_data.train_mask.sum().item()
    test_count = graph_data.test_mask.sum().item()
    print(f"\nTraining/Test Split:")
    print(f"  Training nodes: {train_count:,} ({train_count/len(labels)*100:.1f}%)")
    print(f"  Test nodes: {test_count:,} ({test_count/len(labels)*100:.1f}%)")
    
    # Class imbalance calculation
    train_labels = graph_data.y[graph_data.train_mask].cpu().numpy()
    labeled_train = train_labels[train_labels != 2]
    
    if len(labeled_train) > 0:
        unique_train, counts_train = np.unique(labeled_train, return_counts=True)
        if len(counts_train) == 2:
            imbalance_factor = counts_train[0] / counts_train[1]
            print(f"\nClass Imbalance in Training Data:")
            print(f"  Licit:Illicit ratio = {imbalance_factor:.1f}:1")
            print(f"  Illicit proportion: {(counts_train[1]/counts_train.sum()*100):.2f}%")
    
    return graph_data, dataset

class EllipticGCN(nn.Module):
    """
    GCN implementation strictly following paper requirements
    2 layers, hidden_channels=128, dropout=0.3, ReLU activation
    """
    def __init__(self, feature_dim, hidden_dim=128, output_dim=2, dropout_rate=0.3):
        super(EllipticGCN, self).__init__()
        self.gcn_layer1 = GCNConv(feature_dim, hidden_dim)
        self.gcn_layer2 = GCNConv(hidden_dim, output_dim)
        self.dropout_prob = dropout_rate
        
    def forward(self, features, edge_connections):
        # First GCN layer
        features = self.gcn_layer1(features, edge_connections)
        features = F.relu(features)
        features = F.dropout(features, p=self.dropout_prob, training=self.training)
        
        # Second GCN layer
        features = self.gcn_layer2(features, edge_connections)
        
        return features

class EllipticGAT(nn.Module):
    """
    GAT implementation strictly following paper requirements
    2 layers, heads=4, hidden_channels=64, dropout=0.4, ELU activation
    """
    def __init__(self, feature_dim, hidden_dim=64, output_dim=2, 
                 attention_heads=4, dropout_rate=0.4):
        super(EllipticGAT, self).__init__()
        self.gat_layer1 = GATConv(feature_dim, hidden_dim, heads=attention_heads, 
                                  dropout=dropout_rate)
        self.gat_layer2 = GATConv(hidden_dim * attention_heads, output_dim, 
                                  heads=1, dropout=dropout_rate, concat=False)
        self.dropout_prob = dropout_rate
        
    def forward(self, features, edge_connections):
        # First GAT layer with multi-head attention
        features = F.dropout(features, p=self.dropout_prob, training=self.training)
        features = self.gat_layer1(features, edge_connections)
        features = F.elu(features)
        
        # Second GAT layer
        features = F.dropout(features, p=self.dropout_prob, training=self.training)
        features = self.gat_layer2(features, edge_connections)
        
        return features

def compute_class_weights_from_data(graph_data):
    """
    Calculate class weights for weighted cross-entropy loss
    Handles severe class imbalance in the dataset
    """
    training_labels = graph_data.y[graph_data.train_mask].cpu().numpy()
    # Filter out unknown labels (class 2)
    known_labels = training_labels[training_labels != 2]
    
    if len(known_labels) > 0:
        label_classes, class_counts = np.unique(known_labels, return_counts=True)
        
        if len(class_counts) == 2:
            # Persian comment: imbalance شدید: illicit فقط 2.2% – class_weight و scale_pos_weight ضروری
            # English: Severe imbalance: illicit only ~2.2% – class_weight and scale_pos_weight essential
            
            # Calculate inverse frequency weights
            total_samples = class_counts.sum()
            licit_weight = total_samples / (2 * class_counts[0])
            illicit_weight = total_samples / (2 * class_counts[1])
            
            weight_tensor = torch.tensor([licit_weight, illicit_weight], dtype=torch.float32)
            print(f"\nComputed class weights: Licit={licit_weight:.2f}, Illicit={illicit_weight:.2f}")
            
            return weight_tensor
    
    return None

def prepare_validation_split(graph_data, validation_ratio=0.2):
    """
    Create validation split from training data for early stopping
    """
    training_indices = torch.where(graph_data.train_mask)[0]
    split_point = int((1 - validation_ratio) * len(training_indices))
    
    training_subset = torch.zeros_like(graph_data.train_mask)
    validation_subset = torch.zeros_like(graph_data.train_mask)
    
    training_subset[training_indices[:split_point]] = True
    validation_subset[training_indices[split_point:]] = True
    
    return training_subset, validation_subset

def train_graph_model(model, graph_data, loss_weights, max_epochs=80, patience=10, learning_rate=0.01):
    """
    Train GNN model with early stopping and validation monitoring
    """
    model = model.to(device)
    
    # Prepare validation split
    train_subset, val_subset = prepare_validation_split(graph_data)
    
    # Define loss function with class weights
    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    
    best_validation_score = 0.0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(max_epochs):
        # Training phase
        model.train()
        optimizer.zero_grad()
        
        predictions = model(graph_data.x, graph_data.edge_index)
        loss = criterion(predictions[train_subset], graph_data.y[train_subset])
        
        loss.backward()
        optimizer.step()
        
        # Validation phase
        model.eval()
        with torch.no_grad():
            predictions = model(graph_data.x, graph_data.edge_index)
            val_predictions = predictions[val_subset].argmax(dim=1)
            validation_f1 = f1_score(graph_data.y[val_subset].cpu().numpy(),
                                    val_predictions.cpu().numpy(), average='weighted')
        
        # Early stopping logic
        if validation_f1 > best_validation_score:
            best_validation_score = validation_f1
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"  Early stopping triggered at epoch {epoch+1}")
            break
        
        # Progress reporting
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}: Loss = {loss.item():.4f}, Val F1 = {validation_f1:.4f}")
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model

def evaluate_model_performance(model, graph_data, mask, model_type='gnn'):
    """
    Comprehensive evaluation of model performance on specified data subset
    """
    if model_type == 'gnn':
        model.eval()
        with torch.no_grad():
            predictions = model(graph_data.x, graph_data.edge_index)
            predicted_labels = predictions[mask].argmax(dim=1)
            
            true_labels = graph_data.y[mask].cpu().numpy()
            predicted_labels_np = predicted_labels.cpu().numpy()
    else:
        # For classical ML models
        features = graph_data.x[mask].cpu().numpy()
        true_labels = graph_data.y[mask].cpu().numpy()
        predicted_labels_np = model.predict(features)
    
    # Calculate evaluation metrics
    performance_metrics = {
        'accuracy': accuracy_score(true_labels, predicted_labels_np),
        'f1_macro': f1_score(true_labels, predicted_labels_np, average='macro'),
        'f1_weighted': f1_score(true_labels, predicted_labels_np, average='weighted'),
        'precision': precision_score(true_labels, predicted_labels_np, zero_division=0),
        'recall': recall_score(true_labels, predicted_labels_np, zero_division=0)
    }
    
    return performance_metrics, true_labels, predicted_labels_np

def train_classical_ml_models(graph_data):
    """
    Train classical machine learning models with strong configurations
    Main emphasis of this version
    """
    print("\n" + "=" * 70)
    print("CLASSICAL MACHINE LEARNING MODELS (MAIN FOCUS)")
    print("=" * 70)
    
    # Persian comment: در Elliptic، کلاسیک‌ها اغلب برتر از GNN هستند چون ویژگی‌های خام اطلاعات کافی می‌دهند
    # English: In Elliptic, classical models often outperform GNNs because raw features provide sufficient information
    
    # Prepare training and test data
    train_features = graph_data.x[graph_data.train_mask].cpu().numpy()
    train_labels = graph_data.y[graph_data.train_mask].cpu().numpy()
    
    test_features = graph_data.x[graph_data.test_mask].cpu().numpy()
    test_labels = graph_data.y[graph_data.test_mask].cpu().numpy()
    
    # Standardize features for models that require it
    feature_scaler = StandardScaler()
    train_features_scaled = feature_scaler.fit_transform(train_features)
    test_features_scaled = feature_scaler.transform(test_features)
    
    model_results = {}
    
    # 1. Logistic Regression with balanced class weights
    print("\n1. Logistic Regression (balanced class weights)...")
    lr_model = LogisticRegression(
        class_weight='balanced',
        max_iter=2000,
        random_state=42,
        solver='lbfgs',
        n_jobs=-1
    )
    lr_model.fit(train_features_scaled, train_labels)
    
    lr_metrics, lr_true, lr_pred = evaluate_model_performance(
        lr_model, graph_data, graph_data.test_mask, model_type='classical'
    )
    model_results['LogisticRegression'] = {
        'model': lr_model,
        'metrics': lr_metrics,
        'true_labels': lr_true,
        'pred_labels': lr_pred
    }
    print(f"  Accuracy: {lr_metrics['accuracy']:.4f}, F1-weighted: {lr_metrics['f1_weighted']:.4f}")
    
    # 2. Random Forest with 500 estimators
    print("\n2. Random Forest (500 estimators, balanced)...")
    rf_model = RandomForestClassifier(
        n_estimators=500,
        class_weight='balanced',
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    rf_model.fit(train_features, train_labels)  # No scaling needed for tree-based models
    
    rf_metrics, rf_true, rf_pred = evaluate_model_performance(
        rf_model, graph_data, graph_data.test_mask, model_type='classical'
    )
    model_results['RandomForest'] = {
        'model': rf_model,
        'metrics': rf_metrics,
        'true_labels': rf_true,
        'pred_labels': rf_pred
    }
    print(f"  Accuracy: {rf_metrics['accuracy']:.4f}, F1-weighted: {rf_metrics['f1_weighted']:.4f}")
    
    # 3. XGBoost with computed scale_pos_weight
    print("\n3. XGBoost (500 estimators, computed scale_pos_weight)...")
    
    # Calculate scale_pos_weight from training data
    licit_count = np.sum(train_labels == 0)
    illicit_count = np.sum(train_labels == 1)
    pos_weight = licit_count / illicit_count if illicit_count > 0 else 50.0
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=500,
        scale_pos_weight=pos_weight,
        learning_rate=0.03,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        use_label_encoder=False,
        eval_metric='logloss',
        verbosity=0
    )
    
    xgb_model.fit(train_features, train_labels)
    
    xgb_metrics, xgb_true, xgb_pred = evaluate_model_performance(
        xgb_model, graph_data, graph_data.test_mask, model_type='classical'
    )
    model_results['XGBoost'] = {
        'model': xgb_model,
        'metrics': xgb_metrics,
        'true_labels': xgb_true,
        'pred_labels': xgb_pred
    }
    print(f"  Accuracy: {xgb_metrics['accuracy']:.4f}, F1-weighted: {xgb_metrics['f1_weighted']:.4f}")
    
    return model_results

def train_gnn_comparison_models(graph_data, class_weight_tensor):
    """
    Train GNN models for comparison (not main focus)
    """
    print("\n" + "=" * 70)
    print("GRAPH NEURAL NETWORKS (COMPARISON ONLY)")
    print("=" * 70)
    
    gnn_results = {}
    
    # 1. Train GCN model
    print("\n1. Training GCN (2 layers, hidden=128)...")
    gcn_model = EllipticGCN(
        feature_dim=graph_data.num_node_features,
        hidden_dim=128,
        output_dim=2,
        dropout_rate=0.3
    )
    
    trained_gcn = train_graph_model(gcn_model, graph_data, class_weight_tensor, 
                                   max_epochs=80, patience=10, learning_rate=0.01)
    
    gcn_metrics, gcn_true, gcn_pred = evaluate_model_performance(
        trained_gcn, graph_data, graph_data.test_mask, model_type='gnn'
    )
    gnn_results['GCN'] = {
        'model': trained_gcn,
        'metrics': gcn_metrics,
        'true_labels': gcn_true,
        'pred_labels': gcn_pred
    }
    print(f"  Accuracy: {gcn_metrics['accuracy']:.4f}, F1-weighted: {gcn_metrics['f1_weighted']:.4f}")
    
    # 2. Train GAT model
    print("\n2. Training GAT (2 layers, 4 heads, hidden=64)...")
    gat_model = EllipticGAT(
        feature_dim=graph_data.num_node_features,
        hidden_dim=64,
        output_dim=2,
        attention_heads=4,
        dropout_rate=0.4
    )
    
    trained_gat = train_graph_model(gat_model, graph_data, class_weight_tensor,
                                   max_epochs=80, patience=10, learning_rate=0.01)
    
    gat_metrics, gat_true, gat_pred = evaluate_model_performance(
        trained_gat, graph_data, graph_data.test_mask, model_type='gnn'
    )
    gnn_results['GAT'] = {
        'model': trained_gat,
        'metrics': gat_metrics,
        'true_labels': gat_true,
        'pred_labels': gat_pred
    }
    print(f"  Accuracy: {gat_metrics['accuracy']:.4f}, F1-weighted: {gat_metrics['f1_weighted']:.4f}")
    
    return gnn_results

def compile_results_table(all_results, output_directory):
    """
    Create comprehensive comparison table of all models
    """
    # Extract metrics from all model results
    comparison_dict = {}
    for model_name, model_data in all_results.items():
        comparison_dict[model_name] = model_data['metrics']
    
    # Create DataFrame
    results_df = pd.DataFrame(comparison_dict).T
    
    # Define column order
    metric_columns = ['accuracy', 'f1_weighted', 'f1_macro', 'precision', 'recall']
    results_df = results_df.reindex(columns=metric_columns)
    
    # Sort by F1-weighted score (descending)
    results_df = results_df.sort_values('f1_weighted', ascending=False)
    
    # Save to CSV
    output_file = output_directory / 'classical_focus_comparison.csv'
    results_df.to_csv(output_file)
    
    print(f"\nComparison table saved: {output_file}")
    
    # Display results
    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 70)
    print(results_df.round(4).to_string())
    
    return results_df

def visualize_f1_comparison(results_dataframe, output_directory):
    """
    Create visualization of F1 scores across all models
    """
    # Prepare data for visualization
    sorted_models = results_dataframe.sort_values('f1_weighted', ascending=True)
    model_names = sorted_models.index
    f1_scores = sorted_models['f1_weighted'].values
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Create horizontal bars
    bars = ax.barh(range(len(model_names)), f1_scores, 
                  color=plt.cm.viridis(np.linspace(0.2, 0.8, len(model_names))),
                  edgecolor='black', alpha=0.85)
    
    # Customize appearance
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=11)
    ax.set_xlabel('F1-Weighted Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison: F1-Weighted Scores', 
                fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for idx, (bar, score) in enumerate(zip(bars, f1_scores)):
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
               f'{score:.4f}', ha='left', va='center', fontsize=10,
               fontweight='bold')
    
    # Add average line
    avg_score = f1_scores.mean()
    ax.axvline(x=avg_score, color='red', linestyle='--', alpha=0.7, linewidth=2,
              label=f'Average: {avg_score:.4f}')
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    
    # Save figure
    output_file = output_directory / 'f1_score_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"F1 comparison visualization saved: {output_file}")
    plt.show()
    
    return sorted_models

def visualize_confusion_matrix_best_model(all_results, results_dataframe, output_directory):
    """
    Create confusion matrix visualization for best performing model
    """
    if len(results_dataframe) == 0:
        print("No results available for confusion matrix")
        return
    
    # Identify best model
    best_model_name = results_dataframe.index[0]
    
    if best_model_name in all_results:
        model_data = all_results[best_model_name]
        true_labels = model_data['true_labels']
        pred_labels = model_data['pred_labels']
        
        # Create confusion matrix
        conf_matrix = confusion_matrix(true_labels, pred_labels)
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Create heatmap
        heatmap = sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                             cbar_kws={'shrink': 0.8}, linewidths=1, linecolor='gray',
                             xticklabels=['Licit', 'Illicit'],
                             yticklabels=['Licit', 'Illicit'], ax=ax)
        
        # Customize appearance
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_title(f'Confusion Matrix: {best_model_name}', 
                    fontsize=14, fontweight='bold', pad=15)
        
        plt.tight_layout()
        
        # Save figure
        output_file = output_directory / f'confusion_matrix_{best_model_name}.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved: {output_file}")
        plt.show()
        
        # Display classification report
        print(f"\nDetailed Classification Report - {best_model_name}:")
        print("=" * 60)
        print(classification_report(true_labels, pred_labels,
                                   target_names=['Licit', 'Illicit'],
                                   zero_division=0))
    else:
        print(f"Could not find data for best model: {best_model_name}")

def main_execution():
    """
    Main execution function coordinating all components
    """
    # Setup environment
    output_dir = setup_environment()
    
    # Load and analyze dataset
    graph_data, dataset = load_dataset_complete()
    
    # Calculate class weights for GNN training
    class_weights = compute_class_weights_from_data(graph_data)
    
    # Dictionary to store all model results
    complete_results = {}
    
    # Train GNN models for comparison
    print("\n" + "=" * 70)
    print("PHASE 1: TRAINING GNN MODELS (BASELINE COMPARISON)")
    print("=" * 70)
    gnn_models_results = train_gnn_comparison_models(graph_data, class_weights)
    complete_results.update(gnn_models_results)
    
    # Train classical ML models (main focus)
    print("\n" + "=" * 70)
    print("PHASE 2: TRAINING CLASSICAL ML MODELS (MAIN FOCUS)")
    print("=" * 70)
    classical_models_results = train_classical_ml_models(graph_data)
    complete_results.update(classical_models_results)
    
    # Compile and display results
    print("\n" + "=" * 70)
    print("PHASE 3: RESULTS COMPILATION AND ANALYSIS")
    print("=" * 70)
    results_table = compile_results_table(complete_results, output_dir)
    
    # Create visualizations
    print("\n" + "=" * 70)
    print("PHASE 4: VISUALIZATION GENERATION")
    print("=" * 70)
    visualize_f1_comparison(results_table, output_dir)
    visualize_confusion_matrix_best_model(complete_results, results_table, output_dir)
    
    # Final analysis and summary
    print("\n" + "=" * 70)
    print("EXECUTION COMPLETE - FINAL ANALYSIS")
    print("=" * 70)
    
    if len(results_table) > 0:
        top_model = results_table.index[0]
        top_f1 = results_table.loc[top_model, 'f1_weighted']
        
        print(f"\nTOP PERFORMING MODEL: {top_model}")
        print(f"Best F1-weighted score: {top_f1:.4f}")
        
        # Categorize performance
        classical_models = ['LogisticRegression', 'RandomForest', 'XGBoost']
        gnn_models = ['GCN', 'GAT']
        
        classical_f1_scores = results_table.loc[results_table.index.intersection(classical_models), 'f1_weighted']
        gnn_f1_scores = results_table.loc[results_table.index.intersection(gnn_models), 'f1_weighted']
        
        if len(classical_f1_scores) > 0:
            print(f"Classical models average F1: {classical_f1_scores.mean():.4f}")
        if len(gnn_f1_scores) > 0:
            print(f"GNN models average F1: {gnn_f1_scores.mean():.4f}")
        
        print("\nKEY INSIGHTS:")
        print("1. Classical ML models effectively leverage engineered features")
        print("2. Tree-based methods (RandomForest, XGBoost) handle class imbalance well")
        print("3. GNNs provide useful baseline but may not outperform classical methods")
        print("4. Feature aggregation in Elliptic provides rich information for classical models")
    
    print(f"\nAll outputs saved in: {output_dir}")
    print("=" * 70)
    
    return complete_results, results_table

if __name__ == "__main__":
    # Execute main function
    model_results, performance_table = main_execution()