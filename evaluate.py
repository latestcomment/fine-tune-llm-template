import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, accuracy_score, confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

import wandb

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    
    # Get probabilities for positive class
    if logits.shape[1] == 2:
        probs = 1 / (1 + np.exp(-logits[:, 1]))  # sigmoid
    else:
        probs = 1 / (1 + np.exp(-logits.squeeze()))
    
    # ROC curve to find best threshold
    fpr, tpr, thresholds = roc_curve(labels, probs)
    gmeans = np.sqrt(tpr * (1 - fpr))
    best_idx = np.argmax(gmeans)
    best_threshold = thresholds[best_idx]
    
    # Predictions using best threshold
    preds = (probs >= best_threshold).astype(int)
    
    # Metrics
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)
    f1 = f1_score(labels, preds)
    auc = roc_auc_score(labels, probs)
    acc = accuracy_score(labels, preds)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    # --- ROC curve logging ---
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {auc:.4f}')
    plt.scatter(fpr[best_idx], tpr[best_idx], color='red', label=f'Best threshold={best_threshold:.2f}')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.tight_layout()
    wandb.log({"roc_curve": wandb.Image(plt)})
    plt.close()
    
    # --- Confusion matrix logging ---
    cm = np.array([[tn, fp], [fn, tp]])
    plt.figure(figsize=(4,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"])
    plt.title("Confusion Matrix")
    plt.tight_layout()
    wandb.log({"confusion_matrix": wandb.Image(plt)})
    plt.close()
    
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "best_threshold": best_threshold,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn
    }