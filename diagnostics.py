import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_residuals(y_true, y_pred, label="Set", save_path=None):
    residuals = y_true - y_pred
    plt.figure(figsize=(8, 4))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(0, color='red', linestyle='--')
    plt.title(f"Residuals Plot ({label})")
    plt.xlabel("Predicted")
    plt.ylabel("Residuals")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved residual plot to {save_path}")
    plt.show()
    plt.close()

def plot_feature_importance(model, feature_names, save_path=None):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importances[indices], y=np.array(feature_names)[indices])
        plt.title("Feature Importance")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            print(f"Saved feature importance plot to {save_path}")
        plt.show()
        plt.close()