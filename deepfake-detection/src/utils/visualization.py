import matplotlib.pyplot as plt
from sklearn import metrics


def plot_roc_curve(y_true, y_scores, title: str = "ROC"):
    fpr, tpr, _ = metrics.roc_curve(y_true, y_scores)
    auc = metrics.auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    return plt
