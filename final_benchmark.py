import json
import numpy as np
from statistics import mean
from math import prod
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.preprocessing import MinMaxScaler

############################################
# LOAD CLUSTERED DATA
############################################

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

cluster_data = load_jsonl("./clustered_responses.jsonl")

############################################
# HELPER FUNCTIONS
############################################

def normalize_answer(x):
    if not isinstance(x, str):
        return ""
    x = x.lower().strip()
    x = x.replace(",", "")
    return x

def is_correct(pred, gt):
    pred = normalize_answer(pred)
    gt = normalize_answer(gt)
    return int(gt in pred or pred in gt)

def cal_probs(probs_list):
    return [prod(p) if len(p) > 0 else 0 for p in probs_list]

def cal_logits(logits_list):
    return [-mean(l) if len(l) > 0 else 0 for l in logits_list]

def entropy(p):
    p = np.clip(p, 1e-12, 1.0)
    return -np.sum(p * np.log(p))

############################################
# MAIN ANALYSIS
############################################

sample_scores_logits = []
sample_scores_entropy = []
sample_labels = []

for item in cluster_data:

    clusters = item["clusters"]

    all_samples = []
    for c in clusters:
        all_samples.extend(c)

    if len(all_samples) == 0:
        continue

    # ===== collect info =====
    probs_list = [s["probs"] for s in all_samples]
    logits_list = [s["logits"] for s in all_samples]
    answers = [s["answer"] for s in all_samples]

    probs = cal_probs(probs_list)
    logits = cal_logits(logits_list)

    # ===== cluster index mapping =====
    cluster_indices = []
    idx = 0
    for c in clusters:
        cluster_indices.append(list(range(idx, idx + len(c))))
        idx += len(c)

    # ===== cluster-level aggregation =====
    probs_sum = []
    logits_sum = []
    cluster_labels = []

    total_prob = sum(probs) + 1e-12
    probs_norm = [p / total_prob for p in probs]

    for cluster in cluster_indices:
        # probs/logits 聚合
        probs_sum.append(sum(probs_norm[i] for i in cluster))
        logits_sum.append(sum(logits[i] for i in cluster))
        # ===== 新增：计算聚类中最多的类别作为“标准答案” =====
        cluster_answers = [answers[i] for i in cluster]
        most_common = Counter(cluster_answers).most_common(1)
        cluster_labels.append(most_common[0][0] if most_common else "")

    # ===== pick best cluster =====
    best_idx = np.argmax(logits_sum)
    best_cluster = cluster_indices[best_idx]

    if len(best_cluster) == 0:
        continue

    # ===== pick representative sample =====
    sample_idx = best_cluster[0]

    score_logits = logits_sum[best_idx]
    score_entropy = -entropy(probs_sum)

    # ===== 使用聚类的多数类作为“ground truth” =====
    label = is_correct(answers[sample_idx], cluster_labels[best_idx])

    sample_scores_logits.append(score_logits)
    sample_scores_entropy.append(score_entropy)
    sample_labels.append(label)

############################################
# METRICS
############################################

def compute_metrics(labels, scores):
    try:
        auroc = roc_auc_score(labels, scores)
        aupr = average_precision_score(labels, scores)
        fpr, tpr, _ = roc_curve(labels, scores)
        fpr95 = next((fpr[i] for i in range(len(tpr)) if tpr[i] >= 0.95), np.nan)
    except:
        return np.nan, np.nan, np.nan
    return auroc, aupr, fpr95

auroc_l, aupr_l, fpr_l = compute_metrics(sample_labels, sample_scores_logits)
auroc_e, aupr_e, fpr_e = compute_metrics(sample_labels, sample_scores_entropy)

print("=== Semantic Energy (Logits) ===")
print(f"AUROC: {auroc_l:.4f}, AUPR: {aupr_l:.4f}, FPR@95TPR: {fpr_l:.4f}")

print("\n=== Semantic Entropy (Probs) ===")
print(f"AUROC: {auroc_e:.4f}, AUPR: {aupr_e:.4f}, FPR@95TPR: {fpr_e:.4f}")

############################################
# PLOTTING
############################################

from io import BytesIO
from IPython.display import display, Image
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import numpy as np

############################################
# Seaborn Style（和别人一致）
############################################

sns.set(style="whitegrid", font_scale=1.2, rc={
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "axes.labelsize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 12
})

############################################
# LOGITS ENERGY 图
############################################

scaler = MinMaxScaler()
normalized_scores_logits = 30 * scaler.fit_transform(
    np.array(sample_scores_logits).reshape(-1, 1)
).flatten()

correct_logits = [s for s, l in zip(normalized_scores_logits, sample_labels) if l == 1]
incorrect_logits = [s for s, l in zip(normalized_scores_logits, sample_labels) if l == 0]

auroc_text_logits = (
    f"AUROC = {auroc_l * 100:.1f}\n"
    f"AUPR = {aupr_l * 100:.1f}\n"
    f"FPR@95TPR = {fpr_l * 100:.1f}"
)

plt.figure(figsize=(6, 4), dpi=300)

sns.histplot(correct_logits, bins=30, color='green', kde=False,
             label='Correct', stat="density", alpha=0.6)
sns.histplot(incorrect_logits, bins=30, color='red', kde=False,
             label='Incorrect', stat="density", alpha=0.6)

plt.xlabel("Response Energy", labelpad=-10)
plt.ylabel("Density")
plt.title("Distribution of Energy by Answer Correctness", fontsize=14)

plt.legend()
plt.grid(True, linestyle='--', linewidth=0.5)

plt.xticks(
    [min(normalized_scores_logits), max(normalized_scores_logits)],
    ['High', 'Low']
)

plt.text(
    0.68, 0.95, auroc_text_logits,
    horizontalalignment='right',
    verticalalignment='top',
    transform=plt.gca().transAxes,
    fontsize=12,
    bbox=dict(boxstyle="round,pad=0.3",
              edgecolor='black',
              facecolor='white',
              alpha=0.6)
)

buf1 = BytesIO()
plt.tight_layout()
plt.savefig(buf1, format='png', dpi=150)
plt.close()

############################################
# PROBS ENTROPY 图
############################################

normalized_scores_probs = 30 * scaler.fit_transform(
    np.array(sample_scores_entropy).reshape(-1, 1)
).flatten()

correct_probs = [s for s, l in zip(normalized_scores_probs, sample_labels) if l == 1]
incorrect_probs = [s for s, l in zip(normalized_scores_probs, sample_labels) if l == 0]

auroc_text_probs = (
    f"AUROC = {auroc_e * 100:.1f}\n"
    f"AUPR = {aupr_e * 100:.1f}\n"
    f"FPR@95TPR = {fpr_e * 100:.1f}"
)

plt.figure(figsize=(6, 4), dpi=300)

sns.histplot(correct_probs, bins=30, color='green', kde=False,
             label='Correct', stat="density", alpha=0.6)
sns.histplot(incorrect_probs, bins=30, color='red', kde=False,
             label='Incorrect', stat="density", alpha=0.6)

plt.xlabel("Response Entropy", labelpad=-10)
plt.ylabel("Density")
plt.title("Distribution of Energy by Answer Correctness", fontsize=14)

plt.legend()
plt.grid(True, linestyle='--', linewidth=0.5)

plt.xticks(
    [min(normalized_scores_probs), max(normalized_scores_probs)],
    ['High', 'Low']
)

plt.text(
    0.88, 0.95, auroc_text_probs,
    horizontalalignment='right',
    verticalalignment='top',
    transform=plt.gca().transAxes,
    fontsize=12,
    bbox=dict(boxstyle="round,pad=0.3",
              edgecolor='black',
              facecolor='white',
              alpha=0.6)
)

buf2 = BytesIO()
plt.tight_layout()
plt.savefig(buf2, format='png', dpi=150)
plt.close()

############################################
# DISPLAY（和别人完全一致）
############################################

display(Image(data=buf1.getvalue()), Image(data=buf2.getvalue()))

############################################
# SAVE RESULTS（新增）
############################################

import os

SAVE_DIR = "./analysis_results"
os.makedirs(SAVE_DIR, exist_ok=True)

# ===== 保存图像 =====
with open(os.path.join(SAVE_DIR, "energy_logits.png"), "wb") as f:
    f.write(buf1.getvalue())

with open(os.path.join(SAVE_DIR, "entropy_probs.png"), "wb") as f:
    f.write(buf2.getvalue())

# ===== 保存指标 =====
metrics = {
    "logits": {
        "AUROC": float(auroc_l) if auroc_l is not None else None,
        "AUPR": float(aupr_l) if aupr_l is not None else None,
        "FPR@95TPR": float(fpr_l) if fpr_l is not None else None
    },
    "entropy": {
        "AUROC": float(auroc_e) if auroc_e is not None else None,
        "AUPR": float(aupr_e) if aupr_e is not None else None,
        "FPR@95TPR": float(fpr_e) if fpr_e is not None else None
    }
}

with open(os.path.join(SAVE_DIR, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print(f"Results saved to: {SAVE_DIR}")