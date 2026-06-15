# ============================================
# IRIS FLOWER CLASSIFICATION - TASK 1
# AICTE OASIS INFOBYTE Internship
# ============================================

# Step 1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

print("=" * 55)
print("   IRIS FLOWER CLASSIFICATION - TASK 1")
print("   AICTE OASIS INFOBYTE DATA SCIENCE")
print("=" * 55)

# ─────────────────────────────────────────────
# Step 2: Load Dataset
# ─────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("\n📊 Dataset Shape:", df.shape)
print("\n🌸 First 5 rows:")
print(df.head().to_string())

print("\n📈 Dataset Info:")
print(df.describe().round(2).to_string())

print("\n🌺 Species Count:")
print(df['species'].value_counts())

# ─────────────────────────────────────────────
# Step 3: Visualization
# ─────────────────────────────────────────────
colors = {'setosa': '#FF6B6B', 'versicolor': '#4ECDC4', 'virginica': '#45B7D1'}
color_list = [colors[s] for s in df['species']]

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('🌸 Iris Flower - Exploratory Data Analysis', fontsize=16, fontweight='bold')

features = iris.feature_names

# Scatter plots for feature pairs
pairs = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
for ax, (i, j) in zip(axes.flatten(), pairs):
    for species, color in colors.items():
        mask = df['species'] == species
        ax.scatter(df.loc[mask, features[i]],
                   df.loc[mask, features[j]],
                   c=color, label=species, alpha=0.7, s=40)
    ax.set_xlabel(features[i], fontsize=9)
    ax.set_ylabel(features[j], fontsize=9)
    ax.set_title(f'{features[i][:4]} vs {features[j][:4]}', fontsize=10)

handles = [mpatches.Patch(color=c, label=l) for l, c in colors.items()]
fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=11,
           bbox_to_anchor=(0.5, -0.02))
plt.tight_layout()
plt.savefig('/home/claude/iris_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ EDA plot saved: iris_eda.png")

# ─────────────────────────────────────────────
# Step 4: Prepare Data
# ─────────────────────────────────────────────
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n✂️  Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# Step 5: Train Multiple Models
# ─────────────────────────────────────────────
models = {
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree'       : DecisionTreeClassifier(random_state=42),
    'Support Vector Machine': SVC(kernel='rbf', C=1.0, random_state=42)
}

results = {}
print("\n" + "─" * 55)
print("  MODEL TRAINING & EVALUATION")
print("─" * 55)

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {'model': model, 'accuracy': acc, 'y_pred': y_pred}
    print(f"\n🤖 {name}")
    print(f"   Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred,
          target_names=iris.target_names, zero_division=0))

# ─────────────────────────────────────────────
# Step 6: Best Model
# ─────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['accuracy'])
best_model = results[best_name]['model']
print("─" * 55)
print(f"🏆 Best Model: {best_name} "
      f"({results[best_name]['accuracy']*100:.2f}% accuracy)")
print("─" * 55)

# ─────────────────────────────────────────────
# Step 7: Confusion Matrix Plot
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Confusion Matrices – All Models', fontsize=14, fontweight='bold')

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    disp = ConfusionMatrixDisplay(cm, display_labels=iris.target_names)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f"{name}\n({res['accuracy']*100:.1f}%)", fontsize=10)

plt.tight_layout()
plt.savefig('/home/claude/iris_confusion.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Confusion matrix plot saved: iris_confusion.png")

# ─────────────────────────────────────────────
# Step 8: Accuracy Bar Chart
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
names = list(results.keys())
accs  = [results[n]['accuracy'] * 100 for n in names]
bars  = ax.bar(names, accs, color=['#FF6B6B','#4ECDC4','#45B7D1'],
               edgecolor='black', width=0.5)
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
ax.set_ylim(85, 105)
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Model Accuracy Comparison – Iris Classification', fontsize=13, fontweight='bold')
ax.set_xticklabels(names, rotation=10)
plt.tight_layout()
plt.savefig(r'C:\Users\Al Madina\Desktop\python_demo\iris_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Accuracy chart saved: iris_accuracy.png")

# ─────────────────────────────────────────────
# Step 9: Predict on NEW sample
# ─────────────────────────────────────────────
print("\n" + "─" * 55)
print("  🔮 PREDICTION ON NEW SAMPLE")
print("─" * 55)
samples = np.array([
    [5.1, 3.5, 1.4, 0.2],   # likely setosa
    [6.7, 3.1, 4.7, 1.5],   # likely versicolor
    [6.3, 3.3, 6.0, 2.5],   # likely virginica
])
samples_sc = scaler.transform(samples)
predictions = best_model.predict(samples_sc)
for i, (sample, pred) in enumerate(zip(samples, predictions)):
    print(f"  Sample {i+1}: {sample} → 🌸 {iris.target_names[pred].upper()}")

print("\n✅ ALL TASKS COMPLETE!\n")