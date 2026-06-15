# ============================================================
# TASK 3 - CAR PRICE PREDICTION WITH MACHINE LEARNING
# AICTE OASIS INFOBYTE Data Science Internship
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 62)
print("   CAR PRICE PREDICTION WITH MACHINE LEARNING - TASK 3")
print("   AICTE OASIS INFOBYTE DATA SCIENCE INTERNSHIP")
print("=" * 62)

# ─────────────────────────────────────────────────────────────
# STEP 1: Create Realistic Car Dataset
# ─────────────────────────────────────────────────────────────
np.random.seed(42)
n = 1000

brands = {
    'Maruti':   (3, 8),   'Hyundai': (4, 12), 'Honda':   (6, 15),
    'Toyota':   (7, 18),  'Ford':    (5, 13),  'BMW':     (25, 80),
    'Mercedes': (30, 90), 'Audi':    (22, 75), 'Tata':    (4, 10),
    'Mahindra': (5, 14),
}
fuel_types   = ['Petrol', 'Diesel', 'CNG', 'Electric']
transmissions= ['Manual', 'Automatic']
owner_types  = ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above']
seller_types = ['Dealer', 'Individual', 'Trustmark Dealer']

rows = []
for _ in range(n):
    brand     = np.random.choice(list(brands.keys()))
    base_lo, base_hi = brands[brand]
    year      = np.random.randint(2005, 2023)
    age       = 2023 - year
    km        = np.random.randint(5000, 200000)
    fuel      = np.random.choice(fuel_types,  p=[0.45, 0.35, 0.12, 0.08])
    trans     = np.random.choice(transmissions, p=[0.60, 0.40])
    owner     = np.random.choice(owner_types,   p=[0.50, 0.30, 0.15, 0.05])
    seller    = np.random.choice(seller_types,  p=[0.45, 0.45, 0.10])
    seats     = np.random.choice([4, 5, 6, 7, 8], p=[0.05, 0.65, 0.05, 0.20, 0.05])
    mileage   = round(np.random.uniform(8, 30), 1)
    engine    = np.random.choice([800,1000,1200,1400,1500,1600,1800,2000,2400,3000])
    max_power = round(engine * np.random.uniform(0.05, 0.12), 1)

    # Base price logic
    base_price = np.random.uniform(base_lo, base_hi)
    # Depreciation
    base_price *= max(0.2, 1 - age * 0.06)
    # km penalty
    base_price *= max(0.4, 1 - km / 400000)
    # Automatic premium
    if trans == 'Automatic': base_price *= 1.15
    # Fuel premium
    if fuel == 'Diesel':   base_price *= 1.10
    if fuel == 'Electric': base_price *= 1.25
    # Owner penalty
    owner_mult = {'First Owner':1.0,'Second Owner':0.85,'Third Owner':0.72,'Fourth & Above':0.60}
    base_price *= owner_mult[owner]
    # Engine size
    base_price *= (1 + engine / 50000)
    # Noise
    base_price *= np.random.uniform(0.88, 1.12)
    base_price  = round(max(0.5, base_price), 2)

    rows.append({
        'Brand': brand, 'Year': year, 'Age': age,
        'Km_Driven': km, 'Fuel_Type': fuel,
        'Transmission': trans, 'Owner_Type': owner,
        'Seller_Type': seller, 'Seats': seats,
        'Mileage_kmpl': mileage, 'Engine_CC': engine,
        'Max_Power_bhp': max_power,
        'Selling_Price_Lakh': base_price
    })

df = pd.DataFrame(rows)

print(f"\n📊 Dataset Shape : {df.shape}")
print(f"\n🔍 First 5 Rows:")
print(df.head().to_string(index=False))
print(f"\n📈 Statistics:")
print(df.describe().round(2).to_string())
print(f"\n✅ Null Values   : {df.isnull().sum().sum()}")

# ─────────────────────────────────────────────────────────────
# STEP 2: EDA – PLOT 1: Price Distribution
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('💰 Car Selling Price Distribution', fontsize=14, fontweight='bold')

axes[0].hist(df['Selling_Price_Lakh'], bins=40, color='#3498DB', edgecolor='white')
axes[0].set_title('Raw Price Distribution')
axes[0].set_xlabel('Price (Lakh ₹)')
axes[0].set_ylabel('Count')

axes[1].hist(np.log1p(df['Selling_Price_Lakh']), bins=40, color='#2ECC71', edgecolor='white')
axes[1].set_title('Log-Transformed Price (Normalized)')
axes[1].set_xlabel('Log(Price)')
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.savefig('/home/claude/cp_plot1_price_dist.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Plot 1 saved: Price Distribution")

# ─────────────────────────────────────────────────────────────
# STEP 3: EDA – PLOT 2: Brand vs Avg Price
# ─────────────────────────────────────────────────────────────
brand_avg = df.groupby('Brand')['Selling_Price_Lakh'].mean().sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 7))
colors_b = ['#E74C3C' if v > brand_avg.mean() else '#3498DB' for v in brand_avg]
bars = ax.barh(brand_avg.index, brand_avg.values, color=colors_b, edgecolor='white')
for bar, val in zip(bars, brand_avg.values):
    ax.text(bar.get_width()+0.2, bar.get_y()+bar.get_height()/2,
            f'₹{val:.1f}L', va='center', fontsize=9)
ax.axvline(brand_avg.mean(), color='black', linestyle='--',
           label=f'Avg: ₹{brand_avg.mean():.1f}L')
ax.set_title('🚗 Brand-wise Average Selling Price', fontsize=13, fontweight='bold')
ax.set_xlabel('Average Price (Lakh ₹)')
ax.legend()
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/cp_plot2_brand_price.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 2 saved: Brand vs Price")

# ─────────────────────────────────────────────────────────────
# STEP 4: EDA – PLOT 3: Correlation Heatmap
# ─────────────────────────────────────────────────────────────
num_cols = ['Year','Age','Km_Driven','Mileage_kmpl','Engine_CC',
            'Max_Power_bhp','Seats','Selling_Price_Lakh']
corr = df[num_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            mask=mask, ax=ax, linewidths=0.5,
            cbar_kws={'label': 'Correlation'})
ax.set_title('🔗 Feature Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/cp_plot3_correlation.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 3 saved: Correlation Heatmap")

# ─────────────────────────────────────────────────────────────
# STEP 5: EDA – PLOT 4: Fuel Type & Transmission vs Price
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('⛽ Fuel Type & Transmission vs Price', fontsize=13, fontweight='bold')

fuel_avg = df.groupby('Fuel_Type')['Selling_Price_Lakh'].mean().sort_values(ascending=False)
axes[0].bar(fuel_avg.index, fuel_avg.values,
            color=['#E74C3C','#3498DB','#2ECC71','#9B59B6'], edgecolor='black')
for i, (idx, val) in enumerate(fuel_avg.items()):
    axes[0].text(i, val+0.2, f'₹{val:.1f}L', ha='center', fontweight='bold')
axes[0].set_title('Fuel Type vs Avg Price')
axes[0].set_ylabel('Avg Price (Lakh ₹)')
axes[0].grid(True, axis='y', alpha=0.3)

trans_avg = df.groupby('Transmission')['Selling_Price_Lakh'].mean()
axes[1].bar(trans_avg.index, trans_avg.values,
            color=['#F39C12','#1ABC9C'], edgecolor='black', width=0.4)
for i, (idx, val) in enumerate(trans_avg.items()):
    axes[1].text(i, val+0.2, f'₹{val:.1f}L', ha='center', fontweight='bold')
axes[1].set_title('Transmission vs Avg Price')
axes[1].set_ylabel('Avg Price (Lakh ₹)')
axes[1].grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/cp_plot4_fuel_trans.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 4 saved: Fuel & Transmission")

# ─────────────────────────────────────────────────────────────
# STEP 6: Feature Engineering & Encoding
# ─────────────────────────────────────────────────────────────
df_ml = df.copy()
le = LabelEncoder()
cat_cols = ['Brand','Fuel_Type','Transmission','Owner_Type','Seller_Type']
for col in cat_cols:
    df_ml[col] = le.fit_transform(df_ml[col])

X = df_ml.drop('Selling_Price_Lakh', axis=1)
y = df_ml['Selling_Price_Lakh']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n✂️  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print(f"📌 Features used: {list(X.columns)}")

# ─────────────────────────────────────────────────────────────
# STEP 7: Train Multiple Models
# ─────────────────────────────────────────────────────────────
models = {
    'Linear Regression'        : LinearRegression(),
    'Ridge Regression'         : Ridge(alpha=1.0),
    'Lasso Regression'         : Lasso(alpha=0.1),
    'Decision Tree'            : DecisionTreeRegressor(max_depth=8, random_state=42),
    'Random Forest'            : RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting'        : GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = {}
print("\n" + "─" * 62)
print("  MODEL TRAINING & EVALUATION")
print("─" * 62)

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    results[name] = {'model': model, 'y_pred': y_pred,
                     'MAE': mae, 'RMSE': rmse, 'R2': r2}
    print(f"\n🤖 {name}")
    print(f"   R²  : {r2:.4f}  |  MAE: ₹{mae:.2f}L  |  RMSE: ₹{rmse:.2f}L")

best_name = max(results, key=lambda k: results[k]['R2'])
print("\n" + "─" * 62)
print(f"🏆 Best Model: {best_name}  (R² = {results[best_name]['R2']:.4f})")
print("─" * 62)

# ─────────────────────────────────────────────────────────────
# STEP 8: PLOT 5 – Model Comparison
# ─────────────────────────────────────────────────────────────
names  = list(results.keys())
r2s    = [results[n]['R2']   for n in names]
maes   = [results[n]['MAE']  for n in names]
rmses  = [results[n]['RMSE'] for n in names]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('📊 Model Comparison – Car Price Prediction', fontsize=14, fontweight='bold')

short = ['LR','Ridge','Lasso','DT','RF','GB']
bar_colors = ['#E74C3C' if n==best_name else '#3498DB' for n in names]

axes[0].bar(short, r2s, color=bar_colors, edgecolor='black')
for i, v in enumerate(r2s):
    axes[0].text(i, v+0.005, f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')
axes[0].set_title('R² Score (Higher = Better)')
axes[0].set_ylabel('R²')
axes[0].set_ylim(0, 1.05)
axes[0].grid(True, axis='y', alpha=0.3)

axes[1].bar(short, maes, color=bar_colors, edgecolor='black')
for i, v in enumerate(maes):
    axes[1].text(i, v+0.05, f'{v:.2f}', ha='center', fontsize=9, fontweight='bold')
axes[1].set_title('MAE – Lakh ₹ (Lower = Better)')
axes[1].set_ylabel('MAE (₹ Lakh)')
axes[1].grid(True, axis='y', alpha=0.3)

axes[2].bar(short, rmses, color=bar_colors, edgecolor='black')
for i, v in enumerate(rmses):
    axes[2].text(i, v+0.05, f'{v:.2f}', ha='center', fontsize=9, fontweight='bold')
axes[2].set_title('RMSE – Lakh ₹ (Lower = Better)')
axes[2].set_ylabel('RMSE (₹ Lakh)')
axes[2].grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/cp_plot5_model_compare.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Plot 5 saved: Model Comparison")

# ─────────────────────────────────────────────────────────────
# STEP 9: PLOT 6 – Actual vs Predicted (Best Model)
# ─────────────────────────────────────────────────────────────
best_pred = results[best_name]['y_pred']
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f'🎯 {best_name} – Actual vs Predicted Price', fontsize=13, fontweight='bold')

axes[0].scatter(y_test, best_pred, alpha=0.4, color='#3498DB', s=20)
mn, mx = min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())
axes[0].plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Price (₹ Lakh)')
axes[0].set_ylabel('Predicted Price (₹ Lakh)')
axes[0].set_title('Actual vs Predicted')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

residuals = y_test.values - best_pred
axes[1].hist(residuals, bins=40, color='#E74C3C', edgecolor='white', alpha=0.8)
axes[1].axvline(0, color='black', linestyle='--', linewidth=2)
axes[1].set_title('Residual Distribution')
axes[1].set_xlabel('Residual (₹ Lakh)')
axes[1].set_ylabel('Count')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/cp_plot6_actual_vs_pred.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 6 saved: Actual vs Predicted")

# ─────────────────────────────────────────────────────────────
# STEP 10: PLOT 7 – Feature Importance (Random Forest)
# ─────────────────────────────────────────────────────────────
rf_model = results['Random Forest']['model']
feat_imp  = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 7))
colors_fi = ['#E74C3C' if v == feat_imp.max() else '#3498DB' for v in feat_imp]
feat_imp.plot(kind='barh', ax=ax, color=colors_fi, edgecolor='white')
ax.set_title('🔍 Feature Importance – Random Forest', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/cp_plot7_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 7 saved: Feature Importance")

# ─────────────────────────────────────────────────────────────
# STEP 11: Predict on New Cars
# ─────────────────────────────────────────────────────────────
best_model = results[best_name]['model']

print("\n" + "─" * 62)
print("  🔮 PREDICT PRICE FOR NEW CARS")
print("─" * 62)

# Encode: Maruti=6, Hyundai=3, BMW=1 | Petrol=2,Diesel=0 | Manual=1,Auto=0
# Owner: First=0 | Dealer=0,Individual=1 | Seats=5
# Features: Brand,Year,Age,Km_Driven,Fuel,Trans,Owner,Seller,Seats,Mileage,Engine,MaxPower
new_cars = np.array([
    [6, 2020, 3,  25000, 2, 1, 0, 0, 5, 18.5, 1200, 82.0],   # Maruti 2020 Petrol Manual
    [3, 2018, 5,  60000, 0, 0, 0, 1, 5, 22.0, 1500, 98.0],   # Hyundai 2018 Diesel Auto
    [1, 2021, 2,  10000, 2, 0, 0, 0, 5, 12.0, 2000,190.0],   # BMW 2021 Petrol Auto
])
new_cars_sc = scaler.transform(new_cars)
preds = best_model.predict(new_cars_sc)

car_labels = ['Maruti 2020 (Petrol, Manual, 25K km)',
              'Hyundai 2018 (Diesel, Auto, 60K km)',
              'BMW 2021 (Petrol, Auto, 10K km)']
for label, price in zip(car_labels, preds):
    print(f"  🚗 {label}  →  ₹{price:.2f} Lakh")

# ─────────────────────────────────────────────────────────────
# STEP 12: Summary
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  📊 FINAL SUMMARY")
print("=" * 62)
print(f"  Dataset    : {n} cars, {len(X.columns)} features")
print(f"  Best Model : {best_name}")
print(f"  R² Score   : {results[best_name]['R2']:.4f}")
print(f"  MAE        : ₹{results[best_name]['MAE']:.2f} Lakh")
print(f"  RMSE       : ₹{results[best_name]['RMSE']:.2f} Lakh")
print("=" * 62)
print("\n✅ ALL TASKS COMPLETE!\n")