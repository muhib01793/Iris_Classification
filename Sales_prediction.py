# ============================================================
# TASK 5 - SALES PREDICTION USING PYTHON
# AICTE OASIS INFOBYTE Data Science Internship
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 62)
print("   SALES PREDICTION USING PYTHON - TASK 5")
print("   AICTE OASIS INFOBYTE DATA SCIENCE INTERNSHIP")
print("=" * 62)

# ─────────────────────────────────────────────────────────────
# STEP 1: Create Realistic Sales Dataset
# ─────────────────────────────────────────────────────────────
np.random.seed(42)
n = 1200

products    = ['Electronics', 'Clothing', 'Food', 'Furniture', 'Sports', 'Books', 'Toys']
platforms   = ['TV', 'Social Media', 'Newspaper', 'Online', 'Radio']
segments    = ['Youth', 'Adults', 'Seniors', 'Families', 'Professionals']
regions     = ['North', 'South', 'East', 'West', 'Central']
seasons     = ['Summer', 'Winter', 'Spring', 'Autumn']

# Ad spend budgets per platform (in thousands)
platform_roi = {'TV': 3.2, 'Social Media': 4.5, 'Newspaper': 1.8, 'Online': 5.1, 'Radio': 2.3}
product_base = {'Electronics': 80, 'Clothing': 45, 'Food': 30,
                'Furniture': 70, 'Sports': 40, 'Books': 20, 'Toys': 35}
season_mult  = {'Summer': 1.15, 'Winter': 1.25, 'Spring': 1.05, 'Autumn': 0.95}
region_mult  = {'North': 1.10, 'South': 1.05, 'East': 0.95, 'West': 1.20, 'Central': 1.00}

rows = []
for _ in range(n):
    product   = np.random.choice(products)
    platform  = np.random.choice(platforms)
    segment   = np.random.choice(segments)
    region    = np.random.choice(regions)
    season    = np.random.choice(seasons)
    year      = np.random.randint(2020, 2024)
    month     = np.random.randint(1, 13)

    tv_spend     = np.random.uniform(0, 300)
    social_spend = np.random.uniform(0, 200)
    news_spend   = np.random.uniform(0, 100)
    online_spend = np.random.uniform(0, 250)
    radio_spend  = np.random.uniform(0, 80)
    total_ad     = tv_spend + social_spend + news_spend + online_spend + radio_spend

    discount     = np.random.uniform(0, 40)
    price        = np.random.uniform(50, 500)
    competitor   = np.random.uniform(0.7, 1.3)   # competitor price ratio

    # Sales formula
    base = product_base[product]
    sales = (
        base
        + tv_spend     * 0.045
        + social_spend * 0.082
        + news_spend   * 0.028
        + online_spend * 0.095
        + radio_spend  * 0.035
        + discount     * 1.20
        - price        * 0.04
        + competitor   * 15
    )
    sales *= season_mult[season]
    sales *= region_mult[region]
    sales *= np.random.uniform(0.85, 1.15)   # noise
    sales  = round(max(5, sales), 2)

    rows.append({
        'Product_Category' : product,
        'Ad_Platform'      : platform,
        'Customer_Segment' : segment,
        'Region'           : region,
        'Season'           : season,
        'Year'             : year,
        'Month'            : month,
        'TV_Spend'         : round(tv_spend, 2),
        'Social_Media_Spend': round(social_spend, 2),
        'Newspaper_Spend'  : round(news_spend, 2),
        'Online_Spend'     : round(online_spend, 2),
        'Radio_Spend'      : round(radio_spend, 2),
        'Total_Ad_Spend'   : round(total_ad, 2),
        'Discount_Pct'     : round(discount, 2),
        'Price'            : round(price, 2),
        'Competitor_Ratio' : round(competitor, 3),
        'Sales'            : sales
    })

df = pd.DataFrame(rows)

print(f"\n📊 Dataset Shape   : {df.shape}")
print(f"\n🔍 First 5 Rows:")
print(df.head().to_string(index=False))
print(f"\n📈 Sales Statistics:")
print(df[['TV_Spend','Social_Media_Spend','Online_Spend','Total_Ad_Spend','Sales']].describe().round(2).to_string())
print(f"\n✅ Null Values: {df.isnull().sum().sum()}")

# ─────────────────────────────────────────────────────────────
# STEP 2: PLOT 1 – Sales Distribution & Trends
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('📊 Sales Distribution & Overview', fontsize=14, fontweight='bold')

axes[0].hist(df['Sales'], bins=40, color='#3498DB', edgecolor='white', alpha=0.85)
axes[0].set_title('Sales Distribution')
axes[0].set_xlabel('Sales (Units)')
axes[0].set_ylabel('Frequency')
axes[0].grid(True, alpha=0.3)

prod_avg = df.groupby('Product_Category')['Sales'].mean().sort_values(ascending=False)
axes[1].bar(prod_avg.index, prod_avg.values,
            color=['#E74C3C','#3498DB','#2ECC71','#9B59B6','#F39C12','#1ABC9C','#E67E22'],
            edgecolor='white')
axes[1].set_title('Avg Sales by Product Category')
axes[1].set_ylabel('Avg Sales')
axes[1].tick_params(axis='x', rotation=30)
axes[1].grid(True, axis='y', alpha=0.3)

season_avg = df.groupby('Season')['Sales'].mean()
axes[2].bar(season_avg.index, season_avg.values,
            color=['#E74C3C','#3498DB','#2ECC71','#F39C12'], edgecolor='white')
for i, (idx, val) in enumerate(season_avg.items()):
    axes[2].text(i, val+0.5, f'{val:.1f}', ha='center', fontweight='bold', fontsize=10)
axes[2].set_title('Avg Sales by Season')
axes[2].set_ylabel('Avg Sales')
axes[2].grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/sales_plot1_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Plot 1 saved: Overview")

# ─────────────────────────────────────────────────────────────
# STEP 3: PLOT 2 – Ad Spend vs Sales (Scatter)
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('💰 Advertising Spend vs Sales', fontsize=14, fontweight='bold')

spend_cols = [('TV_Spend','📺 TV'),('Social_Media_Spend','📱 Social Media'),
              ('Online_Spend','🌐 Online'),('Total_Ad_Spend','💰 Total Ad Spend')]
colors_s   = ['#E74C3C','#3498DB','#2ECC71','#9B59B6']

for ax, (col, title), color in zip(axes.flatten(), spend_cols, colors_s):
    ax.scatter(df[col], df['Sales'], alpha=0.3, color=color, s=15)
    z = np.polyfit(df[col], df['Sales'], 1)
    p = np.poly1d(z)
    xline = np.linspace(df[col].min(), df[col].max(), 100)
    ax.plot(xline, p(xline), 'k--', linewidth=2, label='Trend')
    corr = df[col].corr(df['Sales'])
    ax.set_title(f'{title} (r = {corr:.2f})')
    ax.set_xlabel(f'{col} (₹K)')
    ax.set_ylabel('Sales')
    ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/sales_plot2_adspend.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 2 saved: Ad Spend vs Sales")

# ─────────────────────────────────────────────────────────────
# STEP 4: PLOT 3 – Correlation Heatmap
# ─────────────────────────────────────────────────────────────
num_cols = ['TV_Spend','Social_Media_Spend','Newspaper_Spend','Online_Spend',
            'Radio_Spend','Total_Ad_Spend','Discount_Pct','Price',
            'Competitor_Ratio','Sales']
corr = df[num_cols].corr()

fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            mask=mask, ax=ax, linewidths=0.5,
            cbar_kws={'label': 'Correlation'})
ax.set_title('🔗 Feature Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/sales_plot3_correlation.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 3 saved: Correlation Heatmap")

# ─────────────────────────────────────────────────────────────
# STEP 5: PLOT 4 – Region & Platform Analysis
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('🗺️ Region & Platform Sales Analysis', fontsize=14, fontweight='bold')

region_avg = df.groupby('Region')['Sales'].mean().sort_values(ascending=False)
bars = axes[0].bar(region_avg.index, region_avg.values,
                   color=['#E74C3C','#3498DB','#2ECC71','#9B59B6','#F39C12'],
                   edgecolor='white')
for bar, val in zip(bars, region_avg.values):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 f'{val:.1f}', ha='center', fontweight='bold', fontsize=10)
axes[0].set_title('Avg Sales by Region')
axes[0].set_ylabel('Avg Sales')
axes[0].grid(True, axis='y', alpha=0.3)

plat_avg = df.groupby('Ad_Platform')['Sales'].mean().sort_values(ascending=True)
axes[1].barh(plat_avg.index, plat_avg.values,
             color=['#1ABC9C','#E74C3C','#3498DB','#9B59B6','#F39C12'],
             edgecolor='white')
for i, (idx, val) in enumerate(plat_avg.items()):
    axes[1].text(val+0.2, i, f'{val:.1f}', va='center', fontweight='bold', fontsize=10)
axes[1].set_title('Avg Sales by Ad Platform')
axes[1].set_xlabel('Avg Sales')
axes[1].grid(True, axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/sales_plot4_region_platform.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 4 saved: Region & Platform")

# ─────────────────────────────────────────────────────────────
# STEP 6: Feature Engineering & Encoding
# ─────────────────────────────────────────────────────────────
df_ml = df.copy()
le    = LabelEncoder()
cat_cols = ['Product_Category','Ad_Platform','Customer_Segment','Region','Season']
for col in cat_cols:
    df_ml[col] = le.fit_transform(df_ml[col])

# Extra engineered features
df_ml['Online_TV_ratio']   = df_ml['Online_Spend'] / (df_ml['TV_Spend'] + 1)
df_ml['Social_ratio']      = df_ml['Social_Media_Spend'] / (df_ml['Total_Ad_Spend'] + 1)
df_ml['Price_Discount']    = df_ml['Price'] * (1 - df_ml['Discount_Pct']/100)

feature_cols = ['Product_Category','Ad_Platform','Customer_Segment','Region','Season',
                'Year','Month','TV_Spend','Social_Media_Spend','Newspaper_Spend',
                'Online_Spend','Radio_Spend','Total_Ad_Spend','Discount_Pct',
                'Price','Competitor_Ratio','Online_TV_ratio','Social_ratio','Price_Discount']

X = df_ml[feature_cols]
y = df_ml['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n✂️  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print(f"📌 Features: {len(feature_cols)}")

# ─────────────────────────────────────────────────────────────
# STEP 7: Train Multiple Models
# ─────────────────────────────────────────────────────────────
models = {
    'Linear Regression'   : LinearRegression(),
    'Ridge Regression'    : Ridge(alpha=1.0),
    'Lasso Regression'    : Lasso(alpha=0.5),
    'Decision Tree'       : DecisionTreeRegressor(max_depth=8, random_state=42),
    'Random Forest'       : RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
    'Gradient Boosting'   : GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, random_state=42),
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
    results[name] = {'model': model, 'y_pred': y_pred, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
    print(f"\n🤖 {name}")
    print(f"   R²: {r2:.4f}  |  MAE: {mae:.2f}  |  RMSE: {rmse:.2f}")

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
short  = ['LR','Ridge','Lasso','DT','RF','GB']
bar_colors = ['#E74C3C' if n==best_name else '#3498DB' for n in names]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('📊 Model Comparison – Sales Prediction', fontsize=14, fontweight='bold')

for ax, vals, title, ylabel in [
    (axes[0], r2s,   'R² Score (Higher=Better)', 'R²'),
    (axes[1], maes,  'MAE (Lower=Better)',        'MAE'),
    (axes[2], rmses, 'RMSE (Lower=Better)',        'RMSE')]:
    bars = ax.bar(short, vals, color=bar_colors, edgecolor='black')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(vals)*0.01,
                f'{v:.2f}', ha='center', fontsize=9, fontweight='bold')
    ax.set_title(title); ax.set_ylabel(ylabel)
    ax.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/sales_plot5_models.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Plot 5 saved: Model Comparison")

# ─────────────────────────────────────────────────────────────
# STEP 9: PLOT 6 – Actual vs Predicted + Residuals
# ─────────────────────────────────────────────────────────────
best_pred = results[best_name]['y_pred']
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f'🎯 {best_name} – Actual vs Predicted Sales', fontsize=13, fontweight='bold')

axes[0].scatter(y_test, best_pred, alpha=0.4, color='#3498DB', s=20)
mn, mx = min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())
axes[0].plot([mn, mx],[mn, mx],'r--', linewidth=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Sales'); axes[0].set_ylabel('Predicted Sales')
axes[0].set_title('Actual vs Predicted')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

residuals = y_test.values - best_pred
axes[1].hist(residuals, bins=40, color='#E74C3C', edgecolor='white', alpha=0.8)
axes[1].axvline(0, color='black', linestyle='--', linewidth=2)
axes[1].set_title('Residual Distribution')
axes[1].set_xlabel('Residual'); axes[1].set_ylabel('Count')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/sales_plot6_actual_pred.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 6 saved: Actual vs Predicted")

# ─────────────────────────────────────────────────────────────
# STEP 10: PLOT 7 – Feature Importance (Random Forest)
# ─────────────────────────────────────────────────────────────
rf = results['Random Forest']['model']
feat_imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
colors_fi = ['#E74C3C' if v >= feat_imp.nlargest(3).min() else '#3498DB' for v in feat_imp]
feat_imp.plot(kind='barh', ax=ax, color=colors_fi, edgecolor='white')
ax.set_title('🔍 Feature Importance – Random Forest', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/sales_plot7_feature_imp.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 7 saved: Feature Importance")

# ─────────────────────────────────────────────────────────────
# STEP 11: PLOT 8 – Monthly Sales Trend (2020-2023)
# ─────────────────────────────────────────────────────────────
monthly = df.groupby(['Year','Month'])['Sales'].mean().reset_index()
monthly['Date'] = pd.to_datetime(monthly[['Year','Month']].assign(Day=1))
monthly = monthly.sort_values('Date')

fig, ax = plt.subplots(figsize=(14, 5))
for yr, color in zip([2020,2021,2022,2023], ['#E74C3C','#3498DB','#2ECC71','#9B59B6']):
    data = monthly[monthly['Year']==yr]
    ax.plot(data['Month'], data['Sales'], marker='o', linewidth=2,
            color=color, label=str(yr), markersize=5)
ax.set_title('📅 Monthly Average Sales Trend (2020–2023)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Avg Sales')
ax.set_xticks(range(1,13))
ax.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun',
                    'Jul','Aug','Sep','Oct','Nov','Dec'])
ax.legend(title='Year', fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/sales_plot8_monthly_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 8 saved: Monthly Trend")

# ─────────────────────────────────────────────────────────────
# STEP 12: Predict Future Sales
# ─────────────────────────────────────────────────────────────
best_model = results[best_name]['model']

print("\n" + "─" * 62)
print("  🔮 PREDICT FUTURE SALES FOR NEW CAMPAIGNS")
print("─" * 62)

# [Product, Platform, Segment, Region, Season, Year, Month,
#  TV, Social, News, Online, Radio, Total, Discount, Price, Comp_Ratio,
#  Online_TV_ratio, Social_ratio, Price_Discount]
campaigns = {
    'Electronics – Online Heavy (Winter)' : [0, 3, 0, 4, 3, 2024, 12, 50, 180, 20, 220, 10, 480, 15, 250, 1.0, 220/51, 180/481, 250*0.85],
    'Clothing – TV Heavy (Summer)'         : [1, 4, 1, 0, 2, 2024,  6, 280,  80, 30,  60, 20, 470, 20, 150, 0.9,  60/281,  80/471, 150*0.80],
    'Food – Social Media (Autumn)'         : [2, 2, 2, 2, 0, 2024,  9,  20, 190, 10,  90, 15, 325, 10, 80,  1.1,  90/21, 190/326,  80*0.90],
}

for label, vals in campaigns.items():
    arr = scaler.transform([vals])
    pred = best_model.predict(arr)[0]
    print(f"\n  🛍️  {label}")
    print(f"      Predicted Sales → {pred:.1f} units")

# ─────────────────────────────────────────────────────────────
# STEP 13: Final Summary
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  📊 FINAL SUMMARY")
print("=" * 62)
print(f"  Dataset       : {n} records, {len(feature_cols)} features")
print(f"  Best Model    : {best_name}")
print(f"  R² Score      : {results[best_name]['R2']:.4f}")
print(f"  MAE           : {results[best_name]['MAE']:.2f} units")
print(f"  RMSE          : {results[best_name]['RMSE']:.2f} units")
top3 = pd.Series(rf.feature_importances_, index=feature_cols).nlargest(3)
print(f"  Top Features  : {', '.join(top3.index.tolist())}")
print("=" * 62)
print("\n🎉 ALL 5 TASKS COMPLETE — AICTE OASIS INFOBYTE INTERNSHIP!\n")