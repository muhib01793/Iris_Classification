# ============================================================
# TASK 2 - UNEMPLOYMENT ANALYSIS WITH PYTHON
# AICTE OASIS INFOBYTE Data Science Internship
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("   UNEMPLOYMENT ANALYSIS WITH PYTHON - TASK 2")
print("   AICTE OASIS INFOBYTE DATA SCIENCE INTERNSHIP")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 1: Create Realistic Dataset (India - State wise, 2019-2021)
# ─────────────────────────────────────────────────────────────

np.random.seed(42)

states = [
    'Andhra Pradesh', 'Bihar', 'Delhi', 'Gujarat', 'Haryana',
    'Karnataka', 'Kerala', 'Madhya Pradesh', 'Maharashtra',
    'Punjab', 'Rajasthan', 'Tamil Nadu', 'Telangana',
    'Uttar Pradesh', 'West Bengal'
]

months = pd.date_range(start='2019-01-01', end='2021-12-01', freq='MS')

records = []
for state in states:
    base = np.random.uniform(4, 10)          # pre-COVID base rate
    for date in months:
        m = date.month
        yr = date.year
        # COVID spike: April–August 2020
        if yr == 2020 and 4 <= m <= 8:
            spike = np.random.uniform(15, 35)
        elif yr == 2020 and m in [3, 9]:
            spike = np.random.uniform(8, 18)
        elif yr == 2021 and m <= 6:
            spike = np.random.uniform(4, 12)
        else:
            spike = 0
        rate = base + spike + np.random.normal(0, 0.8)
        rate = max(1.5, rate)
        labour_force = np.random.randint(500_000, 5_000_000)
        employed     = int(labour_force * (1 - rate/100))
        records.append({
            'Date'             : date,
            'State'            : state,
            'Unemployment_Rate': round(rate, 2),
            'Labour_Force'     : labour_force,
            'Employed'         : employed,
            'Unemployed'       : labour_force - employed,
            'Region'           : ('North' if state in ['Delhi','Haryana','Punjab','Rajasthan','Uttar Pradesh','Bihar']
                                  else 'South' if state in ['Andhra Pradesh','Karnataka','Kerala','Tamil Nadu','Telangana']
                                  else 'West' if state in ['Gujarat','Maharashtra']
                                  else 'East'),
            'Year'             : yr,
            'Month'            : date.strftime('%b')
        })

df = pd.DataFrame(records)

print(f"\n📊 Dataset Shape  : {df.shape}")
print(f"📅 Date Range     : {df['Date'].min().date()} → {df['Date'].max().date()}")
print(f"🗺️  States         : {df['State'].nunique()}")
print(f"\n🔍 Sample Data:")
print(df.head(8).to_string(index=False))
print(f"\n📈 Basic Statistics:")
print(df[['Unemployment_Rate','Labour_Force','Employed','Unemployed']].describe().round(2).to_string())

# ─────────────────────────────────────────────────────────────
# STEP 2: Null Check & Data Types
# ─────────────────────────────────────────────────────────────
print(f"\n✅ Missing Values:\n{df.isnull().sum()}")
print(f"\n📋 Data Types:\n{df.dtypes}")

# ─────────────────────────────────────────────────────────────
# STEP 3: Aggregate – National Monthly Average
# ─────────────────────────────────────────────────────────────
monthly_nat = (df.groupby('Date')['Unemployment_Rate']
                 .mean().reset_index()
                 .rename(columns={'Unemployment_Rate':'Avg_Rate'}))

# ─────────────────────────────────────────────────────────────
# STEP 4: PLOT 1 – National Unemployment Trend
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(monthly_nat['Date'], monthly_nat['Avg_Rate'],
        color='#E74C3C', linewidth=2.5, marker='o', markersize=4)
ax.fill_between(monthly_nat['Date'], monthly_nat['Avg_Rate'],
                alpha=0.15, color='#E74C3C')

# COVID annotation
covid_start = pd.Timestamp('2020-03-01')
covid_peak  = pd.Timestamp('2020-05-01')
ax.axvspan(pd.Timestamp('2020-03-01'), pd.Timestamp('2020-09-01'),
           alpha=0.12, color='red', label='COVID-19 Period')
ax.axvline(covid_peak, color='darkred', linestyle='--', linewidth=1.5, alpha=0.7)
ax.annotate('COVID-19\nPeak', xy=(covid_peak, monthly_nat.loc[
    monthly_nat['Date']==covid_peak,'Avg_Rate'].values[0]),
    xytext=(covid_peak + pd.DateOffset(months=2), 22),
    arrowprops=dict(arrowstyle='->', color='darkred'),
    fontsize=10, color='darkred', fontweight='bold')

ax.set_title('📉 National Unemployment Rate Trend (2019–2021)\nImpact of COVID-19',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Date', fontsize=11)
ax.set_ylabel('Unemployment Rate (%)', fontsize=11)
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/plot1_national_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Plot 1 saved: National Trend")

# ─────────────────────────────────────────────────────────────
# STEP 5: PLOT 2 – State-wise Average Rate (Bar Chart)
# ─────────────────────────────────────────────────────────────
state_avg = (df.groupby('State')['Unemployment_Rate']
               .mean().sort_values(ascending=True).reset_index())

fig, ax = plt.subplots(figsize=(10, 8))
colors_bar = ['#E74C3C' if v > state_avg['Unemployment_Rate'].mean() else '#2ECC71'
              for v in state_avg['Unemployment_Rate']]
bars = ax.barh(state_avg['State'], state_avg['Unemployment_Rate'],
               color=colors_bar, edgecolor='white', linewidth=0.5)
for bar, val in zip(bars, state_avg['Unemployment_Rate']):
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}%', va='center', fontsize=9)
ax.axvline(state_avg['Unemployment_Rate'].mean(), color='navy',
           linestyle='--', linewidth=1.5, label=f'National Avg: {state_avg["Unemployment_Rate"].mean():.1f}%')
ax.set_title('🗺️  State-wise Average Unemployment Rate (2019–2021)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Avg Unemployment Rate (%)', fontsize=11)
ax.legend(fontsize=10)
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/plot2_statewise.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 2 saved: State-wise Bar Chart")

# ─────────────────────────────────────────────────────────────
# STEP 6: PLOT 3 – COVID Before vs During vs After
# ─────────────────────────────────────────────────────────────
def period(row):
    if row['Date'] < pd.Timestamp('2020-03-01'):  return 'Pre-COVID\n(2019–Feb 2020)'
    elif row['Date'] <= pd.Timestamp('2020-09-01'): return 'COVID Peak\n(Mar–Sep 2020)'
    else:                                            return 'Recovery\n(Oct 2020–2021)'

df['Period'] = df.apply(period, axis=1)
period_avg = df.groupby('Period')['Unemployment_Rate'].mean().reset_index()
order = ['Pre-COVID\n(2019–Feb 2020)', 'COVID Peak\n(Mar–Sep 2020)', 'Recovery\n(Oct 2020–2021)']
period_avg['Period'] = pd.Categorical(period_avg['Period'], categories=order, ordered=True)
period_avg = period_avg.sort_values('Period')

fig, ax = plt.subplots(figsize=(9, 6))
colors_p = ['#2ECC71', '#E74C3C', '#F39C12']
bars = ax.bar(period_avg['Period'], period_avg['Unemployment_Rate'],
              color=colors_p, edgecolor='black', width=0.5)
for bar, val in zip(bars, period_avg['Unemployment_Rate']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.1f}%', ha='center', fontweight='bold', fontsize=12)
ax.set_title('📊 Unemployment Rate: Pre-COVID vs COVID vs Recovery',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Avg Unemployment Rate (%)', fontsize=11)
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/plot3_covid_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 3 saved: COVID Comparison")

# ─────────────────────────────────────────────────────────────
# STEP 7: PLOT 4 – Heatmap: State × Month (2020 only)
# ─────────────────────────────────────────────────────────────
df2020 = df[df['Year'] == 2020].copy()
month_order = ['Jan','Feb','Mar','Apr','May','Jun',
               'Jul','Aug','Sep','Oct','Nov','Dec']
pivot = df2020.pivot_table(values='Unemployment_Rate',
                           index='State', columns='Month', aggfunc='mean')
pivot = pivot.reindex(columns=[m for m in month_order if m in pivot.columns])

fig, ax = plt.subplots(figsize=(14, 8))
sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn_r',
            linewidths=0.5, ax=ax, cbar_kws={'label': 'Unemployment Rate (%)'})
ax.set_title('🔥 Heatmap: State × Monthly Unemployment Rate (2020)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Month', fontsize=11)
ax.set_ylabel('State', fontsize=11)
plt.tight_layout()
plt.savefig('/home/claude/plot4_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 4 saved: Heatmap")

# ─────────────────────────────────────────────────────────────
# STEP 8: PLOT 5 – Region-wise Box Plot
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
region_data = [df[df['Region']==r]['Unemployment_Rate'].values
               for r in ['North','South','West','East']]
bp = ax.boxplot(region_data, labels=['North','South','West','East'],
                patch_artist=True, notch=True,
                medianprops=dict(color='black', linewidth=2))
region_colors = ['#3498DB','#2ECC71','#E74C3C','#F39C12']
for patch, color in zip(bp['boxes'], region_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_title('📦 Region-wise Unemployment Rate Distribution (2019–2021)',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Unemployment Rate (%)', fontsize=11)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/plot5_region_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 5 saved: Region Box Plot")

# ─────────────────────────────────────────────────────────────
# STEP 9: PLOT 6 – Top 5 Most Affected States (Line Plot)
# ─────────────────────────────────────────────────────────────
top5 = (df[df['Year']==2020].groupby('State')['Unemployment_Rate']
          .mean().nlargest(5).index.tolist())
df_top5 = df[df['State'].isin(top5)]
monthly_top5 = df_top5.groupby(['Date','State'])['Unemployment_Rate'].mean().reset_index()

fig, ax = plt.subplots(figsize=(13, 6))
palette = ['#E74C3C','#3498DB','#2ECC71','#9B59B6','#F39C12']
for i, state in enumerate(top5):
    data = monthly_top5[monthly_top5['State']==state]
    ax.plot(data['Date'], data['Unemployment_Rate'],
            label=state, color=palette[i], linewidth=2, marker='o', markersize=3)
ax.axvspan(pd.Timestamp('2020-03-01'), pd.Timestamp('2020-09-01'),
           alpha=0.1, color='red', label='COVID Period')
ax.set_title('📈 Top 5 Most COVID-Affected States – Unemployment Trend',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Date', fontsize=11)
ax.set_ylabel('Unemployment Rate (%)', fontsize=11)
ax.legend(fontsize=9, loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/plot6_top5_states.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 6 saved: Top 5 States Line Plot")

# ─────────────────────────────────────────────────────────────
# STEP 10: Key Insights
# ─────────────────────────────────────────────────────────────
pre  = df[df['Period']=='Pre-COVID\n(2019–Feb 2020)']['Unemployment_Rate'].mean()
peak = df[df['Period']=='COVID Peak\n(Mar–Sep 2020)']['Unemployment_Rate'].mean()
rec  = df[df['Period']=='Recovery\n(Oct 2020–2021)']['Unemployment_Rate'].mean()
worst_state = df[df['Year']==2020].groupby('State')['Unemployment_Rate'].mean().idxmax()
best_state  = df[df['Year']==2020].groupby('State')['Unemployment_Rate'].mean().idxmin()

print("\n" + "=" * 60)
print("   📊 KEY INSIGHTS")
print("=" * 60)
print(f"  Pre-COVID Avg Rate    : {pre:.2f}%")
print(f"  COVID Peak Avg Rate   : {peak:.2f}%  (+{peak-pre:.2f}% spike)")
print(f"  Recovery Avg Rate     : {rec:.2f}%")
print(f"  Worst Hit State (2020): {worst_state}")
print(f"  Best Performing State : {best_state}")
print(f"  Total Records         : {len(df)}")
print("=" * 60)
print("\n✅ ALL 6 PLOTS GENERATED SUCCESSFULLY!\n")