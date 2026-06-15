# ============================================================
# TASK 4 - EMAIL SPAM DETECTION WITH MACHINE LEARNING
# AICTE OASIS INFOBYTE Data Science Internship
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter
import re
import string

# NLP & ML
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, ConfusionMatrixDisplay,
                              roc_curve, auc, classification_report)
import warnings
warnings.filterwarnings('ignore')

print("=" * 62)
print("   EMAIL SPAM DETECTION WITH ML - TASK 4")
print("   AICTE OASIS INFOBYTE DATA SCIENCE INTERNSHIP")
print("=" * 62)

# ─────────────────────────────────────────────────────────────
# STEP 1: Create Realistic Email Dataset
# ─────────────────────────────────────────────────────────────
np.random.seed(42)

spam_templates = [
    "Congratulations! You've won a ${} prize. Click here to claim now! Limited time offer!",
    "FREE money! Earn ${} per day working from home. No experience needed. Call now!",
    "URGENT: Your account will be suspended. Verify now at http://fake-bank.com immediately!",
    "You have been selected for a special offer. Get {} items FREE. Act now before it expires!",
    "Make money fast! {} people already earning ${}k per month. Join today risk free!",
    "WINNER! Our sweepstakes has selected you. Claim your {} reward. Reply YES to confirm.",
    "Get Viagra, Cialis and more at 90% discount! No prescription needed. Order now online!",
    "Nigerian prince needs your help to transfer ${}million. You will receive 30% commission.",
    "Your PayPal account is limited. Verify your details immediately at this link or lose access.",
    "Hot singles in your area want to meet you tonight. Click here for free access now!",
    "Lose {} lbs in {} days with this miracle pill doctors hate! 100% guaranteed results!",
    "CHEAP software! Microsoft Office, Adobe Suite all for ${}. Download instantly today!",
    "Investment opportunity! Bitcoin {} returns guaranteed. Invest now and double your money!",
    "You owe ${}. Final notice before legal action. Call 1-800-SCAM-NOW to resolve immediately.",
    "Exclusive deal for you only! Buy {} get {} free. Discount expires in 24 hours. Order now!",
]

ham_templates = [
    "Hi {}, the team meeting is scheduled for {} at {}. Please confirm your attendance.",
    "Dear {}, please find attached the {} report for your review and comments by {}.",
    "Hey! Are you free this {} for lunch? There's a new restaurant near the office we should try.",
    "Reminder: Your doctor appointment is on {} at {}. Please bring your insurance card.",
    "Hi, just wanted to follow up on the {} project. Can we connect tomorrow to discuss progress?",
    "The quarterly results are in. Revenue grew by {}% this quarter. Full report attached.",
    "Your order #{} has been shipped and will arrive by {}. Track it at our website.",
    "Happy Birthday {}! Hope you have a wonderful day with your family and friends.",
    "Team update: The sprint review is on {}. Please prepare your {} demos for the session.",
    "Hi {}, thanks for joining our webinar. Here are the key takeaways from today's session.",
    "Your monthly bank statement for {} is ready. Log in to view your transactions online.",
    "Reminder: Please submit your timesheet for this week by {} end of day. Thank you.",
    "The library book '{}' is due on {}. Please return or renew it to avoid any late fees.",
    "Just checking in - how are you doing? Let's catch up over coffee sometime this week!",
    "Your flight {} on {} has been confirmed. Check-in opens 24 hours before departure.",
]

names    = ['John','Sarah','Mike','Emma','David','Lisa','James','Anna']
months   = ['Monday','Tuesday','Wednesday','Thursday','Friday']
times    = ['9:00 AM','10:00 AM','2:00 PM','3:30 PM','4:00 PM']
projects = ['Q3','Marketing','Development','Sales','Finance','Product']

emails, labels = [], []

for _ in range(2000):   # 2000 emails total
    if np.random.random() < 0.40:   # 40% spam
        t = np.random.choice(spam_templates)
        nums = [str(np.random.randint(100,9999)) for _ in range(5)]
        try:    text = t.format(*nums)
        except: text = t.replace('{}', str(np.random.randint(10,999)))
        emails.append(text); labels.append('spam')
    else:                            # 60% ham
        t = np.random.choice(ham_templates)
        fills = [np.random.choice(names), np.random.choice(months),
                 np.random.choice(times),  np.random.choice(projects),
                 str(np.random.randint(1,99)), 'report', 'meeting']
        try:    text = t.format(*fills)
        except: text = t.replace('{}', np.random.choice(names))
        emails.append(text); labels.append('ham')

df = pd.DataFrame({'email': emails, 'label': labels})
df['label_num'] = (df['label'] == 'spam').astype(int)

print(f"\n📊 Dataset Shape  : {df.shape}")
print(f"\n📧 Label Distribution:")
print(df['label'].value_counts())
print(f"\n🔍 Sample Emails:")
print(df[['label','email']].sample(4).to_string(index=False))

# ─────────────────────────────────────────────────────────────
# STEP 2: Text Preprocessing
# ─────────────────────────────────────────────────────────────
def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', 'url', text)
    text = re.sub(r'\$[\d,]+', 'money', text)
    text = re.sub(r'\d+', 'num', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_email'] = df['email'].apply(preprocess)
df['char_count']  = df['email'].apply(len)
df['word_count']  = df['email'].apply(lambda x: len(x.split()))
df['has_url']     = df['email'].apply(lambda x: int(bool(re.search(r'http|www', x, re.I))))
df['has_money']   = df['email'].apply(lambda x: int(bool(re.search(r'\$|\bfree\b|\bmoney\b', x, re.I))))
df['exclaim']     = df['email'].apply(lambda x: x.count('!'))
df['upper_ratio'] = df['email'].apply(lambda x: sum(1 for c in x if c.isupper()) / max(len(x),1))

print(f"\n✅ Preprocessing done. Sample clean text:")
print(df[['label','clean_email']].sample(3).to_string(index=False))

# ─────────────────────────────────────────────────────────────
# STEP 3: PLOT 1 – Spam vs Ham Distribution
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('📧 Email Spam vs Ham – Exploratory Analysis', fontsize=14, fontweight='bold')

# Pie chart
counts = df['label'].value_counts()
axes[0].pie(counts, labels=['Ham (Legit)','Spam'], autopct='%1.1f%%',
            colors=['#2ECC71','#E74C3C'], startangle=90,
            wedgeprops=dict(edgecolor='white', linewidth=2))
axes[0].set_title('Dataset Composition')

# Word count distribution
for label, color in [('ham','#2ECC71'),('spam','#E74C3C')]:
    data = df[df['label']==label]['word_count']
    axes[1].hist(data, bins=25, color=color, alpha=0.6, label=label.upper(), edgecolor='white')
axes[1].set_title('Word Count Distribution')
axes[1].set_xlabel('Word Count')
axes[1].set_ylabel('Frequency')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Exclamation marks
spam_ex = df[df['label']=='spam']['exclaim']
ham_ex  = df[df['label']=='ham']['exclaim']
axes[2].boxplot([ham_ex, spam_ex], labels=['Ham','Spam'],
                patch_artist=True,
                boxprops=dict(facecolor='#3498DB', alpha=0.6))
axes[2].set_title('Exclamation Marks (!)')
axes[2].set_ylabel('Count of "!"')
axes[2].grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/spam_plot1_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Plot 1 saved: EDA")

# ─────────────────────────────────────────────────────────────
# STEP 4: PLOT 2 – Feature Comparison Spam vs Ham
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle('🔍 Feature Analysis: Spam vs Ham', fontsize=14, fontweight='bold')

features = [('char_count','Character Count'),('word_count','Word Count'),
            ('upper_ratio','Uppercase Ratio'),('has_money','Contains Money Words')]
for ax, (feat, title) in zip(axes.flatten(), features):
    spam_vals = df[df['label']=='spam'][feat]
    ham_vals  = df[df['label']=='ham'][feat]
    ax.hist(ham_vals,  bins=20, color='#2ECC71', alpha=0.6, label='Ham',  edgecolor='white')
    ax.hist(spam_vals, bins=20, color='#E74C3C', alpha=0.6, label='Spam', edgecolor='white')
    ax.set_title(title); ax.set_ylabel('Count')
    ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/spam_plot2_features.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 2 saved: Feature Analysis")

# ─────────────────────────────────────────────────────────────
# STEP 5: TF-IDF Vectorization
# ─────────────────────────────────────────────────────────────
X = df['clean_email']
y = df['label_num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2),
                        stop_words='english', sublinear_tf=True)
X_train_tf = tfidf.fit_transform(X_train)
X_test_tf  = tfidf.transform(X_test)

print(f"\n✂️  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print(f"📌 TF-IDF features: {X_train_tf.shape[1]}")

# ─────────────────────────────────────────────────────────────
# STEP 6: Train Multiple Models
# ─────────────────────────────────────────────────────────────
models = {
    'Naive Bayes (Multinomial)': MultinomialNB(),
    'Naive Bayes (Bernoulli)'  : BernoulliNB(),
    'Logistic Regression'      : LogisticRegression(max_iter=1000, random_state=42),
    'Linear SVM'               : LinearSVC(random_state=42, max_iter=2000),
    'Random Forest'            : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}

results = {}
print("\n" + "─" * 62)
print("  MODEL TRAINING & EVALUATION")
print("─" * 62)

for name, model in models.items():
    model.fit(X_train_tf, y_train)
    y_pred = model.predict(X_test_tf)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    results[name] = {'model': model, 'y_pred': y_pred,
                     'Accuracy': acc, 'Precision': prec,
                     'Recall': rec, 'F1': f1}
    print(f"\n🤖 {name}")
    print(f"   Accuracy: {acc*100:.2f}%  |  Precision: {prec*100:.2f}%  "
          f"|  Recall: {rec*100:.2f}%  |  F1: {f1*100:.2f}%")

best_name = max(results, key=lambda k: results[k]['F1'])
print("\n" + "─" * 62)
print(f"🏆 Best Model: {best_name}  (F1 = {results[best_name]['F1']:.4f})")
print("─" * 62)

# ─────────────────────────────────────────────────────────────
# STEP 7: PLOT 3 – Model Comparison Bar Chart
# ─────────────────────────────────────────────────────────────
metrics   = ['Accuracy','Precision','Recall','F1']
mod_names = list(results.keys())
short     = ['NB-M','NB-B','LR','SVM','RF']

x     = np.arange(len(mod_names))
width = 0.2
colors_m = ['#3498DB','#E74C3C','#2ECC71','#9B59B6']

fig, ax = plt.subplots(figsize=(14, 6))
for i, (metric, color) in enumerate(zip(metrics, colors_m)):
    vals = [results[n][metric]*100 for n in mod_names]
    bars = ax.bar(x + i*width, vals, width, label=metric, color=color, edgecolor='white', alpha=0.85)

ax.set_title('📊 Model Performance Comparison – Spam Detection', fontsize=13, fontweight='bold')
ax.set_ylabel('Score (%)')
ax.set_xticks(x + width*1.5)
ax.set_xticklabels(short, fontsize=11)
ax.set_ylim(70, 105)
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/spam_plot3_model_compare.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Plot 3 saved: Model Comparison")

# ─────────────────────────────────────────────────────────────
# STEP 8: PLOT 4 – Confusion Matrix (Best Model)
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(f'🎯 {best_name} – Detailed Evaluation', fontsize=13, fontweight='bold')

cm = confusion_matrix(y_test, results[best_name]['y_pred'])
disp = ConfusionMatrixDisplay(cm, display_labels=['Ham','Spam'])
disp.plot(ax=axes[0], colorbar=False, cmap='Blues')
axes[0].set_title('Confusion Matrix')

# ROC Curve (only for models with predict_proba)
best_model = results[best_name]['model']
if hasattr(best_model, 'predict_proba'):
    y_prob = best_model.predict_proba(X_test_tf)[:,1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, color='#E74C3C', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
    axes[1].plot([0,1],[0,1],'k--', lw=1.5)
    axes[1].set_xlabel('False Positive Rate'); axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
else:
    # Decision scores for SVM/LinearSVC
    y_score = best_model.decision_function(X_test_tf)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, color='#E74C3C', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
    axes[1].plot([0,1],[0,1],'k--', lw=1.5)
    axes[1].set_xlabel('False Positive Rate'); axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/spam_plot4_conf_roc.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 4 saved: Confusion Matrix + ROC")

# ─────────────────────────────────────────────────────────────
# STEP 9: PLOT 5 – Top Spam vs Ham Words
# ─────────────────────────────────────────────────────────────
spam_text = ' '.join(df[df['label']=='spam']['clean_email'])
ham_text  = ' '.join(df[df['label']=='ham']['clean_email'])
stopwords = {'the','a','an','is','in','it','of','to','and','for',
             'you','your','this','that','are','be','at','on','or',
             'our','we','us','have','has','with','will','can','do',
             'not','but','by','from','as','its','all','was','he','she'}

def top_words(text, n=15):
    words = [w for w in text.split() if w not in stopwords and len(w) > 2]
    return Counter(words).most_common(n)

spam_words = top_words(spam_text)
ham_words  = top_words(ham_text)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('🔤 Most Frequent Words: Spam vs Ham', fontsize=14, fontweight='bold')

for ax, words, color, title in [
    (axes[0], spam_words, '#E74C3C', '🚫 Spam Emails'),
    (axes[1], ham_words,  '#2ECC71', '✅ Ham (Legit) Emails')]:
    wds, cnts = zip(*words)
    bars = ax.barh(list(wds)[::-1], list(cnts)[::-1], color=color, edgecolor='white', alpha=0.85)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Frequency')
    ax.grid(True, axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/spam_plot5_topwords.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 5 saved: Top Words")

# ─────────────────────────────────────────────────────────────
# STEP 10: Live Spam Detector Function
# ─────────────────────────────────────────────────────────────
best_model_obj = results[best_name]['model']

def detect_spam(email_text):
    cleaned  = preprocess(email_text)
    vectored = tfidf.transform([cleaned])
    pred     = best_model_obj.predict(vectored)[0]
    label    = "🚫 SPAM" if pred == 1 else "✅ HAM (Legit)"
    if hasattr(best_model_obj, 'predict_proba'):
        prob = best_model_obj.predict_proba(vectored)[0]
        conf = max(prob) * 100
    else:
        score = best_model_obj.decision_function(vectored)[0]
        conf  = min(99.9, abs(score) * 10 + 70)
    return label, conf

test_emails = [
    "Congratulations! You have won $10,000 prize. Click here now to claim FREE money!",
    "Hi Sarah, the team meeting is on Monday at 10 AM. Please confirm your attendance.",
    "URGENT! Your bank account is suspended. Verify immediately at http://fake.com or lose access!",
    "Your order has been shipped and will arrive by Friday. Thank you for shopping with us.",
    "Make money fast! 500 people already earning $5000 per month. Join today FREE no risk!",
]

print("\n" + "─" * 62)
print("  🔮 LIVE SPAM DETECTION TEST")
print("─" * 62)
for email in test_emails:
    label, conf = detect_spam(email)
    print(f"\n  Email : {email[:60]}...")
    print(f"  Result: {label}  (Confidence: {conf:.1f}%)")

# ─────────────────────────────────────────────────────────────
# STEP 11: Summary
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  📊 FINAL SUMMARY")
print("=" * 62)
print(f"  Dataset     : {len(df)} emails "
      f"({df['label'].value_counts()['spam']} spam, {df['label'].value_counts()['ham']} ham)")
print(f"  Vectorizer  : TF-IDF (5000 features, bigrams)")
print(f"  Best Model  : {best_name}")
print(f"  Accuracy    : {results[best_name]['Accuracy']*100:.2f}%")
print(f"  Precision   : {results[best_name]['Precision']*100:.2f}%")
print(f"  Recall      : {results[best_name]['Recall']*100:.2f}%")
print(f"  F1 Score    : {results[best_name]['F1']*100:.2f}%")
print("=" * 62)
print("\n✅ ALL TASKS COMPLETE!\n")