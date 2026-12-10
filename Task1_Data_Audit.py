import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.cluster import KMeans
rows = [
    ("Card charged twice for monthly plan", "Billing"),
    ("Need copy of last invoice for tax", "billing"),
    ("Subscription price increased", "BILLING"),
    ("Refund not received after cancel", "Billing"),
    ("Wrong tax rate on my receipt", "billing"),
    ("Payment failed with valid card", "Billing"),
    ("Update billing email address", "BILLING"),
    ("Charged for pro still on basic", "Billing"),
    ("Disputing late payment fee", "billing"),
    ("Switch to yearly billing cycle", "Billing"),
    ("Promo code failed at checkout", "BILLING"),
    ("Bank transfer not in balance", "Billing"),
    ("Duplicate charge on statement", "Billing"),
    ("Download last year invoices", "billing"),
    ("App crashes opening csv export", "Technical"),
    ("Api returning 502 gateway error", "technical"),
    ("Charts not loading on firefox", "TECHNICAL"),
    ("Webhooks delayed by ten mins", "Technical"),
    ("Excel export times out", "technical"),
    ("Search ignores date filter", "TECHNICAL"),
    ("Mobile app freezes on upload", "Technical"),
    ("Sso login throws 500 error", "technical"),
    ("Scheduled reports not arriving", "TECHNICAL"),
    ("Slow loading when using tags", "Technical"),
    ("Dark mode resets on refresh", "technical"),
    ("Workflow fails with symbols", "TECHNICAL"),
    ("Sync job stuck on pending", "Technical"),
    ("Pdf preview shows blank page", "technical"),
    ("Forgot password reset link", "Account"),
    ("Change primary profile email", "account"),
    ("Locked out after failed logins", "ACCOUNT"),
    ("Remove old team member", "Account"),
    ("Two factor code not working", "account"),
    ("Delete account and my data", "ACCOUNT"),
    ("Teammate never got invite", "Account"),
    ("Cannot update display name", "account"),
    ("Permissions reset to viewer", "ACCOUNT"),
    ("Transfer workspace ownership", "Account"),
    ("Card charged twice for monthly plan", "billing"),
    ("App crashes opening csv export", "TECHNICAL"),
    ("Api returning 502 gateway error", "Technical"),
    ("Forgot password reset link", "account"),
    ("Locked out after failed logins", "Account"),
    (None, "Billing"),
    ("Search ignores date filter", None),
    (None, "Account"),
]
df = pd.DataFrame(rows, columns=["text", "category"])
df.to_csv("tickets_raw.csv", index=False)
clean = df.dropna().copy()
clean["text"] = clean["text"].str.strip().str.capitalize()
clean["category"] = clean["category"].str.strip().str.title()
clean = clean.drop_duplicates().reset_index(drop=True)
clean.to_csv("tickets_clean.csv", index=False)
X_tr, X_te, y_tr, y_te = train_test_split(
    clean["text"], clean["category"], test_size=0.2, random_state=42, stratify=clean["category"]
)
base_pred = [y_tr.mode()[0]] * len(y_te)
base_acc = accuracy_score(y_te, base_pred)
vec = TfidfVectorizer(stop_words="english")
clf = LogisticRegression().fit(vec.fit_transform(X_tr), y_tr)
pred = clf.predict(vec.transform(X_te))
model_acc = accuracy_score(y_te, pred)
model_f1 = f1_score(y_te, pred, average="macro")
print(f"Rows {len(df)} -> {len(clean)} after cleaning")
print(f"Baseline accuracy {base_acc:.2f} | Model accuracy {model_acc:.2f}, F1 {model_f1:.2f}")