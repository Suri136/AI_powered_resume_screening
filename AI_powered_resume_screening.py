import streamlit as st
import pandas as pd
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import re
import smtplib
import time
from email.mime.text import MIMEText
import pdfplumber


"""Load the dataset"""
df = pd.read_csv("AI_Resume_Screening.csv")
print(df.head())

"""read only column names of the given dataset"""
row_data = df.loc[0:50,"Recruiter Decision"]
print(row_data)

""" print 0th row to 5th row (that means total of 6 rows) for the imdb_score """
df_column_names = df["Recruiter Decision"]
print(df_column_names)

"""print the unique data"""
finding_unique_categorical = df["Recruiter Decision"].unique()
print(finding_unique_categorical)

"""print the nunique data"""
finding_nunique_categorical = df["Recruiter Decision"].nunique()
print(finding_nunique_categorical)

"""print the category_value_count data"""
finding_unique_categorical_count = df["Recruiter Decision"].count()
print(finding_unique_categorical_count)


"""Preprocessing"""

"""Define features (X) and target (y)"""
X = df[['Skills',
        'Experience (Years)',
        'Education',  # already encoded into levels
        'Certifications',
        'Projects Count',
        'AI Score (0-100)',
        'Salary Expectation ($)']]

y = df['Recruiter Decision']

cols = ['Skills','Experience (Years)','Education','Certifications',
        'Projects Count','AI Score (0-100)','Salary Expectation ($)']

print("Missing values BEFORE filling:")
print(df[cols].isnull().sum())

"""Fill missing values — use 0 for numeric, 'Unknown' for text"""
df[cols] = df[cols].fillna({
    'Skills': 'Unknown',
    'Experience (Years)': 0,
    'Education': 'Unknown',
    'Certifications': 'Unknown',
    'Projects Count': 0,
    'AI Score (0-100)': 0,
    'Salary Expectation ($)': 0
})

print("\nMissing values AFTER filling:")
print(df[cols].isnull().sum())

print("\nSample rows after filling:")
print(df[cols].head())


"""Identify categorical and numeric columns"""
cat_cols = ['Skills', 'Certifications', 'Education']
num_cols = ['Experience (Years)', 'Projects Count', 'AI Score (0-100)', 'Salary Expectation ($)']

"""Preprocessing: OneHotEncoder for categorical, passthrough for numeric"""
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
        ('num', 'passthrough', num_cols)
    ]
)
"""Fit your preprocessor first"""
preprocessor.fit(X)

"""Get all encoded feature names"""
ohe_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(cat_cols)
all_feature_names = list(ohe_feature_names) + num_cols

"""Print the first 10"""
print("First 10 encoded feature names:")
print(all_feature_names[:10])


"""Build pipeline with RandomForest"""

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=200,        # number of trees
        max_depth=8,             # limit tree depth
        min_samples_split=10,    # require more samples to split
        min_samples_leaf=5,      # require more samples per leaf
        max_features='sqrt',     # fewer features per split
        random_state=42
    ))
])

"""Train/test split"""
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

"""Fit model"""
model.fit(X_train, y_train)

"""Evaluate"""
accuracy = model.score(X_test, y_test)
print(f"Model Accuracy: {accuracy:.1%}")

scores = cross_val_score(model, X, y, cv=5)
print("Cross-validation accuracy:", scores.mean())



"""Get feature names after one-hot encoding"""
ohe_feature_names = model.named_steps['preprocessor'].transformers_[0][1].get_feature_names_out(cat_cols)
all_feature_names = np.concatenate([ohe_feature_names, num_cols])

"""Get feature importances from RandomForest"""
importances = model.named_steps['classifier'].feature_importances_

"""Sort by importance"""
indices = np.argsort(importances)[::-1]

"""Select top 10"""
top_n = 10
top_indices = indices[:top_n]

"""Plot with better readability"""
plt.figure(figsize=(10, 6))
plt.title(f"Top {top_n} Feature Importance", fontsize=18, fontweight='bold')
bars = plt.bar(range(top_n), importances[top_indices], align='center',
               color='skyblue', edgecolor='black')
plt.xticks(range(top_n),
           [all_feature_names[i] for i in top_indices],
           rotation=45, ha='right', fontsize=10)
plt.ylabel("Importance Score", fontsize=14)
plt.tight_layout()
plt.grid(axis='y', linestyle='--', alpha=0.7)

"""Add value labels on bars"""
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 0.005,
             f"{height:.2f}", ha='center', fontsize=9)

plt.show()

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
        ('num', StandardScaler(), num_cols)
    ]
)

X_processed = preprocessor.fit_transform(X)

"""Apply DBSCAN"""
dbscan = DBSCAN(eps=3, min_samples=5)  # tune eps & min_samples for your data
clusters = dbscan.fit_predict(X_processed)

"""Add cluster labels to DataFrame"""
df['Cluster'] = clusters

"""View results"""
print(df[['Skills', 'Experience (Years)', 'Education', 'Certifications', 'Cluster']].head())
print("\nCluster counts:")
print(df['Cluster'].value_counts())

for eps in [0.5, 1, 1.5, 2, 3]:
    dbscan = DBSCAN(eps=eps, min_samples=5)
    clusters = dbscan.fit_predict(X_processed)
    print(f"eps={eps} → clusters found: {len(set(clusters)) - (1 if -1 in clusters else 0)}")


X_reduced = PCA(n_components=20).fit_transform(X_processed.toarray())
dbscan = DBSCAN(eps=1.5, min_samples=5)
clusters = dbscan.fit_predict(X_reduced)

"""Reduce to 2D for visualization"""
pca = PCA(n_components=2)

"""Convert sparse matrix to dense if needed"""
X_dense = X_processed.toarray() if hasattr(X_processed, 'toarray') else X_processed

X_pca = pca.fit_transform(X_dense)

"""Plot clusters"""
plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1],
                      c=clusters, cmap='tab10', s=50, edgecolor='k')

plt.title("DBSCAN Clustering (PCA 2D Projection)", fontsize=16, fontweight='bold')
plt.xlabel("PCA Component 1", fontsize=12)
plt.ylabel("PCA Component 2", fontsize=12)
plt.colorbar(scatter, label="Cluster ID")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

"""Loop through each cluster and print a profile summary"""
for c in sorted(df['Cluster'].unique()):
    print(f"\n{'=' * 40}")
    print(f"Cluster {c} profile")
    print(f"{'=' * 40}")

    cluster_df = df[df['Cluster'] == c]

    """Show how many candidates are in this cluster"""
    print(f"Number of candidates: {len(cluster_df)}")

    """Show descriptive statistics for numeric and categorical columns"""
    print("\nSummary statistics:")
    print(cluster_df[['Skills',
                      'Experience (Years)',
                      'Certifications',
                      'Salary Expectation ($)']].describe(include='all'))

    """Show most common skills and certifications"""
    print("\nTop Skills:")
    print(cluster_df['Skills'].value_counts().head(5))

    print("\nTop Certifications:")
    print(cluster_df['Certifications'].value_counts().head(5))

dbscan = DBSCAN(eps=2, min_samples=5)
clusters = dbscan.fit_predict(X_processed)
df['Cluster'] = clusters

cluster_summary = df.groupby('Cluster').agg({
    'Experience (Years)': 'mean',
    'Salary Expectation ($)': 'mean'
})
print(cluster_summary)



"""Reduce to 2D for visualization"""
pca = PCA(n_components=2)

# Convert sparse matrix to dense if needed
X_dense = X_processed.toarray() if hasattr(X_processed, 'toarray') else X_processed

X_pca = pca.fit_transform(X_dense)

"""Plot clusters"""
plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    X_pca[:, 0], X_pca[:, 1],
    c=clusters, cmap='tab10', s=50, edgecolor='k'
)

plt.title("DBSCAN Clustering (PCA 2D Projection)", fontsize=16, fontweight='bold')
plt.xlabel("PCA Component 1", fontsize=12)
plt.ylabel("PCA Component 2", fontsize=12)
plt.colorbar(scatter, label="Cluster ID")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()



"""---------------- EMAIL CONFIG ----------------"""
EMAIL_ADDRESS = "icsurendars@gmail.com"  # Your Gmail
EMAIL_PASSWORD = "raiowhyjezxfdwdo"      # Your Gmail App Password (no spaces)

"""---------------- SUMMARY GENERATOR ----------------"""
def generate_candidate_summary(resume_text):
    skills_keywords = [
        "python", "machine learning", "deep learning", "data science",
        "AI", "analytics", "SQL", "NLP"
    ]
    found_skills = [kw for kw in skills_keywords if kw.lower() in resume_text.lower()]

    exp_match = re.search(r"(\d+)\s+years?", resume_text.lower())
    years_exp = exp_match.group(1) if exp_match else "N/A"

    edu_keywords = ["bachelor", "master", "phd", "b.tech", "m.tech", "mba"]
    found_edu = [edu for edu in edu_keywords if edu.lower() in resume_text.lower()]

    summary = f"{'Experienced' if years_exp != 'N/A' else 'Professional'} candidate"
    if years_exp != "N/A":
        summary += f" with {years_exp} years of experience"
    if found_skills:
        summary += f" in {', '.join(found_skills[:5])}"
    if found_edu:
        summary += f". Education: {', '.join(found_edu).title()}"
    summary += "."

    return summary

"""---------------- EMAIL SENDER ----------------"""
def send_email(to_email, candidate_name):
    subject = "Interview Shortlist Notification"
    body = f"""Dear {candidate_name},

Congratulations! You have been shortlisted for the next round of interviews.

We wish you all the best for the upcoming rounds.

Regards,
HR Team
"""
    msg = MIMEText(body)
    msg["From"] = EMAIL_ADDRESS
    msg["To"] = to_email
    msg["Subject"] = subject

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
        server.sendmail(EMAIL_ADDRESS, to_email, msg.as_string())
        server.quit()
        return True
    except Exception as e:
        st.error(f"Failed to send email to {to_email}: {e}")
        return False

""" ---------------- STREAMLIT APP ----------------"""
st.set_page_config(page_title="Automated Resume Screening", layout="wide")
st.title("Automated Resume Screening & Email Notification")

uploaded_files = st.file_uploader(
    "Upload Resumes (PDF)", type=["pdf"], accept_multiple_files=True, key="resume_upload"
)

"""Keywords for selection logic (replace with your ML model if needed)"""
hire_keywords = ["python", "machine learning", "data science", "deep learning", "AI", "analytics"]

if uploaded_files:
    shortlisted_candidates = []

    for file in uploaded_files:
        with pdfplumber.open(file) as pdf:
            resume_text = ""
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    resume_text += text + "\n"

        """Generate summary"""
        summary = generate_candidate_summary(resume_text)

        """ Extract email from resume"""
        emails_found = re.findall(
            r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", resume_text
        )
        candidate_email = emails_found[0] if emails_found else None

        """ Simple selection logic"""
        score = sum(1 for kw in hire_keywords if kw.lower() in resume_text.lower())
        if score >= 3 and candidate_email:
            shortlisted_candidates.append({
                "email": candidate_email,
                "name": file.name.split(".")[0],
                "summary": summary
            })

    st.subheader("Shortlisted Candidates")
    if shortlisted_candidates:
        for cand in shortlisted_candidates:
            st.markdown(f"""
            **Name:** {cand['name']}  
            **Email:** {cand['email']}  
            **Summary:** {cand['summary']}  
            """)

        if st.button("📧 Send Emails to All Shortlisted"):
            for cand in shortlisted_candidates:
                success = send_email(cand['email'], cand['name'])
                if success:
                    st.success(f"Email sent to {cand['name']} ({cand['email']})")
                time.sleep(2)  # Avoid Gmail rate limits
    else:
        st.warning("No candidates shortlisted based on the current criteria.")
else:
    st.info("Please upload one or more PDF resumes to begin.")



st.set_page_config(page_title="Unique Background", layout="wide")

page_bg = """
<style>
.stApp {
    background-image: url("https://images.unsplash.com/photo-1522202176988-66273c2fd55f");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}
.block-container {
    background: rgba(255, 255, 255, 0.7);
    backdrop-filter: blur(6px);
    border-radius: 16px;
    padding: 2rem;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

"""job skills that recruiters often look for"""

"""TensorFlow, NLP, Pytorch"""
""" Deep Learning, Machine Learning, Python, SQL"""
"""Ethical Hacking, Cybersecurity, Linux"""
"""Ethical Hacking, Linux"""




