import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.stats import zscore
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
# Simulate patient data (replace with real data if available)
num_patients = 500
data = {
    'Age': np.random.randint(30, 80, num_patients),
    'LengthOfStay': np.random.randint(1, 14, num_patients),
    'NumComorbidities': np.random.randint(0, 5, num_patients),
    'PriorHospitalizations': np.random.randint(0, 3, num_patients),
    'TreatmentCost': np.random.randint(1000, 10000, num_patients),
    'Readmitted': np.random.randint(0, 2, num_patients) # 0: No, 1: Yes
}
df = pd.DataFrame(data)
# --- 2. Data Preprocessing ---
# Standardize numerical features
numerical_cols = ['Age', 'LengthOfStay', 'NumComorbidities', 'PriorHospitalizations', 'TreatmentCost']
df[numerical_cols] = df[numerical_cols].apply(zscore)
# --- 3. Latent Variable Analysis (PCA) ---
pca = PCA(n_components=2) # Reduce to 2 latent variables for simplicity
latent_vars = pca.fit_transform(df[numerical_cols])
df['LatentVar1'] = latent_vars[:, 0]
df['LatentVar2'] = latent_vars[:, 1]
# --- 4. Predictive Modeling ---
X = df[['LatentVar1', 'LatentVar2']]
y = df['Readmitted']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
# --- 5. Model Evaluation ---
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
print(f"Model Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")
# --- 6. Visualization ---
plt.figure(figsize=(8, 6))
plt.scatter(df['LatentVar1'], df['LatentVar2'], c=df['Readmitted'], cmap='viridis')
plt.xlabel('Latent Variable 1')
plt.ylabel('Latent Variable 2')
plt.title('Patient Clusters based on Readmission')
plt.colorbar(label='Readmitted (0: No, 1: Yes)')
plt.savefig('patient_clusters.png')
print("Plot saved to patient_clusters.png")
plt.figure(figsize=(8,6))
plt.scatter(df['LengthOfStay'], df['Readmitted'], c=df['Readmitted'], cmap='viridis')
plt.xlabel('Length of Stay')
plt.ylabel('Readmitted')
plt.title('Length of Stay vs. Readmission')
plt.colorbar(label='Readmitted (0: No, 1: Yes)')
plt.savefig('length_of_stay_vs_readmission.png')
print("Plot saved to length_of_stay_vs_readmission.png")