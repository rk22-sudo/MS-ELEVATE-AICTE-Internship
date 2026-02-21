# ===============================================
# AI-Based Patient Record Linkage System
# ===============================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher
import joblib
import random
from datetime import datetime

# ===============================================
# Utility Functions
# ===============================================

def string_similarity(a, b):
    """Compute similarity between two strings"""
    return SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio()

def date_similarity(d1, d2):
    """Compare date similarity"""
    try:
        d1 = datetime.strptime(d1, "%Y-%m-%d")
        d2 = datetime.strptime(d2, "%Y-%m-%d")
        return 1 if d1 == d2 else 0
    except:
        return 0

# ===============================================
# Simulated Patient Data Generator
# ===============================================

def generate_patient_data(num_records, hospital_name):
    first_names = ["Rahul", "Amit", "Priya", "Sneha", "Arjun"]
    last_names = ["Sharma", "Kumar", "Singh", "Reddy", "Patel"]
    cities = ["Delhi", "Mumbai", "Chennai", "Kolkata"]

    data = []
    for i in range(num_records):
        fn = random.choice(first_names)
        ln = random.choice(last_names)
        dob = f"{random.randint(1970, 2000)}-{random.randint(1,12):02d}-{random.randint(1,28):02d}"
        city = random.choice(cities)
        
        data.append({
            "hospital": hospital_name,
            "first_name": fn,
            "last_name": ln,
            "dob": dob,
            "city": city,
            "patient_id": f"{hospital_name}_{i}"
        })
    
    return pd.DataFrame(data)

# ===============================================
# Generate Two Hospital Datasets
# ===============================================

hospital_A = generate_patient_data(200, "HOSP_A")
hospital_B = generate_patient_data(200, "HOSP_B")

# Introduce some overlapping patients intentionally
hospital_B.iloc[0:20] = hospital_A.iloc[0:20].copy()

# ===============================================
# Create Training Pairs
# ===============================================

def create_training_pairs(df1, df2):
    pairs = []
    
    for idx1, row1 in df1.iterrows():
        for idx2, row2 in df2.iterrows():
            
            features = {
                "fname_sim": string_similarity(row1["first_name"], row2["first_name"]),
                "lname_sim": string_similarity(row1["last_name"], row2["last_name"]),
                "dob_sim": date_similarity(row1["dob"], row2["dob"]),
                "city_sim": string_similarity(row1["city"], row2["city"]),
            }
            
            # Label = 1 if same simulated person
            label = 1 if row1["patient_id"].split("_")[1] == row2["patient_id"].split("_")[1] else 0
            
            features["label"] = label
            pairs.append(features)
    
    return pd.DataFrame(pairs)

print("Generating training pairs...")
dataset = create_training_pairs(hospital_A, hospital_B)

# ===============================================
# Prepare Data
# ===============================================

X = dataset.drop("label", axis=1)
y = dataset["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================================
# ML Pipeline
# ===============================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    ))
])

# ===============================================
# Train Model
# ===============================================

print("Training model...")
pipeline.fit(X_train, y_train)

# ===============================================
# Evaluate Model
# ===============================================

print("\nEvaluating model...\n")
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# ===============================================
# Save Model
# ===============================================

joblib.dump(pipeline, "patient_record_linkage_model.pkl")
print("\nModel saved successfully.")

# ===============================================
# Predict Function (For Deployment)
# ===============================================

def predict_match(record1, record2, model):
    features = pd.DataFrame([{
        "fname_sim": string_similarity(record1["first_name"], record2["first_name"]),
        "lname_sim": string_similarity(record1["last_name"], record2["last_name"]),
        "dob_sim": date_similarity(record1["dob"], record2["dob"]),
        "city_sim": string_similarity(record1["city"], record2["city"])
    }])
    
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]
    
    return prediction, probability

# ===============================================
# Example Prediction
# ===============================================

sample1 = hospital_A.iloc[5].to_dict()
sample2 = hospital_B.iloc[5].to_dict()

prediction, prob = predict_match(sample1, sample2, pipeline)

print("\nSample Prediction:")
print("Match:", prediction)
print("Confidence:", round(prob, 3))