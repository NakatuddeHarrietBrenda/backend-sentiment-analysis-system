import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import os
from pathlib import Path
import nltk
from nltk.corpus import stopwords

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Paths
current_dir = Path(__file__).parent
dataset_path = current_dir.parent / 'Dataset' / 'feedback.csv'
model_path = current_dir / 'model.pkl'
vectorizer_path = current_dir / 'vectorizer.pkl'

def load_data(file_path):
    """Load dataset"""
    try:
        df = pd.read_csv(file_path)
        print(f"Dataset loaded: {len(df)} records")
        print(f"Columns: {df.columns.tolist()}")
        return df
    except FileNotFoundError:
        print(f"Error: Dataset file not found at {file_path}")
        return None

def preprocess_data(df):
    """Preprocess data"""
    # Remove missing values
    df = df.dropna()
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    print(f"After preprocessing: {len(df)} records")
    return df

def train_model(X_train, y_train):
    """Train Logistic Regression model"""
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model

def train_naive_bayes(X_train, y_train):
    """Train Naive Bayes model"""
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model performance"""
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"\n{model_name} Performance:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def main():
    # Load data
    df = load_data(dataset_path)
    if df is None:
        print("Cannot proceed without data. Please create feedback.csv in the Dataset folder.")
        return
    
    # Preprocess
    df = preprocess_data(df)
    
    # Prepare features and labels
    X = df['text']
    y = df['label']
    
    print(f"\nLabel distribution:\n{y.value_counts()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Vectorize text
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.8
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print(f"\nVectorizer created with {len(vectorizer.get_feature_names_out())} features")
    
    # Train Logistic Regression
    print("\n--- Training Logistic Regression ---")
    lr_model = train_model(X_train_vec, y_train)
    lr_metrics = evaluate_model(lr_model, X_test_vec, y_test, "Logistic Regression")
    
    # Train Naive Bayes
    print("\n--- Training Naive Bayes ---")
    nb_model = train_naive_bayes(X_train_vec, y_train)
    nb_metrics = evaluate_model(nb_model, X_test_vec, y_test, "Naive Bayes")
    
    # Choose best model
    best_model = lr_model if lr_metrics['f1'] >= nb_metrics['f1'] else nb_model
    best_name = "Logistic Regression" if lr_metrics['f1'] >= nb_metrics['f1'] else "Naive Bayes"
    
    print(f"\n✓ Best model: {best_name}")
    
    # Save model and vectorizer
    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    print(f"✓ Model saved to {model_path}")
    print(f"✓ Vectorizer saved to {vectorizer_path}")

if __name__ == '__main__':
    main()
