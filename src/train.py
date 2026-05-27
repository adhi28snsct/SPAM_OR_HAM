import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

def load_data(data_path):
    """
    Loads the preprocessed CSV file.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Preprocessed dataset not found: {data_path}")
    print(f"Loading preprocessed data from {data_path}...")
    df = pd.read_csv(data_path)
    # Ensure there are no null values in text columns
    df['clean_text'] = df['clean_text'].fillna('')
    return df

def main():
    # Define directories and file paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "spam.csv")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    
    # Load dataset
    df = load_data(data_path)
    X = df['clean_text']
    y = df['label_encoded']
    
    # Stratified Train-Test Split (80% train, 20% test)
    print("Splitting dataset into train and test sets (80-20 split, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")
    
    # Save the splits temporarily or keep them in mind for evaluation
    # To keep train.py and evaluate.py consistent, we can save the split indexes or
    # evaluate.py can repeat the exact same train_test_split with random_state=42.
    # Re-running the train_test_split with the same seed is perfectly reproducible.
    
    # TF-IDF Vectorization
    print("Fitting TF-IDF Vectorizer on training data...")
    vectorizer = TfidfVectorizer(max_features=5000, min_df=2, ngram_range=(1, 2))
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    
    # Save the vectorizer
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    print(f"Saving TF-IDF Vectorizer to {vectorizer_path}...")
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
        
    # Define models to train
    models = {
        "naive_bayes": MultinomialNB(alpha=1.0),
        "logistic_regression": LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42),
        "support_vector_machine": SVC(kernel='linear', C=1.0, probability=True, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
    }
    
    best_model_name = None
    best_f1 = -1.0
    best_model = None
    
    # Train and evaluate each model on test set to select the best one
    for name, model in models.items():
        print(f"Training {name} model...")
        model.fit(X_train_vectorized, y_train)
        
        # Save each model individually so evaluate.py can load them
        model_path = os.path.join(models_dir, f"{name}.pkl")
        print(f"Saving {name} model to {model_path}...")
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
            
        # Predict on test set to determine best model based on F1-score
        y_pred = model.predict(X_test_vectorized)
        score = f1_score(y_test, y_pred)
        print(f"{name} Test F1-Score: {score:.4f}")
        
        if score > best_f1:
            best_f1 = score
            best_model_name = name
            best_model = model
            
    print(f"\nBest model selected based on Test F1-Score: {best_model_name} (F1: {best_f1:.4f})")
    
    # Save the best model as spam_classifier.pkl
    best_model_path = os.path.join(models_dir, "spam_classifier.pkl")
    print(f"Saving best model ({best_model_name}) to {best_model_path}...")
    with open(best_model_path, 'wb') as f:
        pickle.dump(best_model, f)
        
    print("Model training and saving completed.")

if __name__ == "__main__":
    main()
