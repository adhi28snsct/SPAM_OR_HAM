import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

def main():
    # Define directories and file paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "spam.csv")
    models_dir = os.path.join(base_dir, "models")
    outputs_dir = os.path.join(base_dir, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)
    
    # Load dataset
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Preprocessed dataset not found: {data_path}")
    df = pd.read_csv(data_path)
    df['clean_text'] = df['clean_text'].fillna('')
    X = df['clean_text']
    y = df['label_encoded']
    
    # Recreate the exact same train-test split
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # Load Vectorizer
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(f"Vectorizer not found: {vectorizer_path}")
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
        
    X_test_vectorized = vectorizer.transform(X_test)
    
    # Models to evaluate
    model_files = {
        "Multinomial Naive Bayes": "naive_bayes.pkl",
        "Logistic Regression": "logistic_regression.pkl",
        "Support Vector Machine": "support_vector_machine.pkl",
        "Random Forest Classifier": "random_forest.pkl"
    }
    
    evaluation_results = []
    confusion_matrices = {}
    detailed_reports = {}
    
    for model_name, filename in model_files.items():
        model_path = os.path.join(models_dir, filename)
        if not os.path.exists(model_path):
            print(f"Warning: Model file {filename} not found in {models_dir}. Skipping.")
            continue
            
        print(f"Evaluating {model_name}...")
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            
        y_pred = model.predict(X_test_vectorized)
        
        # Calculate metrics (binary metrics focusing on the positive class: 1 = spam)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        evaluation_results.append({
            "Model": model_name,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-Score": round(f1, 4)
        })
        
        confusion_matrices[model_name] = confusion_matrix(y_test, y_pred)
        detailed_reports[model_name] = classification_report(y_test, y_pred, target_names=["Ham", "Spam"])
        
    # Save comparison table as CSV
    results_df = pd.DataFrame(evaluation_results)
    results_csv_path = os.path.join(outputs_dir, "model_comparison.csv")
    results_df.to_csv(results_csv_path, index=False)
    print(f"Model comparison table saved to {results_csv_path}")
    print("\n--- Model Performance Comparison ---")
    print(results_df.to_string(index=False))
    
    # Save detailed metrics to metrics.txt
    metrics_txt_path = os.path.join(outputs_dir, "metrics.txt")
    with open(metrics_txt_path, 'w', encoding='utf-8') as f:
        f.write("=====================================================\n")
        f.write("        SMS SPAM CLASSIFIER MODEL EVALUATION METRICS \n")
        f.write("=====================================================\n\n")
        
        f.write("1. SUMMARY COMPARISON TABLE\n")
        f.write("-----------------------------------------------------\n")
        f.write(results_df.to_string(index=False))
        f.write("\n\n")
        
        f.write("2. DETAILED CLASSIFICATION REPORTS & CONFUSION MATRICES\n")
        f.write("-----------------------------------------------------\n\n")
        
        for model_name, cm in confusion_matrices.items():
            f.write(f"=== {model_name} ===\n")
            f.write("Classification Report:\n")
            f.write(detailed_reports[model_name])
            f.write("\nConfusion Matrix:\n")
            f.write(f"  TN: {cm[0,0]:<5} FP: {cm[0,1]:<5}\n")
            f.write(f"  FN: {cm[1,0]:<5} TP: {cm[1,1]:<5}\n")
            # Calculate percentages
            f.write("Percentages:\n")
            total = cm.sum()
            f.write(f"  True Negative (Ham correctly identified): {cm[0,0]/total*100:.2f}%\n")
            f.write(f"  False Positive (Ham marked as Spam):      {cm[0,1]/total*100:.2f}%\n")
            f.write(f"  False Negative (Spam missed):             {cm[1,0]/total*100:.2f}%\n")
            f.write(f"  True Positive (Spam correctly identified): {cm[1,1]/total*100:.2f}%\n")
            f.write("\n" + "="*50 + "\n\n")
            
    print(f"Detailed classification metrics saved to {metrics_txt_path}")
    
    # Generate Confusion Matrix Plots (2x2 Grid)
    print("Generating confusion matrix plot grid...")
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.ravel()
    
    for idx, (model_name, cm) in enumerate(confusion_matrices.items()):
        ax = axes[idx]
        # Define nice annotations showing counts and percentages
        labels = [
            f"True Ham\n{cm[0,0]}\n({cm[0,0]/cm.sum()*100:.1f}%)",
            f"False Spam\n{cm[0,1]}\n({cm[0,1]/cm.sum()*100:.1f}%)",
            f"False Ham\n{cm[1,0]}\n({cm[1,0]/cm.sum()*100:.1f}%)",
            f"True Spam\n{cm[1,1]}\n({cm[1,1]/cm.sum()*100:.1f}%)"
        ]
        labels = np.asarray(labels).reshape(2, 2)
        
        # Color mapping: Cool/blue gradient
        sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False,
                    xticklabels=["Predicted Ham", "Predicted Spam"],
                    yticklabels=["Actual Ham", "Actual Spam"], ax=ax,
                    annot_kws={"size": 12, "weight": "bold"})
        
        ax.set_title(f"{model_name}", fontsize=14, weight="bold", pad=10)
        ax.set_ylabel("Actual Label", fontsize=11)
        ax.set_xlabel("Predicted Label", fontsize=11)
        
    plt.suptitle("Confusion Matrix Comparison - Spam vs Ham Classifiers", fontsize=16, weight="bold", y=0.98)
    plt.tight_layout()
    
    plot_path = os.path.join(outputs_dir, "confusion_matrix.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix plot grid saved to {plot_path}")

if __name__ == "__main__":
    main()
