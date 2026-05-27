# SMS Spam vs Ham Text Classification System

A production-quality machine learning and natural language processing (NLP) pipeline to automatically classify SMS text messages as **Spam** or **Ham** (legitimate).

This project parses the raw SMS dataset, conducts extensive preprocessing (normalization, tokenization, stopword filtering, and lemmatization), trains and evaluates four machine learning classifiers (Naive Bayes, Logistic Regression, Support Vector Machine, and Random Forest), and packages the best model for real-time command-line predictions.

---

## 1. Project Overview & Objective

The growth of mobile messaging has been accompanied by a significant increase in spam (unsolicited advertisements, phishing links, and financial fraud). Spam messages are difficult to block using static keyword filters because they are short, contain slang/emojis, and evolve rapidly.

**Objective:** Develop a robust, automated text classification pipeline to categorize messages dynamically. The final system balances two competing performance demands:
* **High Spam Detection (Recall):** Identifying as much spam as possible.
* **Low False Positives (Precision):** Ensuring legitimate user messages (like bank alerts or family messages) are not mistakenly blocked as spam.

---

## 2. Dataset Description & Source

* **Source:** [UCI Machine Learning Repository - SMS Spam Collection Dataset](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
* **Metadata:** 5,574 English text messages.
* **Class Imbalance:** ~86.6% Ham, ~13.4% Spam.
* **Cleaning:** Dropped null/missing rows and removed duplicate text messages to prevent data leakage and model overfitting. The resulting clean dataset has **5,169 unique records** (4,516 ham, 653 spam).

---

## 3. Technologies Used

* **Programming Language:** Python 3.13.1
* **Machine Learning & Engineering:** Scikit-Learn, Pandas, NumPy, Pickle
* **Natural Language Processing (NLP):** NLTK (Natural Language Toolkit)
* **Data Visualization:** Matplotlib, Seaborn
* **Reporting:** Python-Docx (for MS Word report automation)
* **Interactive Development:** Jupyter Notebook, IPykernel

---

## 4. Folder Structure

```
SPAM_OR_HAM/
│
├── data/
│   ├── SMSSpamCollection                 # Raw extracted dataset text file
│   ├── sms_spam_collection.zip          # Raw downloaded zip archive
│   └── spam.csv                          # Preprocessed and deduplicated CSV
│
├── notebooks/
│   └── spam_classification.ipynb         # Interactive Notebook with EDA & visualizations
│
├── src/
│   ├── preprocess.py                     # Data cleaning, text pipeline, label encoding
│   ├── train.py                          # Model fitting, TF-IDF vectorization, PKL exports
│   ├── evaluate.py                       # Evaluation scripts, metric reporting, plot generation
│   ├── predict.py                        # Command-line interactive/single inference CLI
│   └── generate_report.py                # Academic Word Document compiler
│
├── models/
│   ├── naive_bayes.pkl                   # Trained Multinomial Naive Bayes model
│   ├── logistic_regression.pkl           # Trained Logistic Regression model
│   ├── support_vector_machine.pkl        # Trained Support Vector Machine model
│   ├── random_forest.pkl                 # Trained Random Forest Classifier model
│   ├── spam_classifier.pkl               # Best overall model saved (Support Vector Machine)
│   └── tfidf_vectorizer.pkl              # Fitted TF-IDF Vectorizer
│
├── outputs/
│   ├── confusion_matrix.png              # 2x2 comparison heatmap of confusion matrices
│   ├── model_comparison.csv             # Metrics table of all trained models
│   └── metrics.txt                       # Detailed classification reports and error analysis
│
├── requirements.txt                      # Project dependency list
├── README.md                             # Repository documentation
└── Spam_Ham_Project_Report.docx          # Automation-generated Word Document academic report
```

---

## 5. Installation & Setup

1. **Clone or download** this project folder to your local machine.
2. Open a terminal or PowerShell window inside the parent directory of `SPAM_OR_HAM/`.
3. Create a python virtual environment:
   ```bash
   python -m venv venv
   ```
4. Activate the virtual environment:
   * **Windows (PowerShell):**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   * **Linux/macOS:**
     ```bash
     source venv/bin/activate
     ```
5. Install the required dependencies:
   ```bash
   pip install -r SPAM_OR_HAM/requirements.txt
   ```

---

## 6. How to Run the Pipeline

The project components are fully modular and can be run sequentially to reproduce all models and outputs.

### Step 1: Preprocess Data
Download the raw dataset, clean text structures, tokenize, remove stopwords, lemmatize, and encode labels:
```bash
python SPAM_OR_HAM/src/preprocess.py
```
*Outputs generated:* `SPAM_OR_HAM/data/spam.csv`

### Step 2: Train Models
Run the train-test split, fit the TF-IDF Vectorizer on training data, train all 4 classifiers, select the best model (using F1-Score), and export `.pkl` files:
```bash
python SPAM_OR_HAM/src/train.py
```
*Outputs generated:* Trained model files under `SPAM_OR_HAM/models/`

### Step 3: Run Evaluation
Generate model comparison summaries, detailed text classification reports, and heatmaps of the confusion matrices:
```bash
python SPAM_OR_HAM/src/evaluate.py
```
*Outputs generated:* `SPAM_OR_HAM/outputs/model_comparison.csv`, `metrics.txt`, and `confusion_matrix.png`

### Step 4: Run Inference CLI
Classify custom messages dynamically.
* **Single Message Check:**
  ```bash
  python SPAM_OR_HAM/src/predict.py --message "URGENT! Call 09061701461 to claim your £2,000 bonus cash prize!"
  ```
* **Interactive Mode:**
  ```bash
  python SPAM_OR_HAM/src/predict.py
  ```
  *(Prompts user in a loop to paste messages. Type `exit` or `quit` to close)*

### Step 5: Compile Report
Compile the academic Word document report with styled typography, tables, and figures:
```bash
python SPAM_OR_HAM/src/generate_report.py
```
*Outputs generated:* `SPAM_OR_HAM/Spam_Ham_Project_Report.docx`

---

## 7. Experimental Results & Discussion

Evaluations on the stratified test set (1,034 unseen messages):

| Classification Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Support Vector Machine (SVM)** | **97.78%** | **95.00%** | **87.02%** | **0.9084** |
| Random Forest Classifier | 97.58% | 99.07% | 81.68% | 0.8954 |
| Multinomial Naive Bayes | 96.81% | 100.00% | 74.81% | 0.8559 |
| Logistic Regression | 95.45% | 94.68% | 67.94% | 0.7911 |

### Key Discussion Points:
* **Best Model:** The **Support Vector Machine (SVM)** is selected as the production model. It achieves the highest F1-Score of **90.84%** and accuracy of **97.78%**, catching **87.02%** of all spam messages while maintaining a high precision (**95.00%**).
* **The Zero-FP Phenomenon:** **Multinomial Naive Bayes (MNB)** achieved a perfect **100% Precision** (0 False Positives). In spam filtering, False Positives represent legitimate messages blocked as spam. MNB guarantees that a user will never miss a ham message, though it catches less spam (74.81% recall) compared to SVM (87.02% recall).
