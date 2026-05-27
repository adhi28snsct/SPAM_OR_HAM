import os
import re
import string
import zipfile
import urllib.request
import pandas as pd
import numpy as np
import nltk

def download_and_extract_data(data_dir):
    """
    Downloads the SMS Spam Collection dataset from the UCI Machine Learning Repository
    and extracts it to the data directory.
    """
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "sms_spam_collection.zip")
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    
    print(f"Downloading dataset from {url}...")
    try:
        urllib.request.urlretrieve(url, zip_path)
        print("Download complete.")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise e
        
    print(f"Extracting {zip_path}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("Extraction complete.")
    except Exception as e:
        print(f"Error extracting dataset: {e}")
        raise e

def load_raw_data(data_dir):
    """
    Loads the extracted SMSSpamCollection text file into a pandas DataFrame.
    """
    file_path = os.path.join(data_dir, "SMSSpamCollection")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Expected file not found: {file_path}")
        
    print(f"Loading raw data from {file_path}...")
    # The file is tab-separated: first column is label (ham/spam), second column is the message text
    df = pd.read_csv(file_path, sep='\t', names=['label', 'text'], header=None, encoding='utf-8')
    return df

def setup_nltk():
    """
    Downloads necessary NLTK resource packages.
    """
    print("Setting up NLTK resources...")
    resources = ['punkt', 'stopwords', 'wordnet', 'omw-1.4', 'punkt_tab']
    for res in resources:
        try:
            nltk.download(res, quiet=True)
        except Exception as e:
            print(f"Warning: Failed to download NLTK resource '{res}': {e}")

def preprocess_text(text, lemmatizer, stop_words):
    """
    Cleans a single text message:
    - Lowercase conversion
    - Special characters & punctuation removal
    - Numbers removal
    - Tokenization
    - Stopword removal
    - Lemmatization
    """
    if not isinstance(text, str):
        return ""
        
    # Convert text to lowercase
    text = text.lower()
    
    # Remove special characters and punctuation
    # Replace punctuation with a space to prevent merging words (e.g. "hi,there" -> "hi there")
    text = re.sub(f'[{re.escape(string.punctuation)}]', ' ', text)
    
    # Remove numbers (digits)
    text = re.sub(r'\d+', '', text)
    
    # Replace multiple whitespaces with a single space
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenization using NLTK's word_tokenize
    try:
        tokens = nltk.tokenize.word_tokenize(text)
    except Exception:
        # Fallback to simple split if NLTK tokenizer fails
        tokens = text.split()
        
    # Stopword removal
    tokens = [word for word in tokens if word not in stop_words]
    
    # Lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    # Join back into a single string
    return ' '.join(tokens)

def main():
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    output_csv = os.path.join(data_dir, "spam.csv")
    
    # Step 1: Download & extract dataset
    if not os.path.exists(os.path.join(data_dir, "SMSSpamCollection")):
        download_and_extract_data(data_dir)
    else:
        print("Raw dataset file SMSSpamCollection already exists.")
        
    # Step 2: Load raw data
    df = load_raw_data(data_dir)
    print(f"Loaded raw dataset with shape: {df.shape}")
    
    # Step 3: Handle null values
    initial_shape = df.shape
    df = df.dropna(subset=['label', 'text'])
    print(f"Dropped null values. Shape went from {initial_shape} to {df.shape}")
    
    # Step 4: Remove duplicate rows (based on message text)
    initial_shape = df.shape
    df = df.drop_duplicates(subset=['text'])
    print(f"Removed duplicates. Shape went from {initial_shape} to {df.shape}")
    
    # Step 5: Setup NLTK and preprocess text
    setup_nltk()
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    print("Preprocessing text messages (lowercasing, cleaning, tokenizing, removing stopwords, lemmatizing)...")
    df['clean_text'] = df['text'].apply(lambda x: preprocess_text(x, lemmatizer, stop_words))
    
    # Step 6: Label Encoding (spam = 1, ham = 0)
    print("Applying label encoding (spam = 1, ham = 0)...")
    df['label_encoded'] = df['label'].map({'ham': 0, 'spam': 1})
    
    # Confirm shape and preview
    print(f"Preprocessing completed. Clean dataset shape: {df.shape}")
    print(df[['label', 'label_encoded', 'text', 'clean_text']].head())
    
    # Save the preprocessed data to spam.csv
    print(f"Saving preprocessed dataset to {output_csv}...")
    df.to_csv(output_csv, index=False, encoding='utf-8')
    print("Preprocessed dataset successfully saved.")

if __name__ == "__main__":
    main()
