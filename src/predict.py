import os
import re
import string
import pickle
import argparse
import nltk

def setup_nltk():
    """
    Downloads necessary NLTK resource packages.
    """
    resources = ['punkt', 'stopwords', 'wordnet', 'omw-1.4', 'punkt_tab']
    for res in resources:
        try:
            nltk.download(res, quiet=True)
        except Exception:
            pass

def clean_text(text):
    """
    Applies the exact cleaning, tokenization, stopword removal,
    and lemmatization pipeline as used during training.
    """
    if not isinstance(text, str):
        return ""
    
    # Convert text to lowercase
    text = text.lower()
    
    # Remove special characters and punctuation
    text = re.sub(f'[{re.escape(string.punctuation)}]', ' ', text)
    
    # Remove numbers (digits)
    text = re.sub(r'\d+', '', text)
    
    # Replace multiple whitespaces with a single space
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenization
    setup_nltk()
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    try:
        tokens = nltk.tokenize.word_tokenize(text)
    except Exception:
        tokens = text.split()
        
    # Stopword removal
    tokens = [word for word in tokens if word not in stop_words]
    
    # Lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return ' '.join(tokens)

def main():
    parser = argparse.ArgumentParser(description="Classify a text message as Spam or Ham.")
    parser.add_argument("--message", type=str, help="The SMS message to classify.")
    args = parser.parse_args()
    
    # Define paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    model_path = os.path.join(models_dir, "spam_classifier.pkl")
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    
    # Verify model and vectorizer exist
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        print("Error: Model or Vectorizer files are missing. Please run train.py first.")
        return
        
    # Load model and vectorizer
    # print("Loading saved model and vectorizer...")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
        
    # Interactive mode if no message is provided via CLI arguments
    if args.message is None:
        print("====================================================")
        print("           SMS Spam or Ham Classifier CLI           ")
        print("====================================================")
        print("Type 'exit' or 'quit' to end the session.\n")
        
        while True:
            try:
                user_input = input("Enter a message to classify: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ['exit', 'quit']:
                    print("Exiting classifier. Goodbye!")
                    break
                    
                # Preprocess and vectorize
                cleaned = clean_text(user_input)
                vectorized = vectorizer.transform([cleaned])
                
                # Predict
                prediction = model.predict(vectorized)[0]
                probabilities = model.predict_proba(vectorized)[0]
                
                label = "SPAM" if prediction == 1 else "HAM"
                confidence = probabilities[prediction] * 100
                
                print(f"--> Result: \033[1m{label}\033[0m")
                print(f"--> Confidence: {confidence:.2f}%")
                print(f"--> Cleaned Text: '{cleaned}'\n")
                
            except KeyboardInterrupt:
                print("\nExiting classifier. Goodbye!")
                break
    else:
        # Single prediction from command line argument
        cleaned = clean_text(args.message)
        vectorized = vectorizer.transform([cleaned])
        
        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]
        
        label = "SPAM" if prediction == 1 else "HAM"
        confidence = probabilities[prediction] * 100
        
        print(f"Message: '{args.message}'")
        print(f"Cleaned Text: '{cleaned}'")
        print(f"Prediction: {label}")
        print(f"Confidence: {confidence:.2f}%")

if __name__ == "__main__":
    main()
