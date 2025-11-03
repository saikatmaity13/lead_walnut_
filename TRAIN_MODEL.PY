import pandas as pd
import re
import nltk
import textstat
import os
import joblib
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier



def extract_text_from_html(html_content):
    """
    Extracts title and main body text from HTML content using BeautifulSoup.
    """
    try:
        if not isinstance(html_content, str) or html_content.strip() == "":
            return None, ""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        title_tag = soup.find('title')
        title = title_tag.get_text(strip=True) if title_tag else None
        
        body_text = None
        main_content = soup.find('article')
        if not main_content:
            main_content = soup.find('main')
            
        if main_content:
            for tag in main_content(['script', 'style', 'nav', 'header', 'footer', 'aside']):
                tag.decompose()
            body_text = main_content.get_text(separator=' ', strip=True)
        else:
            body_tag = soup.body
            if body_tag:
                for tag in body_tag(['script', 'style', 'nav', 'header', 'footer', 'aside']):
                    tag.decompose()
                body_text = body_tag.get_text(separator=' ', strip=True)
                
        return title, clean_text(body_text)
    except Exception as e:
        print(f"Error parsing HTML: {e}")
        return None, ""

def clean_text(text):
    """
    Cleans text: lowercase, remove extra spaces, handle NaNs.
    """
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def apply_label(word_count, readability_score):
    """
    Applies a content quality label based on Flesch Reading Ease.
    
    Labels:
    - High = word_count > 1500 & 50 <= readability <= 70
    - Low = word_count < 500 or readability < 30
    - Medium = otherwise
    """
    try:
        wc = pd.to_numeric(word_count, errors='coerce')
        readability = pd.to_numeric(readability_score, errors='coerce')
        
        if pd.isna(wc) or pd.isna(readability): return 'Low'
        if (wc < 500) or (readability < 30): return 'Low'
        if (wc > 1500) and (readability >= 50 and readability <= 70): return 'High'
        return 'Medium'
    except Exception as e:
        return 'Low'



def main():
    """
    Loads data, trains models, and saves them to the /models directory.
    """
    # Define file paths
    DATA_CSV = "data.csv"
    MODEL_DIR = "models"
    MODEL_PATH = os.path.join(MODEL_DIR, "quality_model.pkl")
    VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")

    print("--- Starting Model Training ---")
    
    try:
        # 1. Create 'models' directory if it doesn't exist
        os.makedirs(MODEL_DIR, exist_ok=True)
        print(f"Directory '{MODEL_DIR}' is ready.")
        
        # 2. Download NLTK data
        nltk.download('punkt')
        
        # 3. Load and Extract Text
        print(f"Loading {DATA_CSV}...")
        df = pd.read_csv(DATA_CSV)
        
        print("Extracting text from HTML...")
        results = []
        for index, row in df.iterrows():
            title, body = extract_text_from_html(row['html_content'])
            results.append({'url': row['url'], 'cleaned_text': body})
        
        df_clean = pd.DataFrame(results)
        df_clean['cleaned_text'] = df_clean['cleaned_text'].fillna("")

        # 4. Engineer Features and Labels
        print("Engineering features and applying labels...")
        df_clean['word_count'] = df_clean['cleaned_text'].apply(lambda x: len(re.findall(r'\S+', x)))
        df_clean['flesch_reading_ease'] = df_clean['cleaned_text'].apply(
            lambda x: textstat.flesch_reading_ease(x) if x.strip() else 0
        )
        df_clean['label'] = df_clean.apply(
            lambda row: apply_label(row['word_count'], row['flesch_reading_ease']), 
            axis=1
        )
        
        print("Label distribution:\n", df_clean['label'].value_counts())

        # 5. Define Features (X) and Target (y)
        X = df_clean['cleaned_text']
        y = df_clean['label']

        # 6. Train Vectorizer
        print("Training TF-IDF Vectorizer...")
        vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        X_tfidf = vectorizer.fit_transform(X)
        
        # 7. Train Model
        print("Training Random Forest Classifier...")
        model = RandomForestClassifier(random_state=42, class_weight='balanced')
        model.fit(X_tfidf, y)
        
        # 8. Save Models
        print(f"Saving model to {MODEL_PATH}...")
        joblib.dump(model, MODEL_PATH)
        
        print(f"Saving vectorizer to {VECTORIZER_PATH}...")
        joblib.dump(vectorizer, VECTORIZER_PATH)
        
        print("\n--- Training Complete ---")
        print(f"Model saved to: {MODEL_PATH}")
        print(f"Vectorizer saved to: {VECTORIZER_PATH}")

    except FileNotFoundError:
        print(f"ERROR: '{DATA_CSV}' not found. Please place it in the same directory.")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")

if __name__ == "__main__":
    main()