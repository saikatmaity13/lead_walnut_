import pandas as pd
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import io

def clean_text(text):
    """
    Cleans text: lowercase, remove extra spaces, handle NaNs.
    """
    if not isinstance(text, str):
        return ""  # Return empty string for NaN or non-string
    
    text = text.lower()  # Lowercase
    text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces with single
    text = text.strip()  # Remove leading/trailing spaces
    return text

def get_top_tfidf_keywords(tfidf_row, feature_names, top_n=5):
    """
    Gets the top_n keywords from a single document's TF-IDF vector row.
    """
    try:
        non_zero_indices = tfidf_row.indices
        non_zero_values = tfidf_row.data
        value_index_pairs = list(zip(non_zero_values, non_zero_indices))
        value_index_pairs.sort(key=lambda x: x[0], reverse=True)
        top_indices = [index for value, index in value_index_pairs[:top_n]]
        top_keywords = [feature_names[i] for i in top_indices]
        return ", ".join(top_keywords)
    except Exception as e:
        print(f"Error in get_top_tfidf_keywords: {e}")
        return ""

def main():
    """
    Main function to load, clean, process, and save text features.
    
    Note: The 'textstat' library for Flesch Reading Ease is not available.
    As a proxy for readability, 'average_sentence_length' is computed instead.
    """
    try:
        # Download NLTK resources
        try:
            print("Downloading NLTK resources ('punkt' and 'punkt_tab')...")
            # Try downloading both 'punkt' and the suggested 'punkt_tab'
            nltk.download('punkt')
            nltk.download('punkt_tab')
            print("NLTK resources downloaded.")
        except Exception as e:
            # Continue even if download fails, as it might be pre-installed
            print(f"Error downloading NLTK resources: {e}. Proceeding anyway...")

        # Load the previously extracted content
        input_file = "extracted_content.csv"
        df = pd.read_csv(input_file)
        
        print(f"Successfully loaded {input_file}.")
        buf = io.StringIO()
        df.info(buf=buf)
        print("Data Info:")
        print(buf.getvalue())

        print("\nStarting text cleaning and feature extraction...")

        # 1. Clean Text
        df['main_body_text'] = df['main_body_text'].fillna("")
        df['cleaned_text'] = df['main_body_text'].apply(clean_text)

        # 2. Compute Word & Sentence Count
        df['word_count'] = df['cleaned_text'].apply(lambda x: len(re.findall(r'\S+', x)))
        
        # Use a try-except block specifically for sentence tokenization
        try:
            df['sentence_count'] = df['cleaned_text'].apply(
                lambda x: len(nltk.sent_tokenize(x)) if x.strip() else 0
            )
        except Exception as e:
            print(f"Error during sentence tokenization: {e}")
            print("Falling back to counting periods, question marks, and exclamation marks as sentences.")
            # Fallback: count '.', '?', '!' as sentence endings
            df['sentence_count'] = df['cleaned_text'].apply(lambda x: len(re.findall(r'[.!?]+', x)) if x.strip() else 0)
            # Handle cases with no punctuation (assume 1 sentence if text exists)
            df['sentence_count'] = df.apply(
                lambda row: 1 if row['word_count'] > 0 and row['sentence_count'] == 0 else row['sentence_count'],
                axis=1
            )

        # 3. Compute Readability (Proxy: Average Sentence Length)
        # Formula: total words / total sentences
        # Handle division by zero if sentence_count is 0
        df['average_sentence_length'] = df.apply(
            lambda row: row['word_count'] / row['sentence_count'] if row['sentence_count'] > 0 else 0,
            axis=1
        ).round(2)


        print("Basic features (counts, readability proxy) computed.")

        # 4. Top 5 Keywords (TF-IDF) & Embeddings
        # The TF-IDF matrix *is* the embedding. We will extract top keywords from it.
        valid_texts = df['cleaned_text'][df['cleaned_text'].str.len() > 0]
        
        if not valid_texts.empty:
            print("Computing TF-IDF and Top 5 Keywords...")
            # Initialize TF-IDF Vectorizer
            tfidf_vectorizer = TfidfVectorizer(stop_words='english')
            
            # Fit and transform the corpus
            tfidf_matrix = tfidf_vectorizer.fit_transform(df['cleaned_text'])
            
            # Get the feature names (vocabulary)
            feature_names = np.array(tfidf_vectorizer.get_feature_names_out())

            # Get top 5 keywords for each document
            top_keywords_list = []
            for i in range(tfidf_matrix.shape[0]):
                tfidf_row = tfidf_matrix[i]
                if tfidf_row.nnz == 0: # Handle empty documents
                     top_keywords_list.append("")
                else:
                    top_keywords = get_top_tfidf_keywords(tfidf_row, feature_names, top_n=5)
                    top_keywords_list.append(top_keywords)
            
            df['top_5_keywords'] = top_keywords_list
        else:
            print("No valid text content found to compute TF-IDF. Skipping.")
            df['top_5_keywords'] = ""

        # 5. Save features as features.csv
        output_file = "features.csv"
        # Select the columns to save
        features_df = df[[
            'url', 
            'title', 
            'cleaned_text', 
            'word_count', 
            'sentence_count', 
            'average_sentence_length', # Changed from flesch_reading_ease
            'top_5_keywords'
        ]]
        
        features_df.to_csv(output_file, index=False)

        print(f"\nSuccessfully computed all features and saved to {output_file}.")
        print("Head of the new features data (truncated):")
        
        # Truncate long columns for printing
        results_head_print = features_df.head().copy()
        if 'cleaned_text' in results_head_print.columns:
            results_head_print['cleaned_text'] = results_head_print['cleaned_text'].apply(
                lambda x: (str(x)[:70] + '...') if pd.notnull(x) else x
            )
        if 'top_5_keywords' in results_head_print.columns:
            results_head_print['top_5_keywords'] = results_head_print['top_5_keywords'].apply(
                lambda x: (str(x)[:50] + '...') if pd.notnull(x) else x
            )
        print(results_head_print)

    except FileNotFoundError:
        print(f"Error: The file '{input_file}' was not found. Please run the previous step first.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()