import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import io

def main():
    input_file = "features.csv"
    duplicates_output_file = "duplicates.csv"
    features_output_file = "features.csv" # Overwrite the original with new info
    
    try:
        # Load the features file
        df = pd.read_csv(input_file)
        print(f"Successfully loaded {input_file}.")

        # 1. Flag "thin content" (word count < 500)
        # Ensure word_count is numeric, handling potential NaNs
        df['word_count'] = pd.to_numeric(df['word_count'], errors='coerce').fillna(0)
        df['is_thin_content'] = df['word_count'] < 500
        
        thin_content_count = df['is_thin_content'].sum()
        print(f"Flagged {thin_content_count} articles as 'thin content' (word_count < 500).")

        # 2. Compute Cosine Similarity
        print("Computing TF-IDF embeddings and cosine similarity...")
        
        # Ensure cleaned_text is string and handle NaNs
        df['cleaned_text'] = df['cleaned_text'].fillna("")
        
        # Initialize TF-IDF Vectorizer
        tfidf_vectorizer = TfidfVectorizer(stop_words='english')
        
        # Create TF-IDF matrix (embeddings)
        # Check if corpus is empty
        if df['cleaned_text'].empty or df['cleaned_text'].str.strip().eq("").all():
            print("No text content found to compute similarity. Stopping.")
            # Save the features file with the 'is_thin_content' column anyway
            df.to_csv(features_output_file, index=False)
            print(f"Saved features file with 'is_thin_content' flag to {features_output_file}.")
            return

        tfidf_matrix = tfidf_vectorizer.fit_transform(df['cleaned_text'])
        
        # Compute cosine similarity matrix
        cosine_sim_matrix = cosine_similarity(tfidf_matrix)
        print("Similarity computation complete.")

        # 3. Flag pairs with similarity > 0.8 as duplicates
        print("Identifying duplicate pairs (similarity > 0.8)...")
        duplicate_pairs = []
        urls = df['url'].values
        
        # Use np.triu_indices to get unique pairs from the upper triangle
        # k=1 excludes the diagonal (self-comparison)
        indices_i, indices_j = np.triu_indices(len(urls), k=1)
        
        for i, j in zip(indices_i, indices_j):
            similarity_score = cosine_sim_matrix[i, j]
            
            if similarity_score > 0.8:
                duplicate_pairs.append({
                    'url_a': urls[i],
                    'url_b': urls[j],
                    'similarity': similarity_score
                })

        # 4. Save duplicates as duplicates.csv
        duplicates_df = pd.DataFrame(duplicate_pairs)
        
        if not duplicates_df.empty:
            # Sort by similarity, descending
            duplicates_df = duplicates_df.sort_values(by='similarity', ascending=False)
            duplicates_df.to_csv(duplicates_output_file, index=False)
            print(f"Found {len(duplicates_df)} duplicate pairs. Saved to {duplicates_output_file}.")
            print("Head of duplicates.csv:")
            print(duplicates_df.head())
        else:
            print("No duplicate pairs found with similarity > 0.8.")
            # Create an empty duplicates.csv if none are found
            duplicates_df.to_csv(duplicates_output_file, index=False)
            print(f"Saved empty {duplicates_output_file}.")


        # 5. Save the updated features file (with 'is_thin_content' flag)
        df.to_csv(features_output_file, index=False)
        print(f"Updated features file (with 'is_thin_content') saved to {features_output_file}.")


    except FileNotFoundError:
        print(f"Error: The file '{input_file}' was not found.")
        print("Please ensure 'features.csv' was created by the previous step.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()