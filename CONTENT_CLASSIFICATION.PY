import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import io

def apply_label(row):
    """
    Applies a content quality label based on rules.
    
    Proxy Readability Rules Used:
    - User's 'readability < 30' (very difficult) is proxied as 'average_sentence_length > 30'.
    - User's '50 <= readability <= 70' (standard) is proxied as '15 <= average_sentence_length <= 25'.
    
    Labels:
    - Low: (word_count < 500) OR (average_sentence_length > 30)
    - High: (word_count > 1500) AND (15 <= average_sentence_length <= 25)
    - Medium: Otherwise
    """
    try:
        wc = pd.to_numeric(row['word_count'], errors='coerce')
        asl = pd.to_numeric(row['average_sentence_length'], errors='coerce')
        
        # Handle potential NaNs from coercion
        if pd.isna(wc) or pd.isna(asl):
            return 'Low' # Default to Low if metrics are missing

        # Low = word_count < 500 (is_thin_content) OR readability < 30 (ASL > 30)
        if (wc < 500) or (asl > 30):
            return 'Low'
        
        # High = word_count > 1500 & 50 <= readability <= 70 (15 <= ASL <= 25)
        if (wc > 1500) and (asl >= 15 and asl <= 25):
            return 'High'
        
        # Medium = otherwise
        return 'Medium'
    
    except Exception as e:
        print(f"Error in apply_label for row {row.get('url', 'N/A')}: {e}")
        return 'Low' # Default to Low on error

def main():
    input_file = "features.csv"
    output_file = "features.csv" # Overwrite with new 'label' column
    cm_plot_file = "confusion_matrix.png"

    try:
        # Load the features file
        df = pd.read_csv(input_file)
        print(f"Successfully loaded {input_file}.")
        
        # Ensure required columns exist
        if 'word_count' not in df.columns or 'average_sentence_length' not in df.columns:
            print("Error: 'word_count' or 'average_sentence_length' not found in features.csv.")
            return

        # 1. Label content (Rule-Based Model)
        print("Applying rule-based labels...")
        print("Note: Using 'average_sentence_length' as proxy for readability.")
        print(" - 'Low' if (word_count < 500) or (ASL > 30)")
        print(" - 'High' if (word_count > 1500) and (15 <= ASL <= 25)")
        print(" - 'Medium' otherwise")
        
        df['label'] = df.apply(apply_label, axis=1)
        
        print("\nLabel distribution (Baseline Rule-Based Model):")
        print(df['label'].value_counts())

        # 2. Train a classification model
        print("\nTraining Random Forest model to predict labels from text...")
        
        # Define Features (X) and Target (y)
        # We predict the 'label' using *only* the 'cleaned_text'
        df['cleaned_text'] = df['cleaned_text'].fillna("") # Handle NaNs
        X = df['cleaned_text']
        y = df['label']

        # Split data (stratify by label to handle imbalance)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Vectorize text using TF-IDF
        tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
        X_test_tfidf = tfidf_vectorizer.transform(X_test)

        # Train Random Forest model
        # Use class_weight='balanced' to help with imbalanced labels
        model = RandomForestClassifier(random_state=42, class_weight='balanced')
        model.fit(X_train_tfidf, y_train)

        # 3. Evaluate the ML model
        print("\nEvaluating ML model...")
        y_pred = model.predict(X_test_tfidf)
        
        # Get labels present in the test/pred set
        labels = sorted(list(set(y_test) | set(y_pred)))
        
        # Accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        # F1-score
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Classification Report
        report = classification_report(y_test, y_pred, labels=labels, zero_division=0)
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        
        # 4. Compare vs baseline (Rule-based model)
        # The evaluation metrics *are* the comparison. They show how well
        # the ML model (using TF-IDF) could learn the rules (based on wc/asl).
        
        print("\n--- ML Model vs. Rule-Based Baseline ---")
        print(f"   ML Model Accuracy: {accuracy:.4f}")
        print(f"ML Model Weighted F1-Score: {f1:.4f}")
        
        print("\nClassification Report (ML Model):")
        print(report)
        
        print("\nConfusion Matrix (ML Model):")
        # Print a simple text version
        print("Rows=Actual, Cols=Predicted")
        cm_df_print = pd.DataFrame(cm, index=labels, columns=labels)
        print(cm_df_print)

        # 5. Save Confusion Matrix plot
        try:
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=labels, yticklabels=labels)
            plt.title('Confusion Matrix (ML Model)')
            plt.ylabel('Actual Label')
            plt.xlabel('Predicted Label')
            plt.savefig(cm_plot_file)
            print(f"\nSaved confusion matrix plot to {cm_plot_file}")
        except Exception as e:
            print(f"Error saving plot: {e}")

        # 6. Save updated features.csv
        df.to_csv(output_file, index=False)
        print(f"Successfully updated {output_file} with 'label' column.")

    except FileNotFoundError:
        print(f"Error: The file '{input_file}' was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()