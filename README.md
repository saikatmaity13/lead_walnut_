# SEO Content Analysis & Quality Pipeline

This project is a complete pipeline that ingests raw web content, performs feature engineering, and classifies articles for SEO quality. It uses advanced NLP (NER, Sentiment, Topic Modeling) to analyze text and trains a Random Forest model to predict a "High," "Medium," or "Low" quality score, all made accessible through a live Streamlit dashboard.

## 🚀 Setup Instructions

1.  Clone and enter the repository:
    ```bash
    git clone [https://github.com/yourusername/seo-content-detector](https://github.com/yourusername/seo-content-detector)
    cd seo-content-detector
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Download required NLP models:
    ```bash
    # Download spaCy model
    python -m spacy download en_core_web_sm
    
    # Download NLTK models (run in a Python shell)
    # >>> import nltk
    # >>> nltk.download('punkt')
    # >>> nltk.download('vader_lexicon')
    ```
4.  (Optional) Explore the pipeline in Jupyter:
    ```bash
    jupyter notebook notebooks/seo_pipeline.ipynb
    ```

## ⚡ Quick Start

This project is run in two stages: first, you generate the data and train the models, then you run the app.

1.  **Run the Data & Training Pipeline:**
    Execute the Python scripts in order. This only needs to be done once to create the files in the `data/` and `models/` folders.
    ```bash
    python extract.py
    python features.py
    python train_model.py
    python analysis.py
    ```
2.  **Run the Streamlit App:**
    Once the models and data files are generated, start the app:
    ```bash
    streamlit run app.py
    ```



---

## 🔑 Key Decisions

* **Libraries:** `Selenium` was chosen over `requests` to reliably scrape modern, JavaScript-heavy websites. `spaCy` and `VADER` were selected for high-performance NER and sentiment analysis, while `scikit-learn` provides a robust pipeline for TF-IDF and classification.
* **HTML Parsing:** `lxml` was chosen as the parser for `BeautifulSoup` after the default `'html.parser'` failed on complex pages. The extraction logic uses heuristics (searching for `<article>` then `<main>` tags) for broad compatibility.
* **Similarity Threshold:** A cosine similarity threshold of `0.8` was set. This is a strict value intended to flag only near-identical duplicates, avoiding false positives for articles that are simply on the same topic.
* **Model Selection:** `RandomForestClassifier` was chosen as the quality predictor. It offers a strong balance of accuracy, resistance to overfitting, and interpretability compared to simpler models, and it works well with the high-dimensional TF-IDF feature set.

## 📊 Results Summary

* **Model Performance:** The `RandomForestClassifier` (trained on rules from `textstat` and word count) achieved an **accuracy of 0.71** and a weighted **F1-score of 0.69** on the test set.
* **Duplicates Found:** **0 duplicate pairs** were found in the dataset with a similarity threshold of > 0.8.
* **Sample Quality Score:** The live-scraped URL `varonis.com/.../cybersecurity-frameworks` was scored as **"Low"** quality by both the rule-based system and the ML model, primarily due to a low readability score (14.08).

## ⚠️ Limitations

* **Scraping:** The pipeline relies on `Selenium` and `ChromeDriver`, which can be blocked by sophisticated anti-bot measures and requires the driver version to match the user's Chrome browser.
* **Label Subjectivity:** The "ground truth" labels are generated from a rule-based proxy (word count + readability score), not human judgment. The model is therefore learning to predict this proxy, not true "quality."
* **Dataset Size:** The model was trained on a small dataset (~81 articles). Its accuracy and generalizations would significantly improve with a larger and more diverse training set.