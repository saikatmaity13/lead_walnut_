import nltk
nltk.download('vader_lexicon')
import pandas as pd
import spacy
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os

# --- Setup: Create folders for output ---
os.makedirs('visualizations', exist_ok=True)
print("Output directory 'visualizations' is ready.")


print("Loading features.csv...")
try:
    df = pd.read_csv('features.csv')
except FileNotFoundError:
    print("Error: 'features.csv' not found. Please run the previous scripts first.")
    exit()

# Ensure text column is clean and fill NaN (empty rows)
df['cleaned_text'] = df['cleaned_text'].fillna("")
# We will analyze only articles with a meaningful amount of text
df_analysis = df[df['word_count'] > 50].copy()
print(f"Loaded {len(df_analysis)} articles with text for analysis.")



print("\nStarting Sentiment Analysis...")
try:
    sid = SentimentIntensityAnalyzer()
except LookupError:
    print("VADER lexicon not found. Please run: import nltk; nltk.download('vader_lexicon')")
    exit()
    
# Apply VADER to get sentiment scores
df_analysis['sentiment_scores'] = df_analysis['cleaned_text'].apply(lambda x: sid.polarity_scores(x))
# Extract the 'compound' score, which is a single-number summary (-1 to +1)
df_analysis['sentiment_compound'] = df_analysis['sentiment_scores'].apply(lambda s: s['compound'])

# --- Visualization: Sentiment Distribution ---
print("Creating sentiment visualization...")
plt.figure(figsize=(12, 7))
sns.histplot(df_analysis, x='sentiment_compound', hue='label', multiple='stack', bins=30, palette='coolwarm')
plt.title('Distribution of Sentiment Scores by Quality Label', fontsize=16)
plt.xlabel('Sentiment Compound Score (-1=Neg, 1=Pos)', fontsize=12)
plt.ylabel('Number of Articles', fontsize=12)
plt.axvline(0, color='black', linestyle='--', linewidth=1) # Add a line at 0 (neutral)
plt.savefig('visualizations/sentiment_distribution.png')
print("Saved: visualizations/sentiment_distribution.png")
plt.close()



print("\nStarting Named Entity Recognition (NER)...")
try:
    nlp = spacy.load('en_core_web_sm')
except OSError:
    print("Error: spaCy model 'en_core_web_sm' not found.")
    print("Please run this in your terminal: python -m spacy download en_core_web_sm")
    exit()

all_entities = []
# Process texts using nlp.pipe for efficiency
# We only care about entities, so disable other parts of the pipeline
for doc in nlp.pipe(df_analysis['cleaned_text'], disable=['parser', 'lemmatizer']):
    # We are interested in Organizations (ORG) and People (PERSON)
    for ent in doc.ents:
        if ent.label_ in ['ORG', 'PERSON', 'GPE']: # GPE = Geopolitical (e.g., countries)
            # Add the text, cleaned of leading/trailing spaces
            all_entities.append(ent.text.strip())

# Get the most common entities
entity_counts = Counter(all_entities)
top_25_entities = pd.DataFrame(entity_counts.most_common(25), columns=['Entity', 'Count'])

# --- Visualization: Top 25 Entities Bar Chart ---
print("Creating NER visualization...")
plt.figure(figsize=(12, 10))
sns.barplot(data=top_25_entities, x='Count', y='Entity', palette='viridis')
plt.title('Top 25 Most Common Entities (People, Orgs, Places)', fontsize=16)
plt.xlabel('Count', fontsize=12)
plt.ylabel('Entity', fontsize=12)
plt.tight_layout()
plt.savefig('visualizations/top_25_entities.png')
print("Saved: visualizations/top_25_entities.png")
plt.close()



print("\nStarting Topic Modeling...")
n_topics = 5 # Let's find 5 main topics

# LDA works on word counts, not TF-IDF, so we use CountVectorizer
lda_vectorizer = CountVectorizer(stop_words='english', max_features=1000, max_df=0.8, min_df=5)
X_lda = lda_vectorizer.fit_transform(df_analysis['cleaned_text'])

# Create and fit the LDA model
lda_model = LatentDirichletAllocation(n_components=n_topics, random_state=42, n_jobs=-1)
lda_model.fit(X_lda)

feature_names = lda_vectorizer.get_feature_names_out()

# --- Visualization: Word Clouds for Each Topic ---
print("Creating topic model word clouds...")
wordcloud = WordCloud(width=1000, height=500, background_color='white')

for i, topic in enumerate(lda_model.components_):
    # Get the top 50 words for the topic
    topic_words = {feature_names[idx]: score for idx, score in enumerate(topic)}
    top_50_topic_words = dict(Counter(topic_words).most_common(50))

    # Generate word cloud
    wc = wordcloud.generate_from_frequencies(top_50_topic_words)
    
    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation='bilinear')
    plt.title(f'Topic {i+1}', fontsize=20)
    plt.axis('off')
    plt.savefig(f'visualizations/topic_{i+1}_wordcloud.png')
    plt.close()

print(f"Saved 5 topic word clouds to 'visualizations/'")



# Merge the sentiment scores back into the original dataframe
df = df.join(df_analysis[['sentiment_compound']])

# Save the final, enriched CSV
df.to_csv('features_advanced.csv', index=False)
print(f"\nSuccessfully saved all new features to 'features_advanced.csv'")
print("Analysis complete.")