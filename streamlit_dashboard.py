import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import matplotlib.font_manager
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(layout="wide", page_title="Review Sentiment Dashboard")

# Using the absolute paths provided by the user for DATA and REPORT.
# MODELS_DIR remains relative, assuming it is in the project root.
MODELS_DIR = 'trained_models'
REPORT_PATH = 'C:/Users/venka/review_sentiment_project/model_performance_report.txt'
DATA_PATH = 'C:/Users/venka/Downloads/reviews_dataset.csv'

if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)

@st.cache_resource
def setup_nltk():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    
    return WordNetLemmatizer(), set(stopwords.words('english'))

lemmatizer, stop_words = setup_nltk()

def text_preprocessing(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    
    tokens = text.split()
    processed_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]
    
    return ' '.join(processed_tokens)

def map_rating_to_sentiment(rating):
    if rating >= 4:
        return 'Positive'
    else:
        return 'Negative'

@st.cache_data
def load_data_and_preprocess(file_path):
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
    except FileNotFoundError:
        st.error(f"Error: Dataset not found at {file_path}. Please ensure the file path is correct.")
        return pd.DataFrame()

    df['title'] = df['title'].fillna('')
    df['review'] = df['review'].fillna('')
    df['full_text'] = df['title'] + ' ' + df['review']

    df.dropna(subset=['rating'], inplace=True)
    df['rating'] = df['rating'].astype(int)

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df.dropna(subset=['date'], inplace=True)
    
    df['sentiment'] = df['rating'].apply(map_rating_to_sentiment)
    
    df['cleaned_text'] = df['full_text'].apply(text_preprocessing)
    
    df = df[df['cleaned_text'].astype(bool)]
    
    return df

# UPDATED: Added explicit error handling to show which file is missing.
def load_model_and_vectorizer(model_path, vectorizer_path):
    model, vectorizer = None, None
    
    # Try loading vectorizer first and report its path if missing
    try:
        vectorizer = joblib.load(vectorizer_path)
    except FileNotFoundError:
        st.error(f"FATAL ERROR: Vectorizer Missing. The TF-IDF vectorizer was not found at `{vectorizer_path}`. Please ensure Phase 2 was run successfully.")
        return None, None
        
    # Try loading model and report its path if missing
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        # NOTE: This error now correctly shows the expected 'random_forest' path if the report is parsed correctly.
        st.error(f"FATAL ERROR: Model Missing. The best model file was not found at `{model_path}`. Please check the file name and location in the 'trained_models' directory.")
        return None, None
        
    return model, vectorizer

@st.cache_resource
def load_resources():
    df_cleaned = load_data_and_preprocess(DATA_PATH)
    
    # Default fallback model name if the report can't be read
    best_model_suffix = "logistic_regression" 
    final_model_name = "Logistic Regression"
    
    report_content = "Model performance report (model_performance_report.txt) not found. Please run Phase 2."
    model_suffix_from_report = None
    
    try:
        # Load the report content
        with open(REPORT_PATH, 'r') as f:
            report_content = f.read()
            
        # Parse report to get the authoritative model name
        if "The best performing model based on F1-Macro score is: " in report_content:
            name_line = [line for line in report_content.split('\n') if "The best performing model based on F1-Macro score is: " in line][0]
            final_model_name_from_report = name_line.split(':')[1].split('(')[0].strip()
            
            # Convert the report name (e.g., "Random Forest") back to the file suffix (e.g., "random_forest")
            model_suffix_from_report = final_model_name_from_report.lower().replace(" ", "_")
            final_model_name = final_model_name_from_report
            
    except FileNotFoundError:
        pass
        
    # Determine the model file suffix to load. Prioritize the report's conclusion.
    best_model_suffix = model_suffix_from_report if model_suffix_from_report else "logistic_regression"
    
    # Construct the exact file paths
    model_path = os.path.join(MODELS_DIR, f'best_sentiment_model_{best_model_suffix}.joblib')
    vectorizer_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
    
    model, vectorizer = load_model_and_vectorizer(model_path, vectorizer_path)
        
    return df_cleaned, model, vectorizer, report_content, final_model_name

def predict_sentiment(text, model, vectorizer):
    if not model or not vectorizer:
        return "Model Error (Load Failure)", 0.0

    cleaned_text = text_preprocessing(text)

    try:
        text_vector = vectorizer.transform([cleaned_text])
        if text_vector.shape[1] == 0:
            return "No vocabulary match", 0.0

        prediction_label = model.predict(text_vector)[0]
        
        proba = model.predict_proba(text_vector)
        
        # Determine the class index based on the predicted label
        class_index = list(model.classes_).index(prediction_label)
        prediction_text = prediction_label

        confidence = proba[0][class_index]
    
        return prediction_text, confidence
    except Exception as e:
        # Catch any prediction errors, like class label mismatch or model issue
        return f"Prediction Error: {str(e)}", 0.0


df_cleaned, model, vectorizer, report_content, best_model_name = load_resources()

st.title("Customer Review Sentiment Analysis Dashboard")
st.markdown(f"A deployment of the best-performing text classification model (`{best_model_name}`) for real-time sentiment prediction and EDA visualization.")
st.divider()

col1, col2 = st.columns([1, 2])

with col1:
    st.header("Real-Time Prediction")
    
    user_input = st.text_area("Enter a customer review here:", "The product is fast and the interface is intuitive, but customer support was very slow to respond.", height=150)
    
    if st.button("Analyze Sentiment"):
        if user_input and model and vectorizer:
            prediction, confidence = predict_sentiment(user_input, model, vectorizer)
            
            if prediction == 'Positive':
                color = 'green'
                icon = '✅'
            elif prediction == 'Negative':
                color = 'red'
                icon = '❌'
            else:
                color = 'gray'
                icon = '❓'
            
            st.markdown(f"### Prediction: <span style='color:{color};'>{icon} {prediction}</span>", unsafe_allow_html=True)
            if confidence > 0.0:
                st.metric("Confidence", f"{confidence:.2%}")
        elif not model:
            # Changed the warning message to point to the new red error
            st.warning("Prediction is unavailable because the model or vectorizer could not be loaded. Please check the **FATAL ERROR** message above.")
            
    st.divider()
    
    st.subheader("Model Performance Summary")
    st.text(report_content)


with col2:
    if not df_cleaned.empty:
        st.header("Exploratory Data Analysis (EDA) Insights")
        
        tab1, tab2, tab3, tab4 = st.tabs(["Sentiment Distribution", "Review Ratings", "Review Lengths", "Rating Trend Over Time"])

        with tab1:
            st.subheader("Sentiment Count")
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.countplot(x='sentiment', data=df_cleaned, palette={'Positive': 'green', 'Negative': 'red'}, ax=ax, hue='sentiment', legend=False)
            ax.set_title('Sentiment Distribution of Reviews')
            ax.set_xlabel('Sentiment Class')
            ax.set_ylabel('Number of Reviews')
            st.pyplot(fig)
            plt.close(fig)

        with tab2:
            st.subheader("Review Ratings Distribution (1 to 5 Stars)")
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.countplot(x='rating', data=df_cleaned, palette='viridis', ax=ax, hue='rating', legend=False)
            ax.set_title('Distribution of Review Ratings (1 to 5 Stars)')
            ax.set_xlabel('Rating (Stars)')
            ax.set_ylabel('Number of Reviews')
            st.pyplot(fig)
            plt.close(fig)

        with tab3:
            st.subheader("Review Length Distribution")
            
            df_cleaned['review_word_count'] = df_cleaned['cleaned_text'].apply(lambda x: len(x.split()))
            
            fig_hist, ax_hist = plt.subplots(figsize=(8, 6))
            sns.histplot(data=df_cleaned, x='review_word_count', hue='sentiment', 
                         palette={'Positive': 'green', 'Negative': 'red'}, 
                         kde=True, bins=30, ax=ax_hist, legend=True)
            ax_hist.set_title('Distribution of Review Word Count by Sentiment')
            ax_hist.set_xlabel('Review Word Count (Post-Cleaning)')
            ax_hist.set_ylabel('Frequency')
            st.pyplot(fig_hist)
            plt.close(fig_hist)

        with tab4:
            st.subheader("Average Rating Trend Over Time (Monthly)")

            df_time = df_cleaned.dropna(subset=['date']).copy()

            if not df_time.empty:
                df_time['review_month'] = df_time['date'].dt.to_period('M')
                average_rating_over_time = df_time.groupby('review_month')['rating'].mean().reset_index()
                average_rating_over_time['review_month'] = average_rating_over_time['review_month'].astype(str)

                fig_line, ax_line = plt.subplots(figsize=(10, 5))
                sns.lineplot(x='review_month', y='rating', data=average_rating_over_time, marker='o', color='teal', ax=ax_line)
                ax_line.set_title('Average Rating Trend Over Time (Monthly)')
                ax_line.set_xlabel('Review Month')
                ax_line.set_ylabel('Average Rating')
                ax_line.tick_params(axis='x', rotation=45)
                ax_line.grid(True, linestyle='--', alpha=0.6)
                st.pyplot(fig_line)
                plt.close(fig_line)
            else:
                st.info("Not enough valid date data to plot the rating trend.")
            
    else:
        st.error("Cannot display visualizations as the dataset failed to load or is empty.")
