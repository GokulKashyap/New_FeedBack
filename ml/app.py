from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import joblib
import pandas as pd
from selenium import webdriver
from time import sleep
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
import warnings
import undetected_chromedriver as uc
from flask_cors import CORS
import spacy
from transformers import AutoTokenizer, AutoModel
from transformers import T5Tokenizer, T5ForConditionalGeneration
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from statistics import mode
from dotenv import load_dotenv
import os
from datetime import datetime, timezone
import pymongo
from bson import ObjectId
import re
from urllib.parse import urlparse
load_dotenv()
app = Flask(__name__)
CORS(app)
warnings.filterwarnings("ignore", category=ResourceWarning)

# ------------------ LOCAL T5 SUMMARIZER ------------------
t5_tokenizer = T5Tokenizer.from_pretrained("t5-small")
t5_model = T5ForConditionalGeneration.from_pretrained("t5-small")


# ------------------ MongoDB ------------------
mongo_client = pymongo.MongoClient("mongodb://localhost:27017/")
db = mongo_client["Feedback_Analysis"]
search_history = db["searchhistories"]

# ------------------ NLP Models ------------------
nlp = spacy.load("en_core_web_sm")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
bert_model = AutoModel.from_pretrained("bert-base-uncased")

# ------------------ JSON FIX ------------------
def make_json_serializable(data):
    if isinstance(data, dict):
        return {k: make_json_serializable(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [make_json_serializable(i) for i in data]
    elif isinstance(data, ObjectId):
        return str(data)
    elif isinstance(data, datetime):
        return data.isoformat()
    elif isinstance(data, (np.integer, np.floating)):
        return data.item()
    else:
        return data


def clean_amazon_url(url):
    try:
        # Extract ASIN (10-digit product ID)
        asin_match = re.search(r"/([A-Z0-9]{10})(?:[/?]|$)", url)
        if asin_match:
            asin = asin_match.group(1)
            return f"https://www.amazon.in/dp/{asin}"
        return url
    except:
        return url

# ------------------ CACHE CHECK ------------------
def check_cached_results(product_url):
    cached_result = search_history.find_one(
        {
            "searchUrl": product_url,
            "status": {"$exists": True},      # ensure correct schema
            "reviews": {"$exists": True},     # ensure correct schema
            "summary": {"$exists": True}      # ensure correct schema
        },
        sort=[("timestamp", pymongo.DESCENDING)],
        projection={"_id": 0}
    )

    if cached_result:
        return make_json_serializable(cached_result)

    return None


# ------------------ SIMPLE LOCAL SUMMARY ------------------
def generate_review_summary(reviews):
    reviews = [r.strip() for r in reviews if isinstance(r, str) and r.strip()]

    if not reviews:
        return "No review content available for summary."

    combined = " ".join(reviews)

    # T5 requires prefix: "summarize: "
    text = "summarize: " + combined

    inputs = t5_tokenizer.encode(
        text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    summary_ids = t5_model.generate(
        inputs,
        max_length=120,
        min_length=40,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )

    return t5_tokenizer.decode(summary_ids[0], skip_special_tokens=True)


# ------------------ KEY PHRASES ------------------
def extract_noun_phrases(text):
    doc = nlp(text)
    return [chunk.text for chunk in doc.noun_chunks]

def get_bert_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        outputs = bert_model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

def extract_keyphrases(text, top_n=5):
    text = text.strip()
    if not text:
        return []

    noun_phrases = extract_noun_phrases(text)
    if not noun_phrases:
        return []

    doc_embedding = get_bert_embedding(text)
    phrase_embeddings = [get_bert_embedding(phrase) for phrase in noun_phrases]
    similarities = [cosine_similarity([doc_embedding], [pe])[0][0] for pe in phrase_embeddings]

    top_indices = np.argsort(similarities)[-top_n:][::-1]
    return [noun_phrases[i] for i in top_indices]

# ------------------ MODEL ------------------
class SentimentModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SentimentModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.fc2(x)

def load_model(
    model_path="sentiment_model.pth",
    tfidf_path="tfidf_vectorizer.pkl",
    label_encoder_path="label_encoder.pkl",
):
    input_dim = 4140
    hidden_dim = 128
    output_dim = 3
    model = SentimentModel(input_dim, hidden_dim, output_dim)
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu"), weights_only=True))
    model.eval()

    tfidf_vectorizer = joblib.load(tfidf_path)
    label_encoder = joblib.load(label_encoder_path)
    return model, tfidf_vectorizer, label_encoder

model, tfidf_vectorizer, label_encoder = load_model()

# ------------------ BROWSER ------------------
def setup_browser(headless=True, profile_dir=None, proxy=None):
    options = uc.ChromeOptions()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("--disable-blink-features=AutomationControlled")

    UA = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )
    options.add_argument(f"--user-agent={UA}")

    if profile_dir:
        options.add_argument(f"--user-data-dir={profile_dir}")
    if proxy:
        options.add_argument(f"--proxy-server={proxy}")

    return uc.Chrome(options=options)

# ------------------ SCRAPING ------------------
def get_amazon_reviews(browser, url):
    reviews = {"review_text": [], "rating": [], "review_title": []}
    browser.get(url)
    sleep(3)

    try:
        for _ in range(3):
            review_elements = browser.find_elements(By.CSS_SELECTOR, 'span[data-hook="review-body"]')
            rating_elements = browser.find_elements(By.CLASS_NAME, "review-rating")
            title_elements = browser.find_elements(By.CSS_SELECTOR, 'a[data-hook="review-title"]')

            for r in review_elements:
                reviews["review_text"].append(r.text.strip())

            for rating in rating_elements:
                rating_text = rating.get_attribute("textContent").replace(" out of 5 stars", "")
                try:
                    reviews["rating"].append(float(rating_text))
                except:
                    reviews["rating"].append(None)

            for t in title_elements:
                reviews["review_title"].append(t.text.strip())

    except:
        pass

    return normalize_reviews(reviews)

def get_flipkart_reviews(browser, url):
    reviews = {"review_text": [], "rating": [], "review_title": []}
    browser.get(url)
    sleep(3)

    try:
        wait = WebDriverWait(browser, 20)

        try:
            btn = wait.until(
                EC.element_to_be_clickable(
                    (By.XPATH, '//div[@class="_23J90q RcXBOT"]/span[contains(text(),"All")]')
                )
            )
            btn.click()
            sleep(3)
        except:
            link = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "div.col.pPAw9M a")))
            browser.get(link.get_attribute("href"))
            sleep(3)

        for _ in range(2):
            blocks = browser.find_elements(By.CLASS_NAME, "ZmyHeo")
            for r in blocks:
                try:
                    reviews["review_text"].append(
                        r.find_element(By.CSS_SELECTOR, "div div").text.strip()
                    )
                except:
                    pass

            rating_blocks = browser.find_elements(By.CLASS_NAME, "XQDdHH")
            for r in rating_blocks:
                try:
                    reviews["rating"].append(float(r.text.split()[0]))
                except:
                    reviews["rating"].append(None)

            titles = browser.find_elements(By.CSS_SELECTOR, "p.z9E0IG")
            for t in titles:
                reviews["review_title"].append(t.text.strip())

            try:
                next_btn = wait.until(
                    EC.element_to_be_clickable(
                        (By.XPATH, '//a[@class="_9QVEpD"]/span[contains(text(),"Next")]')
                    )
                )
                next_btn.click()
                sleep(3)
            except:
                break

    except:
        pass

    return normalize_reviews(reviews)

def normalize_reviews(reviews):
    n = min(
        len(reviews["review_text"]),
        len(reviews["rating"]),
        len(reviews["review_title"]),
    )
    return {
        "review_text": reviews["review_text"][:n],
        "rating": reviews["rating"][:n],
        "review_title": reviews["review_title"][:n],
    }

def get_reviews_ratings(browser, url):
    if "amazon" in url.lower():
        return get_amazon_reviews(browser, url)
    elif "flipkart" in url.lower():
        return get_flipkart_reviews(browser, url)
    else:
        raise ValueError("Unsupported website")

# ------------------ SENTIMENT ------------------
def apply_sentiment_analysis(df, model, tfidf_vectorizer, label_encoder):
    features = tfidf_vectorizer.transform(df["review_text"])
    tensor = torch.tensor(features.toarray(), dtype=torch.float32)

    with torch.no_grad():
        outputs = model(tensor)
        _, preds = torch.max(outputs, 1)

    sentiments = label_encoder.inverse_transform(preds.numpy())
    df["predicted_sentiment"] = sentiments
    return df, mode(sentiments)

# ------------------ MAIN ROUTE ------------------
@app.route("/scrape", methods=["POST"])
def scrape():
    data = request.json
    product_url = clean_amazon_url(data.get("productUrl", ""))


    if not product_url:
        return jsonify({"status": "error", "message": "No product URL provided"}), 400

    try:
        # 1. Try cache
        cached = check_cached_results(product_url)
        if cached:
            cached["cached"] = True
            return jsonify(cached)

        # 2. Scrape fresh
        browser = setup_browser()
        reviews = get_reviews_ratings(browser, product_url)
        df = pd.DataFrame(reviews)

        if df.empty:
            response_data = {
                "status": "warning",
                "message": "No reviews found",
                "reviews": [],
                "total_reviews": 0,
                "overall_sentiment": None,
                "keyphrases": [],
                "summary": "",
                "searchUrl": product_url,
                "timestamp": datetime.now(timezone.utc),
            }
            # still store in DB to avoid re-scraping same bad URL
            search_history.insert_one(response_data.copy())
            return jsonify(make_json_serializable(response_data))

        top_reviews = df.head(7)
        merged_text = " ".join(top_reviews["review_text"].tolist())
        keyphrases = extract_keyphrases(merged_text, top_n=10)

        df["review_text"] = df["review_text"].fillna("")
        df = df[df["review_text"].str.strip().str.len() > 0]

        df, overall_sentiment = apply_sentiment_analysis(
            df, model, tfidf_vectorizer, label_encoder
        )
        results = df.to_dict(orient="records")

        # Local safe summary (no HF)
        summary = generate_review_summary(top_reviews["review_text"].tolist())


        response_data = {
            "status": "success",
            "reviews": results,
            "total_reviews": len(results),
            "keyphrases": keyphrases,
            "overall_sentiment": str(overall_sentiment),
            "summary": summary,
            "message": f"Successfully analyzed {len(results)} reviews",
            "searchUrl": product_url,
            "timestamp": datetime.now(timezone.utc),
        }

        mongo_copy = response_data.copy()
        search_history.insert_one(mongo_copy)

        return jsonify(make_json_serializable(response_data))

    except Exception as e:
        import traceback
        print("🔥 INTERNAL ERROR:")
        traceback.print_exc()
        return jsonify(
            {
                "status": "error",
                "message": "Failed to process reviews.",
                "error_details": str(e),
            }
        ), 500
    finally:
        if "browser" in locals():
            browser.quit()

if __name__ == "__main__":
    app.run(debug=False, port=5000)
