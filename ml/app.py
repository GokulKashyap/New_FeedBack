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
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from statistics import mode
import requests
from dotenv import load_dotenv
import os
from datetime import datetime, timedelta
import pymongo
from datetime import datetime, timedelta, timezone
load_dotenv()
app = Flask(__name__)
CORS(app) 
warnings.filterwarnings("ignore", category=ResourceWarning)

# MongoDB Connection
mongo_client = pymongo.MongoClient("mongodb://localhost:27017/")
db = mongo_client["Feedback_Analysis"]
search_history = db["searchhistories"]

nlp = spacy.load("en_core_web_sm")  
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
bert_model = AutoModel.from_pretrained("bert-base-uncased")

API_TOKEN = os.getenv("HF_API_TOKEN")
API_URL = os.getenv("API_URL")
headers = {"Authorization": f"Bearer {API_TOKEN}"}

from bson import ObjectId
def make_json_serializable(data):
    if isinstance(data, dict):
        return {k: make_json_serializable(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [make_json_serializable(i) for i in data]
    elif isinstance(data, ObjectId):
        return str(data)
    elif isinstance(data, datetime):
        return data.isoformat()
    else:
        return data


def check_cached_results(product_url):
    cached_result = search_history.find_one(
        {"searchUrl": product_url}, sort=[("timestamp", pymongo.DESCENDING)]
    )

    if cached_result:
        safe_cached = make_json_serializable(cached_result)
        return jsonify({
            "status": "success",
            "message": "Retrieved from cache",
            "cached": True,
            **safe_cached
        })
    return None


# def generate_review_summary(reviews):
#     try:
#         combined_reviews = " ".join(reviews)
#         review_word_count = len(combined_reviews.split())  
#         max_length = min(150, review_word_count // 2)
#         min_length = max(40, max_length // 2)

#         if len(combined_reviews.split()) > 1024:
#             combined_reviews = " ".join(combined_reviews.split()[:1024])
#         payload = {
#             "inputs": combined_reviews,
#             "parameters": {
#                 "min_length": min_length,
#                 "max_length": max_length,
#                 "do_sample": False,
#             },
#         }
#         response = requests.post(API_URL, headers=headers, json=payload)
#         print("🔍 Summary API status:", response.status_code)
#         print("🔍 Summary response:", response.text[:300])
#         summary = response.json()[0]["summary_text"]
#         if response.status_code == 200:
#             return summary
#         else:
#             return "Unable to create summary"
#     except Exception as e:
#         print(f"Error generating summary: {str(e)}")
#         return "Unable to create summary"


def generate_review_summary(reviews):
    try:
        combined_reviews = " ".join(reviews).strip()
        if not combined_reviews:
            return "No review content available for summary."

        # Break into manageable chunks (300 words each)
        words = combined_reviews.split()
        chunks = [" ".join(words[i:i+300]) for i in range(0, len(words), 300)]

        summaries = []
        for chunk in chunks[:3]:  # limit to first 3 chunks for speed
            payload = {
                "inputs": chunk,
                "parameters": {
                    "min_length": 30,
                    "max_length": 80,
                    "do_sample": False
                },
            }
            response = requests.post(API_URL, headers=headers, json=payload)
            if response.status_code == 200 and isinstance(response.json(), list):
                summaries.append(response.json()[0]["summary_text"])
            else:
                print("⚠️ Partial summary skipped:", response.text[:100])

        # If we have partial summaries, combine them into a final summary
        if summaries:
            merged_text = " ".join(summaries)
            payload = {
                "inputs": merged_text,
                "parameters": {"min_length": 40, "max_length": 120, "do_sample": False},
            }
            final_resp = requests.post(API_URL, headers=headers, json=payload)
            if final_resp.status_code == 200 and isinstance(final_resp.json(), list):
                return final_resp.json()[0]["summary_text"]
            else:
                return merged_text  # fallback: merged short summaries

        return "Unable to create summary"

    except Exception as e:
        print(f"Error generating summary: {str(e)}")
        return "Unable to create summary"


def extract_noun_phrases(text):
    doc = nlp(text)
    noun_phrases = []
    for chunk in doc.noun_chunks:
        noun_phrases.append(chunk.text)
    return noun_phrases


def get_bert_embedding(text):
    inputs = tokenizer(
        text, return_tensors="pt", padding=True, truncation=True, max_length=512
    )
    with torch.no_grad():
        outputs = bert_model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()


# def extract_keyphrases(text, top_n=5):
#     noun_phrases = extract_noun_phrases(text)
#     if not noun_phrases:
#         return []
#     doc_embedding = get_bert_embedding(text)
#     phrase_embeddings = [get_bert_embedding(phrase) for phrase in noun_phrases]
    


def extract_keyphrases(text, top_n=5):
    text = text.strip()
    if not text:
        print("No text provided for keyphrases.")
        return []

    noun_phrases = extract_noun_phrases(text)
    print("Noun phrases extracted:", noun_phrases)
    if not noun_phrases:
        return []

    try:
        doc_embedding = get_bert_embedding(text)
        phrase_embeddings = [get_bert_embedding(phrase) for phrase in noun_phrases]
        similarities = [cosine_similarity([doc_embedding], [pe])[0][0] for pe in phrase_embeddings]
        # pick top_n phrases by similarity
        top_indices = np.argsort(similarities)[-top_n:][::-1]
        top_phrases = [noun_phrases[i] for i in top_indices]
        print("Top keyphrases:", top_phrases)
        return top_phrases
    except Exception as e:
        print("Error in keyphrase extraction:", e)
        return []



class SentimentModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SentimentModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def load_model(
    model_path="sentiment_model.pth",
    tfidf_path="tfidf_vectorizer.pkl",
    label_encoder_path="label_encoder.pkl",
):
    input_dim = 4140
    hidden_dim = 128
    output_dim = 3
    model = SentimentModel(input_dim, hidden_dim, output_dim)
    model.load_state_dict(
        torch.load(model_path, map_location=torch.device("cpu"), weights_only=True)
    )
    model.eval()
    tfidf_vectorizer = joblib.load(tfidf_path)
    label_encoder = joblib.load(label_encoder_path)
    return model, tfidf_vectorizer, label_encoder


# def setup_browser():
#     options = uc.ChromeOptions()
#     options.add_argument("--headless")
#     options.add_argument("--disable-gpu")
#     options.add_argument("--disable-dev-shm-usage")
#     options.add_argument("--no-sandbox")
#     options.add_argument("--window-size=1920,1080")
#     options.add_argument(
#         "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
#     )
#     return uc.Chrome(options=options)


# ------------------ Enhanced browser setup ------------------
def setup_browser(headless=True, profile_dir=None, proxy=None):
    """
    Returns an undetected_chromedriver.Chrome instance.
    - headless: set False while debugging (recommended).
    - profile_dir: path to Chrome user-data-dir to reuse cookies (optional).
    - proxy: "host:port" string (optional).
    """
    import undetected_chromedriver as uc
    options = uc.ChromeOptions()

    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1920,1080")

    # explicit real User-Agent (important)
    UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    options.add_argument(f'--user-agent={UA}')

    # reduce automation flags
    options.add_argument('--disable-blink-features=AutomationControlled')

    # reuse an existing chrome profile? (helps keep cookies and bypass consent)
    if profile_dir:
        # profile_dir should be a path, e.g. "/tmp/chrome_profile"
        options.add_argument(f'--user-data-dir={profile_dir}')

    # proxy if provided
    if proxy:
        options.add_argument(f'--proxy-server={proxy}')

    try:
        return uc.Chrome(options=options)
    except Exception as e:
        print("Error starting undetected_chromedriver:", e)
        # fallback to default uc
        return uc.Chrome()



def get_amazon_reviews(browser, url):
    reviews = {"review_text": [], "rating": [], "review_title": []}
    browser.get(url)
    sleep(3)

    try:
        for _ in range(3):
            review_elements = browser.find_elements(
                By.CSS_SELECTOR, 'span[data-hook="review-body"]'
            )
            rating_elements = browser.find_elements(By.CLASS_NAME, "review-rating")
            title_elements = browser.find_elements(
                By.CSS_SELECTOR, 'a[data-hook="review-title"]'
            )

            for review in review_elements:
                reviews["review_text"].append(review.text.strip())

            for rating in rating_elements:
                rating_text = rating.get_attribute("textContent").replace(
                    " out of 5 stars", ""
                )
                try:
                    reviews["rating"].append(float(rating_text))
                except ValueError:
                    reviews["rating"].append(None)

            for title in title_elements:
                reviews["review_title"].append(title.text.strip())

    except Exception as e:
        print(f"Scraping stopped: {e}")

    return normalize_reviews(reviews)






# def get_amazon_reviews(browser, url):
#     from selenium.webdriver.common.by import By
#     from selenium.webdriver.support.ui import WebDriverWait
#     from selenium.webdriver.support import expected_conditions as EC
#     import re
#     import time
#     print("🟡 Amazon scraping started for:", url)
#     reviews = {"review_text": [], "rating": [], "review_title": []}

#     try:
#         # Extract ASIN from URL
#         asin_match = re.search(r"/dp/([A-Z0-9]{10})", url)
#         if not asin_match:
#             print("ASIN not found in URL")
#             return normalize_reviews(reviews)

#         asin = asin_match.group(1)
#         base_url = f"https://www.amazon.in/product-reviews/{asin}/"

#         browser.get(base_url)
#         time.sleep(3)

#         wait = WebDriverWait(browser, 10)

#         for page in range(3):  # scrape 3 pages
#             try:
#                 wait.until(EC.presence_of_element_located((By.XPATH, "//div[@data-hook='review']")))
#             except:
#                 print("No reviews found on page", page + 1)
#                 break

#             review_blocks = browser.find_elements(By.XPATH, "//div[@data-hook='review']")
#             for block in review_blocks:
#                 # Title
#                 try:
#                     try:
#                         title = block.find_element(By.CSS_SELECTOR, 'a[data-hook="review-title"]').text.strip()
#                     except:
#                         title = block.find_element(By.CSS_SELECTOR, 'span.cr-original-review-content').text.strip()
#                 except:
#                     title = ""
#                 reviews["review_title"].append(title)

#                 # Rating
#                 try:
#                     try:
#                         star = block.find_element(By.CSS_SELECTOR, 'i[data-hook="review-star-rating"] span').text.strip()
#                     except:
#                         star = block.find_element(By.CSS_SELECTOR, 'i[data-hook="cmps-review-star-rating"] span').text.strip()
#                     rating = float(star.split()[0])
#                 except:
#                     rating = None
#                 reviews["rating"].append(rating)

#                 # Review body
#                 try:
#                     try:
#                         body = block.find_element(By.CSS_SELECTOR, 'span[data-hook="review-body"]').text.strip()
#                     except:
#                         body = block.find_element(By.CSS_SELECTOR, 'span.review-text-content').text.strip()
#                 except:
#                     body = ""
#                 reviews["review_text"].append(body)

#             # Next page
#             try:
#                 next_btn = browser.find_element(By.CSS_SELECTOR, "li.a-last a")
#                 browser.execute_script("arguments[0].scrollIntoView();", next_btn)
#                 time.sleep(2)
#                 next_btn.click()
#                 time.sleep(3)
#             except:
#                 print("No next page found after page", page + 1)
#                 break

#     except Exception as e:
#         print(f"Amazon scraping error: {e}")

#     return normalize_reviews(reviews)



def get_flipkart_reviews(browser, url):
    print("🟡 Flipkart scraping started for:", url)
    reviews = {"review_text": [], "rating": [], "review_title": []}
    browser.get(url)
    sleep(3)

    try:
        wait = WebDriverWait(browser, 20)

        try:
            all_reviews_button = wait.until(
                EC.element_to_be_clickable(
                    (
                        By.XPATH,
                        '//div[@class="_23J90q RcXBOT"]/span[contains(text(),"All")]',
                    )
                )
            )
            all_reviews_button.click()
            sleep(3)
        except:
            all_reviews_link = wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, "div.col.pPAw9M a"))
            )
            review_url = all_reviews_link.get_attribute("href")
            browser.get(review_url)
            sleep(3)

        for _ in range(2):
            review_elements = browser.find_elements(By.CLASS_NAME, "ZmyHeo")
            for review in review_elements:
                try:
                    review_text = review.find_element(
                        By.CSS_SELECTOR, "div div"
                    ).text.strip()
                    reviews["review_text"].append(review_text)
                except:
                    continue

            rating_elements = browser.find_elements(By.CLASS_NAME, "XQDdHH")
            for rating in rating_elements:
                try:
                    rating_value = float(rating.text.split()[0])
                    reviews["rating"].append(rating_value)
                except:
                    reviews["rating"].append(None)

            title_elements = browser.find_elements(By.CSS_SELECTOR, "p.z9E0IG")
            for title in title_elements:
                reviews["review_title"].append(title.text.strip())

            try:
                next_button = wait.until(
                    EC.element_to_be_clickable(
                        (
                            By.XPATH,
                            '//a[@class="_9QVEpD"]/span[contains(text(),"Next")]',
                        )
                    )
                )
                browser.execute_script("arguments[0].scrollIntoView();", next_button)
                sleep(2)
                next_button.click()
                sleep(3)
            except:
                break

    except Exception as e:
        print(f"Scraping stopped: {e}")

    return normalize_reviews(reviews)


def normalize_reviews(reviews):
    min_length = min(
        len(reviews["review_text"]),
        len(reviews["rating"]),
        len(reviews["review_title"]),
    )
    reviews["review_text"] = reviews["review_text"][:min_length]
    reviews["rating"] = reviews["rating"][:min_length]
    reviews["review_title"] = reviews["review_title"][:min_length]
    return reviews


def get_reviews_ratings(browser, url):
    if "amazon" in url.lower():
        return get_amazon_reviews(browser, url)
    elif "flipkart" in url.lower():
        return get_flipkart_reviews(browser, url)
    else:
        raise ValueError("Unsupported website. Only Amazon and Flipkart are supported.")


def apply_sentiment_analysis(reviews_df, model, tfidf_vectorizer, label_encoder):
    review_features = tfidf_vectorizer.transform(reviews_df["review_text"])
    review_tensor = torch.tensor(review_features.toarray(), dtype=torch.float32)

    with torch.no_grad():
        predictions = model(review_tensor)
        _, predicted_labels = torch.max(predictions, 1)

    predicted_sentiments = label_encoder.inverse_transform(predicted_labels.numpy())
    reviews_df["predicted_sentiment"] = predicted_sentiments
    overall_sentiment = mode(predicted_sentiments)
    return reviews_df, overall_sentiment


model, tfidf_vectorizer, label_encoder = load_model()


@app.route("/scrape", methods=["POST"])
def scrape():   
    data = request.json 
    product_url = data.get("productUrl")

    if not product_url:
        return jsonify({"status": "error", "message": "No product URL provided"}), 400

    try:
        # Check cache first
        cached_results = check_cached_results(product_url)
        if cached_results:
            return jsonify(
                {
                    "status": "success",
                    "message": "Retrieved from cache",
                    "cached": True,
                    **cached_results,
                }
            )

        browser = setup_browser()
        reviews = get_reviews_ratings(browser, product_url)
        reviews_df = pd.DataFrame(reviews)

        if reviews_df.empty:
            return jsonify(
                {
                    "status": "warning",
                    "message": "No reviews found",
                    "reviews": [],
                    "total_reviews": 0,
                    "overall_sentiment": None,
                    "keyphrases": [],
                    "summary": "",
                }
            )

        top_n_reviews = reviews_df.head(7)
        all_reviews_text = " ".join(top_n_reviews["review_text"].fillna("").tolist())
        keyphrases = extract_keyphrases(all_reviews_text, top_n=10)  

        reviews_df["review_text"] = reviews_df["review_text"].fillna("")
        reviews_df = reviews_df[reviews_df["review_text"].str.strip().str.len() > 0]

        reviews_df, overall_sentiment = apply_sentiment_analysis(
            reviews_df, model, tfidf_vectorizer, label_encoder
        )
        results = reviews_df.to_dict(orient="records")

        review_summary = generate_review_summary(top_n_reviews["review_text"].tolist())

        response_data = {
            "status": "success",
            "reviews": results,
            "total_reviews": len(results),
            "keyphrases": keyphrases,
            "overall_sentiment": str(overall_sentiment),
            "summary": review_summary,
            "message": f"Successfully analyzed {len(results)} reviews",
        }

        return jsonify(response_data)

    except Exception as e:
        print(e)
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Failed to process reviews. Please check the URL and try again.",
                    "error_details": str(e),
                    "overall_sentiment": None,
                    "summary": "",
                }
            ),
            500,
        )

    finally:
        if "browser" in locals():
            browser.quit()


if __name__ == "__main__":
    app.run(debug=True, port=5000)


