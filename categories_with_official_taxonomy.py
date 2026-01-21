#!/usr/bin/env python3
"""
categories_with_google_ai.py

- Reads products.csv (expects product_name and product_description)
- Uses Google Gemini API to choose best Shopify category from official taxonomy
- Saves results every 2%
- Supports batch processing with retry delays
"""

import os
import pandas as pd
import ast
import time
import random
from tqdm import tqdm
from google import genai
import requests

# --------------------------
# CONFIG
# --------------------------
CSV_IN = "products.csv"
CSV_OUT = "grocery_with_shopify_categories4.csv"
SHOPIFY_TAXONOMY_URL = "https://raw.githubusercontent.com/Shopify/product-taxonomy/main/dist/en/categories.txt"
BATCH_SIZE = 10
SAVE_PERCENTAGE = 2       # save every 2%
MAX_RETRIES = 5
DELAY_ON_FAIL = 5         # seconds

GOOGLE_API_KEY = "AIzaSyB9bPcZKhBw5R401CRZ28MvQG0pD5iIEPs"

# --------------------------
# INIT GOOGLE GEN AI CLIENT
# --------------------------
client = genai.Client(api_key=GOOGLE_API_KEY)

# --------------------------
# LOAD CSV
# --------------------------
df = pd.read_csv(CSV_IN)

if "product_name" not in df.columns:
    raise ValueError("CSV must contain a 'product_name' column")

df["product_name"] = df["product_name"].fillna("").astype(str)

if "product_description" not in df.columns:
    df["product_description"] = ""
df["product_description"] = df["product_description"].fillna("").astype(str)

if "shopify_category_path" not in df.columns:
    df["shopify_category_path"] = ""

# --------------------------
# LOAD TAXONOMY
# --------------------------
def load_taxonomy():
    try:
        r = requests.get(SHOPIFY_TAXONOMY_URL, timeout=15)
        r.raise_for_status()
        categories = [line.strip() for line in r.text.splitlines() if line.strip()]
        return categories
    except Exception as e:
        print(f"⚠️ Failed to load Shopify taxonomy: {e}")
        return []

taxonomy_categories = load_taxonomy()
if not taxonomy_categories:
    print("⚠️ No taxonomy loaded — exiting")
    exit()

print(f"Loaded {len(taxonomy_categories)} Shopify taxonomy categories.")

# --------------------------
# FUNCTION: Call Google AI to classify batch
# --------------------------
def classify_with_google_ai(batch_items):
    """
    batch_items: list of tuples (product_name, product_description)
    returns dict: {product_name: category}
    """
    prompt = f"""
You are an expert in Shopify’s official product taxonomy (2025 version).
Given a list of product names and descriptions, classify each product
into one of these Shopify taxonomy categories:

{taxonomy_categories}

Return output as a valid Python dict: {{product_name: category_path}}

Input:
{batch_items}
"""
    text = ""
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            text = resp.text.strip() if resp.text else ""
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text.rsplit("\n", 1)[0]
            text = text.strip()
            return ast.literal_eval(text)
        except Exception as e:
            print(f"⚠️ Attempt {attempt+1} failed: {e}")
            if attempt < MAX_RETRIES - 1:
                wait_time = DELAY_ON_FAIL * (2 ** attempt) + random.random()
                print(f"⏳ Waiting {wait_time:.1f} seconds before retry...")
                time.sleep(wait_time)
    print("❌ All attempts failed. Last response:", text)
    return {name: "" for name, _ in batch_items}

# --------------------------
# MAIN PROCESSING LOOP
# --------------------------
to_process = df[df["shopify_category_path"].apply(lambda x: str(x).strip() == "")]
total_items = len(to_process)
save_interval = max(1, total_items * SAVE_PERCENTAGE // 100)

print(f"Processing {total_items} items in batches of {BATCH_SIZE}...")

for i in tqdm(range(0, total_items, BATCH_SIZE), desc="Assigning Shopify categories"):
    batch_df = to_process.iloc[i:i+BATCH_SIZE]
    batch = list(zip(batch_df["product_name"], batch_df["product_description"]))

    results = classify_with_google_ai(batch)

    for name, category in results.items():
        df.loc[df["product_name"] == name, "shopify_category_path"] = category

    # Save periodically every SAVE_PERCENTAGE
    if (i // BATCH_SIZE) % (save_interval // BATCH_SIZE or 1) == 0 or i + BATCH_SIZE >= total_items:
        df.to_csv(CSV_OUT, index=False)
        print(f"💾 Progress saved at {round((i+BATCH_SIZE)/total_items*100,2)}%")

df.to_csv(CSV_OUT, index=False)
print("✅ Done. Categories saved to", CSV_OUT)
