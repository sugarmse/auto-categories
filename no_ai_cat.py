#!/usr/bin/env python3
"""
fast_category_matcher_v2.py

- Reads products.csv (expects product_name and optional product_description)
- Reads taxonomy_categories.txt (Shopify or custom)
- Assigns categories using lightweight keyword & fuzzy matching
- Optimized for large datasets (~12k+ entries)
"""

import os
import pandas as pd
import re
from tqdm import tqdm
from difflib import SequenceMatcher

# --------------------------
# CONFIG
# --------------------------
CSV_IN = "no_category.csv"
CSV_OUT = "grocery_with_shopify_categories_13.csv"
TAXONOMY_FILE = "taxonomy_categories.txt"
SAVE_EVERY = 500  # save every 500 items for large datasets

# --------------------------
# LOAD INPUTS
# --------------------------
df = pd.read_csv(CSV_IN)

if "product_name" not in df.columns:
    raise ValueError("CSV must contain a 'product_name' column")

if "product_description" not in df.columns:
    df["product_description"] = ""

df["shopify_category_path"] = df.get("shopify_category_path", "")
df["product_name"] = df["product_name"].fillna("").astype(str)
df["product_description"] = df["product_description"].fillna("").astype(str)

if not os.path.exists(TAXONOMY_FILE):
    raise FileNotFoundError(f"Taxonomy file not found: {TAXONOMY_FILE}")

with open(TAXONOMY_FILE, "r", encoding="utf-8") as f:
    taxonomy_categories = [line.strip() for line in f if line.strip()]

print(f"✅ Loaded {len(taxonomy_categories)} taxonomy categories")

# --------------------------
# PREPROCESS TAXONOMY
# --------------------------
# Create lowercase, word-tokenized version for faster lookups
taxonomy_tokens = [
    (cat, re.findall(r"\w+", cat.lower())) for cat in taxonomy_categories
]

# --------------------------
# FAST MATCH FUNCTION
# --------------------------
def fast_match(name, desc):
    text = (name + " " + desc).lower()
    words = set(re.findall(r"\w+", text))

    best_match = ""
    best_overlap = 0
    best_ratio = 0

    for cat, cat_words in taxonomy_tokens:
        overlap = len(words.intersection(cat_words))
        if overlap > best_overlap:
            best_overlap = overlap
            best_match = cat
        elif overlap == best_overlap and overlap > 0:
            # fallback on fuzzy ratio if overlap ties
            ratio = SequenceMatcher(None, name.lower(), cat.lower()).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = cat

    return best_match or "Uncategorized"

# --------------------------
# MAIN LOOP
# --------------------------
unmatched = df["shopify_category_path"].isna() | (df["shopify_category_path"].str.strip() == "")
to_process = df[unmatched]
total = len(to_process)

print(f"⚙️ Processing {total} items...")

for idx, row in tqdm(to_process.iterrows(), total=total, desc="Assigning categories"):
    name, desc = row["product_name"], row["product_description"]
    df.at[idx, "shopify_category_path"] = fast_match(name, desc)

    if idx % SAVE_EVERY == 0 and idx > 0:
        df.to_csv(CSV_OUT, index=False)

df.to_csv(CSV_OUT, index=False)
print("✅ Done! Saved results to", CSV_OUT)
