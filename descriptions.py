import os
import pandas as pd
from google import genai
import ast
from tqdm import tqdm
import time
import random

# --------------------------
# 1. Initialize Google Gen AI Client
# --------------------------
# Option A: directly pass your API key
client = genai.Client(api_key="AIzaSyBbJi9AWduKFyP3HRtMtjYuA6JKeu-BXe8")

# Option B (safer, optional): set GEMINI_API_KEY in environment variables
# os.environ["GEMINI_API_KEY"] = "YOUR_GOOGLE_API_KEY"
# client = genai.Client()

# --------------------------
# 2. Load CSV and clean descriptions
# --------------------------
df = pd.read_csv("grocery_with_descriptions_1.csv")

# Ensure 'description' column exists
if "description" not in df.columns:
    df["description"] = ""

# Convert all descriptions to string and replace NaN/None
df["description"] = df["description"].fillna("").astype(str)

# --------------------------
# 3. Function to generate descriptions in batches
# --------------------------
def generate_descriptions_batch(items):
    """
    items: list of product names
    Returns: dict {product_name: description}
    """
    prompt = f"""
You are a professional grocery product description writer. 
You will be provided with a list of grocery items. For each item, generate a short, clear, and accurate description (1-2 sentences) that could be used for an online grocery store. 
Focus on the following:
- Include key attributes such as flavor, packaging size, type, or origin if possible.
- Make the description appealing to customers.
- Use proper grammar and capitalization.
- Keep it concise (1-2 sentences, around 20-40 words).
- Return the output strictly as a valid Python dictionary with item names as keys and descriptions as values.
- Do not include anything outside the dictionary. Do not add extra explanations or formatting.

Example input:
["Moriyama Tea Latte 7.4oz", "Laxmi Masoor Dal 8LB", "HR onion bhaji(283gm)"]

Example output:
{{
  "Moriyama Tea Latte 7.4oz": "Rich and creamy Moriyama Tea Latte in a convenient 7.4oz pack, perfect for a comforting tea experience.",
  "Laxmi Masoor Dal 8LB": "High-quality Laxmi Masoor Dal, 8LB pack, ideal for nutritious and flavorful dal dishes.",
  "HR onion bhaji(283gm)": "Ready-to-cook HR Onion Bhaji, 283gm pack, crispy and full of authentic Indian flavor."
}}

Now generate descriptions for the following items:
{items}
"""
    text = ""  # initialize early to avoid UnboundLocalError

    for attempt in range(5):  # retry up to 5 times for overload
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            text = response.text.strip() if response.text else ""

            # --------------------------
            # Strip triple backticks if present
            # --------------------------
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text.rsplit("\n", 1)[0]
            text = text.strip()

            # Parse dictionary safely
            return ast.literal_eval(text)

        except Exception as e:
            print(f"⚠️ Error generating batch (attempt {attempt+1}/5): {e}")
            time.sleep(2 ** attempt + random.random())  # exponential backoff

    # fallback if all retries fail
    print(f"❌ Failed after retries. Last response text:\n{text}")
    return {item: "" for item in items}

# --------------------------
# 4. Process items in batches with incremental saving
# --------------------------
batch_size = 20

# Only process products with empty descriptions
product_names = df[df["description"].apply(lambda x: str(x).strip() == "")]["product_name"].tolist()
total_items = len(product_names)
save_interval = max(1, total_items // 50)  # save every 2%

for i in tqdm(range(0, total_items, batch_size), desc="Generating descriptions"):
    batch = product_names[i:i + batch_size]
    results = generate_descriptions_batch(batch)

    for name, desc in results.items():
        df.loc[df["product_name"] == name, "description"] = desc

    # Save progress every 2% (or at the end)
    if (i // batch_size) % (save_interval // batch_size) == 0 or i + batch_size >= total_items:
        df.to_csv("grocery_with_descriptions_2.csv", index=False)
        print(f"💾 Progress saved at {round((i + batch_size) / total_items * 100, 2)}%")

# --------------------------
# 5. Final save
# --------------------------
df.to_csv("grocery_with_descriptions_2.csv", index=False)
print("✅ Descriptions generated and saved to grocery_with_descriptions.csv")
