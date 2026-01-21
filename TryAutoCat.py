import pandas as pd
import google.generativeai as genai
import time
from tqdm import tqdm

# 1. Setup your API Key
# Get your key at: https://aistudio.google.com/
GENAI_API_KEY = "AIzaSyDW3mjp2AcaI9WN4hxv34umr5Bn0QZu05I"
genai.configure(api_key=GENAI_API_KEY)
model = genai.GenerativeModel('gemini-1.5-flash')

def get_refined_category(product_name, product_description, shopify_category_path):
    """
    Sends product info to Gemini to get the most accurate Shopify Category Path.
    """
    prompt = f"""
    You are an e-commerce expert specialized in Shopify Product Taxonomy.
    Based on the Product Name and Description provided, determine the most accurate 'Shopify Product Category' path.
    
    Current Category: {shopify_category_path}
    Product Name: {product_name}
    Description: {product_description}
    
    Instructions:
    - Use the official Shopify standard category format (e.g., Apparel & Accessories > Clothing > Shirts & Tops).
    - Return ONLY the category path string.
    - If the current category is already perfect, return it.
    - Do not include any introductory text or explanations.
    """
    
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        print(f"Error processing {product_name}: {e}")
        return shopify_category_path # Fallback to original if error occurs

def process_csv(input_file, output_file):
    # Load your data
    df = pd.read_csv(input_file)
    
    # Check if required columns exist
    required_cols = ['product_name', 'product_description', 'shopify_category_path']
    if not all(col in df.columns for col in required_cols):
        print(f"Error: CSV must contain these columns: {required_cols}")
        return

    print(f"Starting refinement for {len(df)} products...")
    
    refined_categories = []
    
    # Using tqdm for a progress bar
    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        refined_cat = get_refined_category(
            row['product_name'], 
            row['product_description'], 
            row['shopify_category_path']
        )
        refined_categories.append(refined_cat)
        
        # Free tier has rate limits; adding a small delay to be safe
        time.sleep(1) 

    # Add results to dataframe and save
    df['refined_shopify_category'] = refined_categories
    df.to_csv(output_file, index=False)
    print(f"Done! Results saved to {output_file}")

# --- Run the script ---
# process_csv('your_products.csv', 'refined_products.csv')