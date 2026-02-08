import asyncio
import os
import json
import pandas as pd
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from extruct.jsonld import JsonLdExtractor
from groq import AsyncGroq
from dotenv import load_dotenv
from urllib.parse import urlparse

load_dotenv()

# --- CONFIGURATION ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("❌ STOP! You must set the GROQ_API_KEY environment variable.")

client = AsyncGroq(api_key=GROQ_API_KEY)
SEMAPHORE = asyncio.Semaphore(3) 

OUTPUT_FILE = "global_places_db.csv"

# Columns List 
DB_COLUMNS = [
    "id", "name", "category", "description", 
    "price_range", "hours", "rating", 
    "email", "phone", "socials", "geom"
]

if not os.path.exists(OUTPUT_FILE):
    pd.DataFrame(columns=DB_COLUMNS).to_csv(OUTPUT_FILE, index=False)

def get_smart_context_window(text, limit=3500):
    if not text: return ""
    if len(text) <= limit: return text
    return f"{text[:2000]}\n...[TRUNCATED]...\n{text[-1500:]}"

async def extract_schema_rating(html, url):
    if not html: return None
    try:
        data = JsonLdExtractor().extract(html)
        for item in data:
            if 'AggregateRating' in str(item.get('@type', '')):
                return {"rating": item.get('ratingValue'), "count": item.get('reviewCount')}
            if 'aggregateRating' in item:
                return {
                    "rating": item['aggregateRating'].get('ratingValue'),
                    "count": item['aggregateRating'].get('reviewCount')
                }
    except:
        pass
    return None

async def synthesize_business_data(crawler_markdown, business_name, category_name):
    """
    Extracts core business identity and contact data.
    Strictly filters out generic social media root domains.
    """
    safe_text = get_smart_context_window(crawler_markdown)
    
    system_prompt = f"""
    You are a Data Extractor. OUTPUT STRICT JSON.
    
    TASK: Analyze "{business_name}" ({category_name}).
    
    REQUIRED JSON STRUCTURE:
    {{
        "description": "15-word telegraphic summary (Invent based on name/category if text missing)",
        "price_range": "$/$$/$$$/$$$$ (or 'N/A')",
        "opening_hours": "Mon-Sun ... (or 'N/A')",
        "contact_info": {{
            "email": "extract or null",
            "phone": "extract or null",
            "socials": ["instagram.com/user", "facebook.com/page"]
        }}
    }}
    
    RULES:
    1. SOCIALS: Specific profile links only. DISCARD generic roots like "facebook.com" or "instagram.com". 
       - GOOD: "instagram.com/joespizza_sf"
       - BAD: "instagram.com"
    2. DESCRIPTION: Must be creative and telegraphic. NO "Details unavailable".
    3. PRICE/HOURS: Extract from text. If missing, return "N/A" (Prediction will happen in File 3).
    """

    user_content = f"WEBSITE CONTENT:\n{safe_text}"
    
    try:
        response = await client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            response_format={"type": "json_object"},
            temperature=0.1
        )
        data = json.loads(response.choices[0].message.content)
        
        # Post-process Socials to ensure no root domains survived
        if 'contact_info' in data and 'socials' in data['contact_info']:
            valid_socials = []
            for link in data['contact_info']['socials']:
                try:
                    parsed = urlparse(link if link.startswith('http') else f'https://{link}')
                    if len(parsed.path) > 1 and "share" not in parsed.path: 
                        valid_socials.append(link)
                except:
                    pass
            data['contact_info']['socials'] = valid_socials
            
        return data
        
    except Exception as e:
        return None

async def process_business(crawler, row):
    async with SEMAPHORE:
        print(f"Processing: {row['name']}...")
        
        run_config = CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS,
            magic=True,
            page_timeout=25000,
            verbose=False,
            delay_before_return_html=2.0 
        )
        
        crawled_text = ""
        crawled_html = ""
        
        try:
            result = await crawler.arun(url=row['website'], config=run_config)
            if result.success:
                crawled_text = result.markdown
                crawled_html = result.html
            else:
                pass
        except Exception:
            print(f"⚠️  Network error for {row['name']}... AI will infer.")

        cat_context = row.get('sub_cat') or row.get('category') or "Business"
        
        ai_data = await synthesize_business_data(crawled_text, row['name'], cat_context)
        
        if not ai_data: return None

        rating_data = await extract_schema_rating(crawled_html, row['website'])
        contact = ai_data.get('contact_info', {})
        
        record = {
            "id": row['id'],
            "name": row['name'],
            "category": cat_context,
            "description": ai_data.get('description'), 
            "price_range": ai_data.get('price_range', "N/A"),
            "hours": ai_data.get('opening_hours', "N/A"),
            "rating": rating_data.get('rating') if rating_data else None,
            "email": contact.get('email'),
            "phone": contact.get('phone'),
            "socials": json.dumps(contact.get('socials', [])),
            "geom": row['geom_wkt']
        }

        df_record = pd.DataFrame([record])
        df_record = df_record.reindex(columns=DB_COLUMNS)
        df_record.to_csv(OUTPUT_FILE, mode='a', header=False, index=False)
        
        return record

async def main():
    if not os.path.exists("targets.csv"):
        print("Run Part 1 first!")
        return

    df = pd.read_csv("targets.csv")
    
    if os.path.exists(OUTPUT_FILE):
        try:
            done_df = pd.read_csv(OUTPUT_FILE)
            if not done_df.empty and 'id' in done_df.columns:
                done_ids = set(done_df['id'].astype(str))
                df['id'] = df['id'].astype(str)
                df = df[~df['id'].isin(done_ids)]
        except:
            pass

    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
        text_mode=False,
        viewport={"width": 1920, "height": 1080},
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"
        }
    )

    async with AsyncWebCrawler(config=browser_config) as crawler:
        tasks = [process_business(crawler, row) for _, row in df.iterrows()]
        await asyncio.gather(*tasks)

    print(f"🎉 DONE. Data saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user.")