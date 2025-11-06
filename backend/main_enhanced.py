from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import uvicorn
import logging
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Government Schemes API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
df = None
tfidf_vectorizer = None
tfidf_matrix = None

class SearchRequest(BaseModel):
    query: str

class SchemeRequest(BaseModel):
    scheme_name: str

def extract_link(s):
    """Extract link from application text (same as your Gradio code)"""
    m = re.findall(r"(https?://\S+)", str(s))
    return m[0] if m else "No link available"

def to_bullets(text):
    """Convert text to bullet points (same as your Gradio code)"""
    parts = re.split(r"[•;\n,]+", str(text))
    items = [p.strip() for p in parts if len(p.strip()) > 2]
    if not items:
        return ["Not specified"]
    return [x for x in items]

def search_schemes(query, top_k=10):
    """Search schemes using TF-IDF with improved logic"""
    query = str(query).strip()
    if not query:
        return []
    
    try:
        # Transform query using the same vectorizer
        query_vector = tfidf_vectorizer.transform([query])
        
        # Calculate cosine similarities
        similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
        
        # Get top k indices
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        scheme_list = []
        for idx in top_indices:
            if similarities[idx] > 0.05:  # Minimum similarity threshold
                row = df.iloc[idx]
                scheme_list.append(row["scheme_name"])
        
        return scheme_list
        
    except Exception as e:
        logger.error(f"Search error: {e}")
        # Fallback to simple text matching
        query_lower = query.lower()
        matches = df[df["search_text"].str.lower().str.contains(query_lower, na=False)]
        return matches["scheme_name"].head(top_k).tolist()

def generate_enhanced_summary(row):
    """Generate enhanced summary using the same structure as your Gradio code"""
    scheme_name = str(row["scheme_name"])
    details = str(row.get("details", ""))
    benefits = str(row.get("benefits", ""))
    eligibility = str(row.get("eligibility", ""))
    
    # Create a comprehensive summary similar to what BART would generate
    summary_parts = []
    
    # Process details
    if details and details != "nan":
        details_sentences = re.split(r'[.!?]+', details)
        key_details = [s.strip() for s in details_sentences if len(s.strip()) > 20][:2]
        if key_details:
            summary_parts.append(" ".join(key_details))
    
    # Process benefits
    if benefits and benefits != "nan":
        benefits_clean = re.sub(r'[•\-\d\.]', '', benefits)
        benefits_sentences = re.split(r'[.!?;,\n]+', benefits_clean)
        key_benefits = [s.strip() for s in benefits_sentences if len(s.strip()) > 10][:2]
        if key_benefits:
            summary_parts.append(f"Key benefits include: {', '.join(key_benefits)}")
    
    # Process eligibility
    if eligibility and eligibility != "nan":
        eligibility_clean = re.sub(r'[•\-\d\.]', '', eligibility)
        eligibility_sentences = re.split(r'[.!?;,\n]+', eligibility_clean)
        key_eligibility = [s.strip() for s in eligibility_sentences if len(s.strip()) > 10][:1]
        if key_eligibility:
            summary_parts.append(f"Eligible for: {key_eligibility[0]}")
    
    # Combine into a coherent summary
    if summary_parts:
        summary = f"{scheme_name} is a government initiative. " + ". ".join(summary_parts) + "."
        # Clean up the summary
        summary = re.sub(r'\s+', ' ', summary)  # Remove extra spaces
        summary = summary.replace('..', '.')    # Remove double periods
    else:
        summary = f"{scheme_name} is a government scheme designed to provide support and benefits to eligible citizens. Please check the official website for detailed information."
    
    return summary

@app.on_event("startup")
async def startup_event():
    """Initialize model and data on startup"""
    global df, tfidf_vectorizer, tfidf_matrix
    
    logger.info("🚀 Starting Government Schemes API...")
    
    try:
        # Load dataset (same preprocessing as your Gradio code)
        logger.info("📊 Loading dataset...")
        df = pd.read_csv("data/generated_summary.csv").fillna("")
        logger.info(f"✅ Dataset loaded: {df.shape}")
        
        # Normalize names & add helper columns (exactly same as your Gradio code)
        df["scheme_name"] = df["scheme_name"].astype(str).str.strip().str.replace("\n", " ", regex=False)
        
        for col in ["details", "benefits", "eligibility", "application", "documents"]:
            if col not in df.columns:
                df[col] = ""
        
        # Add scheme_link column (same as your Gradio code)
        if "scheme_link" not in df.columns:
            df["scheme_link"] = df["application"].apply(extract_link)
        
        # Add bullet points columns (same as your Gradio code)
        if "eligibility_points" not in df.columns:
            df["eligibility_points"] = df["eligibility"].apply(to_bullets)
        if "documents_points" not in df.columns:
            df["documents_points"] = df["documents"].apply(to_bullets)
        
        # Prepare data for retrieval (exactly same as your Gradio code)
        df["search_text"] = (
            df["scheme_name"].astype(str) + " " +
            df["details"].astype(str) + " " +
            df["benefits"].astype(str) + " " +
            df["eligibility"].astype(str)
        )
        
        # Create TF-IDF vectorizer for search (improved version)
        logger.info("🔄 Creating TF-IDF search index...")
        tfidf_vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=10000,
            ngram_range=(1, 2),  # Include bigrams for better matching
            min_df=1,
            max_df=0.95
        )
        tfidf_matrix = tfidf_vectorizer.fit_transform(df["search_text"])
        logger.info("✅ TF-IDF search index created!")
        
    except Exception as e:
        logger.error(f"❌ Startup error: {e}")
        raise e

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Government Schemes API is running!",
        "status": "healthy",
        "schemes_count": len(df) if df is not None else 0,
        "search_method": "TF-IDF with cosine similarity",
        "note": "Enhanced summary generation with improved text processing"
    }

@app.post("/search")
async def search_schemes_endpoint(request: SearchRequest):
    """Search for government schemes based on user query"""
    if not request.query or len(request.query.strip()) < 2:
        raise HTTPException(status_code=400, detail="Query must be at least 2 characters long")
    
    try:
        logger.info(f"🔍 Searching for: {request.query}")
        
        # Use improved search logic
        top_schemes = search_schemes(request.query.strip(), top_k=10)
        
        logger.info(f"✅ Found {len(top_schemes)} schemes")
        
        return top_schemes
        
    except Exception as e:
        logger.error(f"❌ Search error: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.post("/scheme")
async def get_scheme_details(request: SchemeRequest):
    """Get detailed information about a specific scheme"""
    if not request.scheme_name:
        raise HTTPException(status_code=400, detail="Scheme name is required")
    
    try:
        logger.info(f"📋 Getting details for: {request.scheme_name}")
        
        # Find scheme in dataset (same as your Gradio code)
        try:
            row = df[df["scheme_name"] == request.scheme_name].iloc[0]
        except Exception:
            raise HTTPException(status_code=404, detail=f"Scheme '{request.scheme_name}' not found")
        
        # Generate enhanced summary
        summary = generate_enhanced_summary(row)
        
        # Get formatted data (same as your Gradio code)
        eligibility = row.get("eligibility_points", to_bullets(row.get("eligibility", "Not specified")))
        documents = row.get("documents_points", to_bullets(row.get("documents", "Not specified")))
        link = row.get("scheme_link", extract_link(row.get("application", "")))
        
        response = {
            "summary": summary,
            "eligibility": eligibility,
            "documents": documents,
            "link": link
        }
        
        logger.info(f"✅ Details generated for: {request.scheme_name}")
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Scheme details error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get scheme details: {str(e)}")

@app.get("/top-schemes")
async def get_top_schemes():
    """Get top schemes from the dataset organized by categories"""
    try:
        logger.info("📊 Getting top schemes from dataset...")
        
        if df is None or df.empty:
            raise HTTPException(status_code=500, detail="Dataset not loaded")
        
        # Get a sample of schemes from different categories
        # We'll try to get diverse schemes by looking at different keywords
        
        popular_schemes = []
        recent_schemes = []
        
        # Define category keywords to find diverse schemes
        categories = {
            'healthcare': ['health', 'medical', 'ayushman', 'insurance', 'hospital'],
            'education': ['education', 'scholarship', 'student', 'school', 'learning'],
            'agriculture': ['farmer', 'agriculture', 'crop', 'kisan', 'farming'],
            'housing': ['housing', 'awas', 'home', 'shelter', 'construction'],
            'employment': ['employment', 'job', 'skill', 'training', 'rojgar'],
            'women': ['women', 'girl', 'mother', 'maternity', 'beti'],
            'business': ['business', 'loan', 'mudra', 'enterprise', 'startup'],
            'social': ['social', 'welfare', 'pension', 'disability', 'senior']
        }
        
        # Get schemes for each category
        category_schemes = {}
        for category, keywords in categories.items():
            category_df = df[df['search_text'].str.lower().str.contains('|'.join(keywords), na=False)]
            if not category_df.empty:
                # Get top 2 schemes from this category
                top_category_schemes = category_df.head(2)
                category_schemes[category] = []
                for _, row in top_category_schemes.iterrows():
                    scheme_info = {
                        'name': row['scheme_name'],
                        'category': category.title(),
                        'icon': get_category_icon(category),
                        'benefit': extract_benefit(row)
                    }
                    category_schemes[category].append(scheme_info)
        
        # Organize into popular and recent sections
        # Popular schemes (mix from different categories)
        popular_categories = ['healthcare', 'education', 'agriculture', 'housing', 'employment']
        for cat in popular_categories:
            if cat in category_schemes and category_schemes[cat]:
                popular_schemes.append(category_schemes[cat][0])
                if len(popular_schemes) >= 5:
                    break
        
        # Recent schemes (other categories and remaining schemes)
        recent_categories = ['women', 'business', 'social', 'agriculture', 'employment']
        for cat in recent_categories:
            if cat in category_schemes:
                for scheme in category_schemes[cat]:
                    if scheme not in popular_schemes and len(recent_schemes) < 5:
                        recent_schemes.append(scheme)
        
        # If we don't have enough schemes, fill with random ones from dataset
        if len(popular_schemes) < 5:
            remaining_needed = 5 - len(popular_schemes)
            random_schemes = df.sample(n=min(remaining_needed, len(df)))
            for _, row in random_schemes.iterrows():
                if len(popular_schemes) < 5:
                    popular_schemes.append({
                        'name': row['scheme_name'],
                        'category': 'General',
                        'icon': '📋',
                        'benefit': extract_benefit(row)
                    })
        
        if len(recent_schemes) < 5:
            remaining_needed = 5 - len(recent_schemes)
            random_schemes = df.sample(n=min(remaining_needed, len(df)))
            for _, row in random_schemes.iterrows():
                scheme_info = {
                    'name': row['scheme_name'],
                    'category': 'General',
                    'icon': '📋',
                    'benefit': extract_benefit(row)
                }
                if scheme_info not in popular_schemes and len(recent_schemes) < 5:
                    recent_schemes.append(scheme_info)
        
        response = [
            {
                'title': 'Most Popular',
                'data': popular_schemes[:5]
            },
            {
                'title': 'Recently Updated',
                'data': recent_schemes[:5]
            }
        ]
        
        logger.info(f"✅ Retrieved {len(popular_schemes)} popular and {len(recent_schemes)} recent schemes")
        return response
        
    except Exception as e:
        logger.error(f"❌ Top schemes error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get top schemes: {str(e)}")

def get_category_icon(category):
    """Get icon for category"""
    icons = {
        'healthcare': '🏥',
        'education': '🎓',
        'agriculture': '🌾',
        'housing': '🏠',
        'employment': '💼',
        'women': '👩',
        'business': '💰',
        'social': '🤝'
    }
    return icons.get(category, '📋')

def extract_benefit(row):
    """Extract benefit information from scheme data"""
    benefits = str(row.get('benefits', ''))
    details = str(row.get('details', ''))
    
    # Look for monetary amounts
    import re
    money_pattern = r'₹[\d,]+|Rs\.?\s*[\d,]+|\d+\s*lakh|\d+\s*crore'
    
    # Check benefits first
    if benefits and benefits != 'nan':
        money_match = re.search(money_pattern, benefits, re.IGNORECASE)
        if money_match:
            return money_match.group()
        # If no money found, return first meaningful phrase
        benefit_parts = re.split(r'[.;,\n]', benefits)
        for part in benefit_parts:
            if len(part.strip()) > 10:
                return part.strip()[:50] + ('...' if len(part.strip()) > 50 else '')
    
    # Check details if no benefit found
    if details and details != 'nan':
        money_match = re.search(money_pattern, details, re.IGNORECASE)
        if money_match:
            return money_match.group()
        # Return first meaningful phrase from details
        detail_parts = re.split(r'[.;,\n]', details)
        for part in detail_parts:
            if len(part.strip()) > 10:
                return part.strip()[:50] + ('...' if len(part.strip()) > 50 else '')
    
    return 'Government assistance'

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "data_loaded": df is not None,
        "schemes_count": len(df) if df is not None else 0,
        "tfidf_ready": tfidf_matrix is not None,
        "search_method": "TF-IDF with cosine similarity and bigrams"
    }

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)