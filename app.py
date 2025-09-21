import streamlit as st
import json
import vertexai
from vertexai.generative_models import GenerativeModel
from googleapiclient.discovery import build
from google.cloud import vision
from datetime import datetime
import io

# --- App Configuration ---
st.set_page_config(
    page_title="Fact-Checker & Misinformation Detector",
    page_icon="🔎",
    layout="wide"
)

# --- Main App UI ---
st.title("🔎 Fact-Checker & Misinformation Detector")
st.markdown("This tool analyzes a given claim and optional image to provide a credibility score. It uses Google's Vertex AI, Vision AI, and Custom Search APIs to gather and evaluate evidence from reputable sources across multiple languages.")

# --- API Configuration in Sidebar ---
with st.sidebar:
    st.header("⚙️ API Configuration")
    st.markdown("Enter your Google Cloud and Search API credentials below.")

    # For deployed apps, use st.secrets
    # Example: GOOGLE_PROJECT_ID = st.secrets["gcp"]["project_id"]
    GOOGLE_PROJECT_ID = st.text_input("Google Cloud Project ID", help="Your GCP Project ID.")
    GOOGLE_REGION = st.text_input("Google Cloud Region", "asia-south1", help="e.g., us-central1")
    SEARCH_API_KEY = st.text_input("Google Search API Key", type="password", help="Your Custom Search API Key.")
    SEARCH_ENGINE_ID = st.text_input("Search Engine ID (CX)", type="password", help="Your Programmable Search Engine ID.")

    st.markdown("---")
    st.info("💡 For deployment, it's highly recommended to use Streamlit Secrets to store your API keys securely.")


# --- CORE ANALYSIS AND SCORING FUNCTIONS (from your notebook) ---

# Using st.cache_resource to initialize clients only once
@st.cache_resource
def get_vision_client():
    return vision.ImageAnnotatorClient()

@st.cache_resource
def get_generative_model(_project_id, _region):
    try:
        if not vertexai.context.global_context.project:
            vertexai.init(project=_project_id, location=_region)
        return GenerativeModel("gemini-1.0-pro-001")
    except Exception as e:
        # Catch initialization errors if credentials are not set
        return None

# --- Constants ---
DOMAIN_AUTHORITY = {
    "reuters.com": 95, "bbc.com": 90, "apnews.com": 85, "nytimes.com": 85,
    "wsj.com": 85, "theguardian.com": 80, "timesofindia.indiatimes.com": 75,
    "thehindu.com": 75, "jagran.com": 70, "amarujala.com": 65,
    "dinamalar.com": 60, "thanthi.com": 60, "dailythanthi.com": 60
}

REGIONAL_SOURCES = {
    "english": ["reuters.com", "apnews.com", "bbc.com", "nytimes.com", "wsj.com", "theguardian.com"],
    "hindi": ["timesofindia.indiatimes.com", "thehindu.com", "jagran.com", "amarujala.com"],
    "tamil": ["dinamalar.com", "thanthi.com", "dailythanthi.com"]
}

WEIGHTS = {
    'source_reputation': 0.25, 'corroboration_strength': 0.20, 'timeliness': 0.10,
    'claim_specificity': 0.10, 'language_cues': 0.10, 'media_forensics': 0.05,
    'image_credibility': 0.15, 'semantic_similarity': 0.05
}

# --- Helper Functions ---
def get_domain_score(url):
    for domain, score in DOMAIN_AUTHORITY.items():
        if domain in url:
            return score
    return 40

def recency_score(article_date_str):
    try:
        article_date = datetime.fromisoformat(article_date_str.replace('Z', '+00:00'))
        days_diff = (datetime.now(article_date.tzinfo) - article_date).days
        return max(0, 100 - days_diff * 0.5)
    except:
        return 50

def weighted_corroboration(evidence_list):
    if not evidence_list:
        return 0
    total_score = sum(get_domain_score(e['link']) for e in evidence_list)
    return min(100, total_score / len(evidence_list))

def extract_claims(prompt_text: str, gemini_model):
    try:
        response = gemini_model.generate_content(
            prompt_text,
            generation_config={"temperature": 0.0, "max_output_tokens": 1024}
        )
        return response.text
    except Exception as e:
        st.error(f"🔴 Error calling Vertex AI model: {e}")
        raise

def google_web_search_multilang(query, api_key, cx_id, languages=["english", "hindi", "tamil"], num_results=5):
    all_evidence = []
    lr_map = {"english": "lang_en", "hindi": "lang_hi", "tamil": "lang_ta"}
    
    try:
        service = build("customsearch", "v1", developerKey=api_key)
    except Exception as e:
        st.error(f"🔴 Could not build Google Search service: {e}")
        return []

    for lang in languages:
        with st.spinner(f"🔎 Searching {lang.upper()} sources for: '{query[:50]}...'"):
            try:
                res = service.cse().list(
                    q=query, cx=cx_id, num=num_results, lr=lr_map.get(lang, "lang_en")
                ).execute()

                if 'items' not in res:
                    continue

                for item in res['items']:
                    is_reputable = any(source in item.get('link', '') for source in REGIONAL_SOURCES.get(lang, []))
                    all_evidence.append({
                        "title": item.get('title'),
                        "link": item.get('link'),
                        "snippet": item.get('snippet'),
                        "language": lang,
                        "tier": "high" if is_reputable else "low",
                        "publishedDate": item.get('pagemap', {}).get('metatags', [{}])[0].get('article:published_time', '')
                    })
            except Exception as e:
                st.warning(f"🔴 Could not complete {lang} search: {e}")
                continue
    return all_evidence

def analyze_image_credibility(image_url=None):
    vision_client = get_vision_client()
    try:
        image = vision.Image()
        if image_url:
            image.source.image_uri = image_url
        else:
            return 50

        text_annotations = vision_client.text_detection(image=image).text_annotations
        text = text_annotations[0].description if text_annotations else ""

        score = 70
        urgent_words = ['urgent', 'must see', 'act now', 'तुरंत', 'जरूरी', 'शेयर करें', 'shocking']
        if any(word in text.lower() for word in urgent_words):
            score -= 30
        if '!' in text or text.isupper():
            score -= 15
        return max(0, min(100, score))
    except Exception as e:
        st.warning(f"🔴 Image analysis error: {e}")
        return 50

def semantic_similarity_score(claim_text, evidence_list):
    # Placeholder: In a real app, use Vertex AI embeddings here.
    return 70

def heuristics_from_evidence(evidence_list, claim_text, image_url=None):
    subs = {}
    subs['source_reputation'] = max([get_domain_score(e['link']) for e in evidence_list] or [40])
    subs['corroboration_strength'] = weighted_corroboration(evidence_list)
    subs['timeliness'] = max([recency_score(e.get('publishedDate','')) for e in evidence_list] or [50])
    subs['claim_specificity'] = 70.0 if len(claim_text.split()) < 25 and any(char.isdigit() for char in claim_text) else 45.0

    sensational_score = 100.0
    urgent_words_en = ['act now', 'urgent', 'limited', 'shocking', 'must see', 'share this']
    urgent_words_hi = ['तुरंत', 'जरूरी', 'शॉकिंग', 'देखें', 'शेयर करें']
    if any(word in claim_text.lower() for word in urgent_words_en + urgent_words_hi):
        sensational_score -= 40
    if '!' in claim_text or claim_text.isupper():
        sensational_score -= 20
    subs['language_cues'] = max(0, sensational_score)

    subs['media_forensics'] = 50.0  # Placeholder
    subs['image_credibility'] = analyze_image_credibility(image_url=image_url) if image_url else 50.0
    subs['semantic_similarity'] = semantic_similarity_score(claim_text, evidence_list)

    return subs

def compute_score(subscores):
    total = sum(WEIGHTS.get(k, 0) * max(0.0, min(100.0, v)) for k, v in subscores.items())
    return round(total, 2)

def label_from_score(score):
    if score >= 80: return '🟢 Likely True'
    elif score >= 60: return '🟡 Possibly True / Needs Context'
    elif score >= 40: return '🟡 Unclear / Low Confidence'
    else: return '🔴 Likely False or Misleading'

# --- Main Analysis Function ---
def run_full_analysis(text, image_url, gemini_model, api_key, cx_id):
    st.info("🚀 Starting Full Analysis...")

    # 1. Extract Claim
    prompt = f'Extract the single, most verifiable claim from this text: "{text}"\nReturn ONLY a JSON object with one key: "claim"'
    try:
        extracted = extract_claims(prompt, gemini_model)
        clean = extracted.strip().replace("```json", "").replace("```", "")
        claim_obj = json.loads(clean)
        claim_text = claim_obj.get("claim", text)
    except Exception as e:
        st.warning(f"Could not parse AI response, using full text as claim. Error: {e}")
        claim_text = text
    st.write(f"**🔍 Extracted Claim:** {claim_text}")

    # 2. Gather Evidence
    evidence = google_web_search_multilang(claim_text, api_key, cx_id)

    # 3. Calculate Scores
    subscores = heuristics_from_evidence(evidence, claim_text, image_url=image_url)
    score = compute_score(subscores)
    label = label_from_score(score)

    # 4. Display Report
    st.markdown("---")
    st.subheader("📄 Final Report")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric(label="Credibility Score", value=f"{score}/100")
        st.markdown(f"**Verdict:** {label}")
        if image_url:
            st.image(image_url, caption="Associated Image", use_column_width=True)

    with col2:
        with st.expander("Show Detailed Subscores"):
            st.json({k: f"{v:.2f}" for k, v in subscores.items()})

    st.markdown("---")
    st.subheader("📚 Evidence Found")
    if evidence:
        for e in evidence:
            st.markdown(f"**[{e['title']}]({e['link']})**")
            st.markdown(f"> *Source Tier: **{e['tier'].title()}** | Language: **{e['language'].title()}** | Link: {e['link']}*")
            if e.get('publishedDate'):
                st.markdown(f"> *Published: {e['publishedDate']}*")
            st.caption(e['snippet'].replace("...", ""))
            st.markdown("---")
    else:
        st.warning("No supporting evidence could be found via web search.")


# --- User Input Area ---
st.markdown("---")
text_to_analyze = st.text_area(
    "Enter the text or claim to analyze:",
    "भारत के चंद्रयान-3 मिशन ने 23 अगस्त 2023 को चंद्रमा के दक्षिणी ध्रुव पर सफलतापूर्वक लैंडिंग की।",
    height=150
)
image_url = st.text_input(
    "Enter an image URL (optional):",
    "https://upload.wikimedia.org/wikipedia/commons/3/3d/Chandrayaan-3_landing.jpg"
)

if st.button("Analyze Claim", type="primary"):
    # Validate inputs
    if not all([GOOGLE_PROJECT_ID, GOOGLE_REGION, SEARCH_API_KEY, SEARCH_ENGINE_ID]):
        st.sidebar.error("Please provide all required API and Project configurations.")
    elif not text_to_analyze.strip():
        st.error("Please enter a claim to analyze.")
    else:
        # Initialize model
        model = get_generative_model(GOOGLE_PROJECT_ID, GOOGLE_REGION)
        if model:
            run_full_analysis(text_to_analyze, image_url, model, SEARCH_API_KEY, SEARCH_ENGINE_ID)
        else:
            st.error("Could not initialize the AI model. Please check your Project ID and Region, and ensure you are authenticated with Google Cloud.")