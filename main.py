import os
import re
import torch
from google.cloud import firestore
from typing import List, Optional, Dict, Set
from fastapi import Response, FastAPI, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from twilio.twiml.messaging_response import MessagingResponse
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from deep_translator import GoogleTranslator
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
# Import the new function for creating calendar files
from calendar_util import create_ics_file

# ---------------- CONFIG AND STATIC REPLIES ----------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "health_chatbot_model")
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.normpath(MODEL_PATH))
DEVICE = torch.device("cpu")

STATIC_REPLIES = {
    "greeting": {   
        "en": "Hello! How can I assist you with your health questions today? 🩺",
        "hi": "नमस्ते! मैं आज आपके स्वास्थ्य संबंधी सवालों में कैसे मदद कर सकता हूँ? 🩺",
        "or": "ନମସ୍କାର! ଆଜି ମୁଁ ଆପଣଙ୍କ ସ୍ୱାସ୍ଥ୍ୟ ସମ୍ବନ୍ଧୀୟ ପ୍ରଶ୍ନରେ କିପରି ସାହାଯ୍ୟ କରିପାରିବି? 🩺",
        "te": "నమస్కారం! ఈ రోజు మీ ఆరోగ్య సంబంధిత ప్రశ్నలతో నేను మీకు ఎలా సహాయపడగలను? 🩺"
    },
    "fallback": {
        "en": "Sorry, I couldn't find specific information for that. Could you please rephrase?",
        "hi": "माफ़ कीजिए, मुझे उसके लिए कोई विशेष जानकारी नहीं मिली। क्या आप कृपया अपना प्रश्न दूसरे शब्दों में पूछ सकते हैं?",
        "or": "କ୍ଷମା କରିବେ, ମୁଁ ସେଥିପାଇଁ କୌଣସି ନିର୍ଦ୍ଦିଷ୍ଟ ସୂଚନା ପାଇଲି ନାହିଁ। ଆପଣ ଦୟାକରି ପୁଣି ଥରେ କହିପାରିବେ କି?",
        "te": "క్షమించండి, దానికి సంబంధించిన నిర్దిష్ట సమాచారం నాకు దొరకలేదు। దయచేసి మీ ప్రశ్నను ఇంకో విధంగా అడగగలరా?"
    },
    "translation_error": {
        "en": "I'm having a little trouble with translation right now. Could you please try your question in English?",
        "hi": "मुझे अभी अनुवाद करने में थोड़ी दिक्कत हो रही है। क्या आप कृपया अपना प्रश्न अंग्रेज़ी में पूछ सकते हैं?",
        "or": "ମୋତେ ବର୍ତ୍ତମାନ ଅନୁବାଦ କରିବାରେ ଅସୁବିଧା ହେଉଛି। ଦୟାକରି ଆପଣଙ୍କ ପ୍ରଶ୍ନକୁ ଇଂରାଜୀରେ ପଚାରି ପାରିବେ କି?",
        "te": "ప్రస్తుతం అనువాదం చేయడంలో నాకు కొంచెం ఇబ్బందిగా ఉంది। దయచేసి మీ ప్రశ్నను ఆంగ్లంలో ప్రయత్నించగలరా?"
    },
    # --- NEW REPLIES FOR CALENDAR FEATURE ---
    "ask_for_dob": {
        "en": "To create a calendar reminder, please reply with the child's Date of Birth in DD-MM-YYYY format (e.g., 15-04-2025).",
        "hi": "कैलेंडर रिमाइंडर बनाने के लिए, कृपया बच्चे की जन्म तिथि DD-MM-YYYY प्रारूप में भेजें (उदा., 15-04-2025)।"
    },
    "calendar_success": {
        "en": "Here is your calendar reminder link:",
        "hi": "यह रहा आपका कैलेंडर रिमाइंडर लिंक:"
    },
    "invalid_dob": {
        "en": "The Date of Birth format seems incorrect. Please use DD-MM-YYYY.",
        "hi": "जन्म तिथि का प्रारूप गलत लग रहा है। कृपया DD-MM-YYYY का उपयोग करें।"
    }
}

user_sessions = {} # In-memory session storage for conversational context

DISCLAIMER = {
    "en": "\n\n⚠ Disclaimer: This is for informational purposes only. Please consult a doctor for medical advice.",
    "hi": "\n\n⚠ अस्वीकरण: यह केवल सूचना के उद्देश्यों के लिए है। कृपया चिकित्सकीय सलाह के लिए डॉक्टर से परामर्श करें।",
    "or": "\n\n⚠ ଅସ୍ୱୀକାର: ଏହା କେବଳ ସୂଚନା ಉದ್ದେଶ୍ୟରେ। ଦୟାକରି ଡାକ୍ତରୀ ପରାମର୍ଶ ପାଇଁ ଜଣେ ଡାକ୍ତରଙ୍କ ସହିତ ପରାମର୍ଶ କରନ୍ତୁ।",
    "te": "\n\n⚠ నిరాకరణ: ఇది సమాచార ప్రయోజనాల కోసం మాత్రమే। దయచేసి వైద్య సలహా కోసం డాక్టరును సంప్రదించండి।"
}

INTRO_PHRASES = {
    "symptom_query": {
        "en": "Here are the symptoms for",
        "hi": "के लक्षण इस प्रकार हैं",
        "or": "ପାଇଁ ଲକ୍ଷଣଗୁଡିକ ଏଠାରେ ଦିଆଗଲା",
        "te": "కొరకు లక్షణాలు ఇక్కడ ఉన్నాయి"
    },
    "prevention_query": {
        "en": "Here are the preventive measures for",
        "hi": "के लिए निवारक उपाय इस प्रकार हैं",
        "or": "ପାଇଁ ନିରାକରଣ ଉପାୟଗୁଡିକ ଏଠାରେ ଦିଆଗଲା",
        "te": "కొరకు నివారణ చర్యలు ఇక్కడ ఉన్నాయి"
    },
    "outbreak_alert": {
        "en": "Current Outbreak Alerts:",
        "hi": "वर्तमान प्रकोप अलर्ट:",
        "or": "ବର୍ତ୍ତମାନର ପ୍ରାଦୁର୍ଭାବ ସତର୍କତା:",
        "te": "ప్రస్తుత వ్యాధి హెచ్చరికలు:"
    }
}

FIELD_LABELS = {
    "vaccination_query": {
        "age_group": {"en": "Age Group", "hi": "आयु वर्ग", "or": "ବୟସ ସୀମା", "te": "వయస్సు వర్గం"},
        "location": {"en": "Location", "hi": "स्थान", "or": "ସ୍ଥାନ", "te": "ప్రదేశం"},
        "schedule": {"en": "Schedule", "hi": "टीकाकरण सारणी", "or": "ସୂଚୀ", "te": "షెడ్యూల్"}
    },
    "outbreak_alert": {
        "cases": {"en": "Cases", "hi": "मामले", "or": "ମାମଲା", "te": "కేసులు"},
        "date_reported": {"en": "Reported", "hi": "रिपोर्ट किया गया", "or": "ରିପୋର୍ଟ କରାଯାଇଛି", "te": "నివేదించబడింది"},
        "precautions": {"en": "Precautions", "hi": "सावधानियां", "or": "ସତର୍କତା", "te": "జాగ్రత్తలు"}
    }
}



# ---------------- FIRESTORE, MODEL, AND MAPPINGS ----------------
SERVICE_ACCOUNT_KEY_PATH = os.path.join(SCRIPT_DIR, "serviceAccountKey.json")
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_KEY_PATH
db = firestore.Client()

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
model.eval()
id2label = {int(k): v for k, v in getattr(model.config, "id2label", {}).items()}

COLLECTION_MAPPING = {
    "symptom_query": "symptom_query",
    "prevention_query": "prevention_query",
    "vaccination_query": "vaccination_schedules",
    "outbreak_alert": "outbreak_alert"
}

def detect_language(text: str) -> str:
    if any('\u0C00' <= c <= '\u0C7F' for c in text): return "te"
    if any('\u0B00' <= c <= '\u0B7F' for c in text): return "or"
    if any('\u0900' <= c <= '\u097F' for c in text): return "hi"
    return "en"

# ---------------- HELPER FUNCTIONS (UNCHANGED) ----------------
def predict_intent(text: str, top_k: int = 1):
    inputs = tokenizer(text, truncation=True, padding="max_length", max_length=128, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = model(**inputs).logits.squeeze(0).cpu()
    probs = torch.nn.functional.softmax(logits, dim=-1).numpy()
    indices = probs.argsort()[-top_k:][::-1]
    return [(id2label.get(int(i), str(i)), float(probs[i])) for i in indices]


def smart_keyword_search(original_text: str, translated_text: str, all_docs: list, collection_name: str) -> Set[str]:
    matched_doc_ids = set()
    original_text_lower = original_text.lower()
    translated_text_lower = translated_text.lower()
    for doc in all_docs:
        data = doc.to_dict()
        searchable_names = {doc.id.lower()}
        name_map_field = ""
        if collection_name == "outbreak_alert":
            name_map_field = "cityName"
        elif collection_name in ["symptom_query", "prevention_query"]:
            name_map_field = "name"
        elif collection_name == "vaccination_schedules":
            name_map_field = "disease"
        if name_map_field:
            name_map = data.get(name_map_field, {})
            if isinstance(name_map, dict):
                for name in name_map.values():
                    if name and isinstance(name, str):
                        searchable_names.add(name.lower())
        for name in searchable_names:
            if name in original_text_lower or name in translated_text_lower:
                matched_doc_ids.add(doc.id)
                break
    return matched_doc_ids

def fetch_response(collection_name: str, original_user_text: str, translated_user_text: str) -> Optional[Dict]:
    try:
        all_docs = list(db.collection(collection_name).stream())
        if not all_docs: return None
        matched_doc_ids = smart_keyword_search(original_user_text, translated_user_text, all_docs, collection_name)
        if not matched_doc_ids: return None
        return {doc.id: doc.to_dict() for doc in all_docs if doc.id in matched_doc_ids} or None
    except Exception as e:
        print(f"Firestore fetch error: {e}")
        return None

# ---------------- CONVERT DATA TO WHATSAPP STRING (UPDATED) ----------------
def convert_to_whatsapp_string(intent: str, data: Optional[Dict], lang: str = "en") -> str:
    if intent in STATIC_REPLIES:
        return STATIC_REPLIES[intent].get(lang, STATIC_REPLIES[intent]['en'])
    if not data:
        return STATIC_REPLIES["fallback"].get(lang, STATIC_REPLIES["fallback"]['en'])
    
    disclaimer_text = DISCLAIMER.get(lang, DISCLAIMER['en'])
    pick_lang = lambda item: item.get(lang, item.get("en", "")) if isinstance(item, dict) else item

    # --- UPDATED: VACCINATION QUERY LOGIC ---
    if intent == "vaccination_query":
        lines, labels = [], FIELD_LABELS['vaccination_query']
        for name, item in data.items():
            disease_name = pick_lang(item.get("disease", {}))
            age_group = pick_lang(item.get("age_group", {}))
            location = pick_lang(item.get("location", {}))
            schedule = pick_lang(item.get("schedule", {}))
            
            lines.append(
                f"*{disease_name}*\n"
                f"*{pick_lang(labels['age_group'])}:* {age_group}\n"
                f"*{pick_lang(labels['location'])}:* {location}\n"
                f"*{pick_lang(labels['schedule'])}:* {schedule}"
            )

        # Append the DOB request prompt
        lines.append(f"\n{STATIC_REPLIES['ask_for_dob'].get(lang)}")
        return "\n\n".join(lines) + disclaimer_text



    # --- UNCHANGED: YOUR EXISTING LOGIC FOR OTHER INTENTS ---
    if intent in ["symptom_query", "prevention_query"]:
        lines, intro = [], INTRO_PHRASES[intent][lang]
        data_key = "symptoms" if intent == "symptom_query" else "prevention"
        for name, item in data.items():
            disease_name = pick_lang(item.get("name", name))
            header = f"*{disease_name}* {intro}:" if lang != 'en' else f"{intro} *{disease_name}*:"
            points = [pick_lang(s) for s in item.get(data_key, [])]
            lines.append(header + "\n- " + "\n- ".join(points))
        return "\n\n".join(lines) + disclaimer_text
    
    elif intent == "outbreak_alert":
        intro, lines, labels = INTRO_PHRASES['outbreak_alert'].get(lang, ''), [], FIELD_LABELS['outbreak_alert']
        lines.append(f"*{intro}*")
        for doc_id, doc_data in data.items():
            for outbreak in doc_data.get("active_outbreaks", []):
                city_name = pick_lang(doc_data.get("cityName", {"en": doc_id.capitalize()}))
                disease_name = pick_lang(outbreak.get("disease", {}))
                precautions_text = "\n  - ".join([pick_lang(p) for p in outbreak.get("precautions", [])])
                lines.append(
                    f"📍 *Location:* {city_name}\n"
                    f"*Disease:* {disease_name}\n"
                    f"*{pick_lang(labels['cases'])}:* {outbreak.get('cases', 'N/A')}\n"
                    f"*{pick_lang(labels['precautions'])}:*\n  - {precautions_text}"
                )
        if len(lines) > 1: return "\n\n".join(lines) + disclaimer_text
    
    return STATIC_REPLIES["fallback"].get(lang, STATIC_REPLIES["fallback"]['en'])

from datetime import timedelta

# ---------------- RESPONSE GENERATION (UPDATED FOR CALENDAR LINK) ----------------
def generate_response(user_id: str, user_text: str) -> dict:
    lang = detect_language(user_text)
    session = user_sessions.get(user_id)
    
    # --- HANDLE CONVERSATIONAL REPLY FOR DOB (VACCINE CALENDAR) ---
    dob_match = re.match(r"(\d{2}-\d{2}-\d{4})", user_text)
    if session and session.get("state") == "awaiting_dob" and dob_match:
        vaccine_data, dob_str = session.get("vaccine_data"), dob_match.group(1)
        try:
            # 1. Calculate the vaccine date based on DOB
            dob = datetime.strptime(dob_str, "%d-%m-%Y")
            event_date = None
            if "offset_weeks" in vaccine_data:
                event_date = dob + relativedelta(weeks=vaccine_data["offset_weeks"])
            elif "offset_months" in vaccine_data:
                event_date = dob + relativedelta(months=vaccine_data["offset_months"])
            
            if not event_date:
                raise ValueError("Offset not found in vaccine data")
            
            # 2. Generate Google Calendar link
            start = event_date.strftime("%Y%m%dT090000Z")  # 9 AM UTC
            end = (event_date + timedelta(hours=1)).strftime("%Y%m%dT100000Z")
            vaccine_name = vaccine_data.get("disease", {}).get(lang, vaccine_data.get("disease", {}).get("en", "Vaccine"))
            description = f"Reminder for {vaccine_name} vaccine. Please consult your doctor."
            gcal_link = (
                f"https://calendar.google.com/calendar/r/eventedit?"
                f"text={vaccine_name.replace(' ', '+')}&dates={start}/{end}&details={description}"
            )

            reply_str = f"{STATIC_REPLIES['calendar_success'].get(lang)}\n{gcal_link}"
        except Exception as e:
            print(f"Error generating calendar link: {e}")
            reply_str = STATIC_REPLIES["fallback"].get(lang)
        
        user_sessions.pop(user_id, None)  # Clear session after use
        return {"reply": reply_str}
    

    # --- INTENT DETECTION LOGIC ---
    text_for_model, translation_failed = user_text, False
    if lang != 'en':
        try:
            translated = GoogleTranslator(source='auto', target='en').translate(user_text)
            if translated: text_for_model = translated
        except Exception as e:
            print(f"Translation failed: {e}")
            translation_failed = True
    
    if translation_failed:
        best_intent, score, raw_data = "translation_error", 1.0, None
    else:
        preds = predict_intent(text_for_model, top_k=1)
        best_intent, score = preds[0]
        if best_intent == "fallback":
            if any(k in user_text.lower() for k in ['outbreak', 'प्रकोप']): 
                best_intent = "outbreak_alert"
        
        raw_data = None
        if score > 0.4 and best_intent not in STATIC_REPLIES:
            collection_name = COLLECTION_MAPPING.get(best_intent)
            if collection_name:
                raw_data = fetch_response(collection_name, user_text, text_for_model)
        
        if not raw_data and best_intent not in STATIC_REPLIES:
            best_intent = "fallback"

    # --- SAVE CONTEXT FOR VACCINATION QUERIES ---
    if best_intent == "vaccination_query" and raw_data:
        first_vaccine_id = next(iter(raw_data))
        user_sessions[user_id] = { "state": "awaiting_dob", "vaccine_data": raw_data[first_vaccine_id] }

    reply_str = convert_to_whatsapp_string(best_intent, raw_data, lang=lang)
    print(f"Input: '{user_text}' | Intent: {best_intent}")
    return {"reply": reply_str}


# ---------------- FASTAPI & TWILIO (UPDATED) ----------------
# --- NEW: Ensure static directory exists for calendar files ---
STATIC_DIR = os.path.join(SCRIPT_DIR, "static")
if not os.path.exists(STATIC_DIR):
    os.makedirs(os.path.join(STATIC_DIR, "calendars"))
# --- END OF NEW BLOCK ---

app = FastAPI(title="Health Chatbot Backend")

# Mount the static directory to serve the .ics files
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.post("/predict")
async def predict(payload: dict):
    user_id = payload.get("user_id", "test_user")
    text = payload.get("text", "")
    if not text: raise HTTPException(status_code=400, detail="Text field is required")
    return generate_response(user_id, text)

@app.post("/twilio/webhook")
async def twilio_webhook(request: Request):
    form = await request.form()
    incoming_msg = form.get("Body", "").strip()
    user_id = form.get("From", "unknown_user") # Use phone number as a unique session ID
    if not incoming_msg: return Response(content="", media_type="application/xml")
    
    response = generate_response(user_id, incoming_msg)
    reply_message = response.get("reply", "")
    
    twiml = MessagingResponse()
    twiml.message(reply_message)
    
    return Response(content=str(twiml), media_type="application/xml; charset=utf-8")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}

