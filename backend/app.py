from flask import Flask, request, jsonify
from flask_cors import CORS
from utils import AudioFeatureExtractor
import numpy as np
import joblib
import os
import tempfile
import traceback
import json
from datetime import datetime
from uuid import uuid4
from functools import wraps
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication
app.config["SECRET_KEY"] = os.environ.get("APP_SECRET_KEY", "dev-secret-key-change-me")

# Initialize models and preprocessing objects
models = {}
scalers = {}
label_encoders = {}
feature_extractor = None
serializer = URLSafeTimedSerializer(app.config["SECRET_KEY"])

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
USERS_PATH = os.path.join(DATA_DIR, "users.json")
HISTORY_PATH = os.path.join(DATA_DIR, "analysis_history.json")


def ensure_data_files():
    """Create data directory and default JSON stores if they do not exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(USERS_PATH):
        with open(USERS_PATH, "w", encoding="utf-8") as f:
            json.dump({}, f)
    if not os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump({}, f)


def read_json(path, default):
    """Read JSON helper with safe fallback."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def write_json(path, payload):
    """Write JSON helper."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def get_users():
    return read_json(USERS_PATH, {})


def save_users(users):
    write_json(USERS_PATH, users)


def get_history():
    return read_json(HISTORY_PATH, {})


def save_history(history):
    write_json(HISTORY_PATH, history)


def create_token(email):
    return serializer.dumps({"email": email})


def decode_token(token):
    try:
        data = serializer.loads(token, max_age=60 * 60 * 24 * 7)  # 7 days
        return data.get("email")
    except (BadSignature, SignatureExpired):
        return None


def get_request_user():
    """Return authenticated user email if Authorization header is present."""
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    token = auth_header.split(" ", 1)[1].strip()
    return decode_token(token)


def require_auth(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        email = get_request_user()
        if not email:
            return jsonify({"error": "Authentication required"}), 401
        return fn(email, *args, **kwargs)

    return wrapper


def generate_ai_insights(emotion_result, depression_result):
    """Craft insight copy and wellbeing heuristics."""
    emotion_name = (emotion_result or {}).get("prediction")
    depression_label = (depression_result or {}).get("prediction")
    emotion_conf = (emotion_result or {}).get("confidence")
    depression_conf = (depression_result or {}).get("confidence")

    insights = []
    recommendations = []
    wellness_score = 82

    if emotion_name:
        insights.append(f"Primary emotional tone detected: {emotion_name}.")
        lowered = emotion_name.lower()
        if lowered in {"sad", "fearful", "angry", "disgust"}:
            recommendations.append("Schedule a mindful break or hydration check-in before the next session.")
            wellness_score -= 12
        elif lowered in {"happy", "calm", "surprised"}:
            recommendations.append("Positive affect detected—keep a consistent routine to preserve momentum.")
            wellness_score += 6
        if emotion_conf:
            insights.append(f"Emotion confidence: {emotion_conf}%.")

    if depression_label:
        if depression_label == "Depressed":
            insights.append("Speech markers align with a potentially low mood.")
            if depression_conf:
                insights.append(f"Depression indicator confidence: {depression_conf}%.")
            recommendations.append("Consider reaching out to a trusted contact or mental health professional.")
            recommendations.append("Capture another recording at a different time of day for comparison.")
            wellness_score -= 25
        else:
            insights.append("No strong depressive markers were detected.")
            if depression_conf:
                insights.append(f"Non-depressed confidence: {depression_conf}%.")
            recommendations.append("Maintain regular voice check-ins to monitor long-term trends.")
            wellness_score += 5

    wellness_score = max(10, min(100, wellness_score))
    if wellness_score >= 85:
        trend_label = "Thriving"
    elif wellness_score <= 45:
        trend_label = "Needs Attention"
    else:
        trend_label = "Stable"

    return {
        "insights": insights or ["Unable to generate insights without predictions."],
        "recommendations": recommendations or ["Collect another short sample to improve accuracy."],
        "wellness_score": wellness_score,
        "trend_label": trend_label,
    }


def persist_history(email, payload, source):
    """Persist last analysis for authenticated user."""
    history = get_history()
    entry = {
        "id": str(uuid4()),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "source": source or "upload",
        "emotion": payload.get("emotion"),
        "depression": payload.get("depression"),
        "insights": payload.get("insights"),
        "recommendations": payload.get("recommendations"),
        "wellness_score": payload.get("wellness_score"),
        "trend_label": payload.get("trend_label"),
    }
    user_entries = history.get(email, [])
    user_entries.insert(0, entry)
    history[email] = user_entries[:25]
    save_history(history)

def load_models():
    """Load trained models and preprocessing objects."""
    global models, scalers, label_encoders, feature_extractor
    
    model_dir = "model"
    
    try:
        # Load feature extractor
        extractor_path = os.path.join(model_dir, "feature_extractor.pkl")
        if os.path.exists(extractor_path):
            feature_extractor = joblib.load(extractor_path)
            print("✅ Feature extractor loaded")
        else:
            feature_extractor = AudioFeatureExtractor()
            print("⚠️ Using default feature extractor")
        
        # Load emotion classifier
        emotion_model_path = os.path.join(model_dir, "emotion_classifier.pkl")
        if os.path.exists(emotion_model_path):
            models['emotion'] = joblib.load(emotion_model_path)
            print("✅ Emotion classifier loaded")
        else:
            print("❌ Emotion classifier not found")
        
        # Load depression classifier
        depression_model_path = os.path.join(model_dir, "depression_classifier.pkl")
        if os.path.exists(depression_model_path):
            models['depression'] = joblib.load(depression_model_path)
            print("✅ Depression classifier loaded")
        else:
            print("❌ Depression classifier not found")
        
        # Load scalers
        for scaler_name in ['emotion', 'depression']:
            scaler_path = os.path.join(model_dir, f"{scaler_name}_scaler.pkl")
            if os.path.exists(scaler_path):
                scalers[scaler_name] = joblib.load(scaler_path)
                print(f"✅ {scaler_name} scaler loaded")
        
        # Load label encoders
        encoder_path = os.path.join(model_dir, "emotion_encoder.pkl")
        if os.path.exists(encoder_path):
            label_encoders['emotion'] = joblib.load(encoder_path)
            print("✅ Emotion label encoder loaded")
        
    except Exception as e:
        print(f"Error loading models: {e}")
        print(traceback.format_exc())

# Load models on startup
ensure_data_files()
load_models()

@app.route("/")
def home():
    return jsonify({
        "message": "Voice Emotion & Depression Analyzer Backend Running ✅",
        "available_models": list(models.keys()),
        "available_scalers": list(scalers.keys()),
        "available_encoders": list(label_encoders.keys())
    })

@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict emotion and depression from audio file.
    Expects 'file' or 'audio' field in form data.
    """
    try:
        # Check if audio file is uploaded
        audio_file = None
        if 'file' in request.files:
            audio_file = request.files['file']
        elif 'audio' in request.files:
            audio_file = request.files['audio']
        else:
            return jsonify({"error": "No audio file uploaded. Please use 'file' or 'audio' field."}), 400
        
        if audio_file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
            audio_file.save(temp_file.name)
            temp_path = temp_file.name
        
        try:
            # Extract features
            features = feature_extractor.extract_all_features(temp_path)
            if features is None or (isinstance(features, np.ndarray) and not np.isfinite(features).all()):
                return jsonify({"error": "Feature extraction failed or produced invalid values"}), 422
            
            results = {}
            
            # Emotion prediction
            if 'emotion' in models and 'emotion' in scalers and 'emotion' in label_encoders:
                try:
                    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
                    features_scaled = scalers['emotion'].transform([features])
                    emotion_pred = models['emotion'].predict(features_scaled)[0]
                    emotion_prob = models['emotion'].predict_proba(features_scaled)[0]
                    
                    # Get emotion name
                    emotion_name = label_encoders['emotion'].inverse_transform([emotion_pred])[0]
                    
                    # Get confidence
                    confidence = max(emotion_prob) * 100
                    
                    results['emotion'] = {
                        'prediction': emotion_name,
                        'confidence': round(confidence, 2)
                    }
                except Exception as e:
                    results['emotion'] = {"error": f"Emotion prediction failed: {str(e)}"}
            
            # Depression prediction
            if 'depression' in models and 'depression' in scalers:
                try:
                    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
                    features_scaled = scalers['depression'].transform([features])
                    depression_pred = models['depression'].predict(features_scaled)[0]
                    depression_prob = models['depression'].predict_proba(features_scaled)[0]
                    
                    # Get confidence
                    confidence = max(depression_prob) * 100
                    
                    results['depression'] = {
                        'prediction': 'Depressed' if depression_pred == 1 else 'Not Depressed',
                        'confidence': round(confidence, 2)
                    }
                except Exception as e:
                    results['depression'] = {"error": f"Depression prediction failed: {str(e)}"}
            
            # Legacy compatibility - return main prediction
            if 'depression' in results and 'prediction' in results['depression']:
                results['prediction'] = results['depression']['prediction']

            insights_payload = generate_ai_insights(results.get("emotion"), results.get("depression"))
            results.update(insights_payload)

            auth_email = get_request_user()
            if auth_email:
                source = request.form.get("source") or request.args.get("source") or "upload"
                persist_history(auth_email, results, source)
            
            return jsonify(results)
        
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_path)
            except:
                pass
    
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route("/emotion", methods=["POST"])
def predict_emotion():
    """
    Predict only emotion from audio file.
    """
    try:
        audio_file = request.files.get('file') or request.files.get('audio')
        if not audio_file:
            return jsonify({"error": "No audio file uploaded"}), 400
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
            audio_file.save(temp_file.name)
            temp_path = temp_file.name
        
        try:
            features = feature_extractor.extract_all_features(temp_path)
            if features is None:
                return jsonify({"error": "Feature extraction failed"}), 500
            
            if 'emotion' not in models or 'emotion' not in scalers:
                return jsonify({"error": "Emotion model not available"}), 500
            
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            features_scaled = scalers['emotion'].transform([features])
            emotion_pred = models['emotion'].predict(features_scaled)[0]
            emotion_prob = models['emotion'].predict_proba(features_scaled)[0]
            
            emotion_name = label_encoders['emotion'].inverse_transform([emotion_pred])[0]
            confidence = max(emotion_prob) * 100
            
            return jsonify({
                'emotion': emotion_name,
                'confidence': round(confidence, 2)
            })
        
        finally:
            try:
                os.unlink(temp_path)
            except:
                pass
    
    except Exception as e:
        return jsonify({"error": f"Emotion prediction failed: {str(e)}"}), 500

@app.route("/depression", methods=["POST"])
def predict_depression():
    """
    Predict only depression from audio file.
    """
    try:
        audio_file = request.files.get('file') or request.files.get('audio')
        if not audio_file:
            return jsonify({"error": "No audio file uploaded"}), 400

        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
            audio_file.save(temp_file.name)
            temp_path = temp_file.name
        
        try:
            features = feature_extractor.extract_all_features(temp_path)
            if features is None or (isinstance(features, np.ndarray) and not np.isfinite(features).all()):
                return jsonify({"error": "Feature extraction failed or produced invalid values"}), 422

            if 'depression' not in models or 'depression' not in scalers:
                return jsonify({"error": "Depression model not available"}), 500
            
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            features_scaled = scalers['depression'].transform([features])
            depression_pred = models['depression'].predict(features_scaled)[0]
            depression_prob = models['depression'].predict_proba(features_scaled)[0]
            
            confidence = max(depression_prob) * 100
            
            return jsonify({
                'depression': 'Depressed' if depression_pred == 1 else 'Not Depressed',
                'confidence': round(confidence, 2)
            })
        
        finally:
            try:
                os.unlink(temp_path)
            except:
                pass
    
    except Exception as e:
        return jsonify({"error": f"Depression prediction failed: {str(e)}"}), 500

@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "models_loaded": list(models.keys()),
        "scalers_loaded": list(scalers.keys()),
        "encoders_loaded": list(label_encoders.keys()),
        "auth_ready": True
    })


@app.post("/auth/register")
def register():
    """Register a new user."""
    payload = request.get_json() or {}
    name = (payload.get("name") or "").strip()
    email = (payload.get("email") or "").strip().lower()
    password = payload.get("password")

    if not name or not email or not password:
        return jsonify({"error": "Name, email, and password are required."}), 400

    users = get_users()
    if email in users:
        return jsonify({"error": "Email already registered."}), 409

    users[email] = {
        "id": str(uuid4()),
        "name": name,
        "email": email,
        "password": generate_password_hash(password),
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    save_users(users)

    token = create_token(email)
    return jsonify({
        "token": token,
        "user": {
            "name": name,
            "email": email
        }
    })


@app.post("/auth/login")
def login():
    """Authenticate user credentials."""
    payload = request.get_json() or {}
    email = (payload.get("email") or "").strip().lower()
    password = payload.get("password") or ""

    users = get_users()
    user = users.get(email)
    if not user or not check_password_hash(user["password"], password):
        return jsonify({"error": "Invalid credentials."}), 401

    token = create_token(email)
    return jsonify({
        "token": token,
        "user": {
            "name": user["name"],
            "email": user["email"]
        }
    })


@app.get("/auth/me")
@require_auth
def me(email):
    """Return profile for authenticated user."""
    users = get_users()
    user = users.get(email)
    return jsonify({
        "user": {
            "name": user.get("name"),
            "email": user.get("email"),
            "created_at": user.get("created_at")
        }
    })



@app.get("/analysis/history")
@require_auth
def analysis_history(email):
    """Return latest saved analyses."""
    history = get_history()
    entries = history.get(email, [])
    return jsonify({
        "history": entries,
        "count": len(entries)
    })

if __name__ == "__main__":
    print("🚀 Starting Voice Emotion & Depression Analyzer Backend...")
    app.run(debug=True, host='0.0.0.0', port=5000)
