# Voice Emotion & Depression Analyzer Backend

A comprehensive backend system for analyzing emotions and depression indicators from voice recordings using machine learning.

## Features

- **Emotion Classification**: Detects 8 different emotions (neutral, calm, happy, sad, angry, fearful, disgust, surprised)
- **Depression Detection**: Identifies potential depression indicators based on emotional patterns
- **Real-time Analysis**: Supports both file upload and live recording analysis
- **Secure Workspace**: Email/password auth with private history and profile endpoints
- **Comprehensive Features**: Extracts 200+ audio features including MFCC, spectral, prosodic, and rhythm features
- **Multiple ML Models**: Uses Random Forest, Gradient Boosting, SVM, and Logistic Regression

## Dataset

This system uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset:
- 24 actors (12 male, 12 female)
- 8 emotions per actor
- High-quality audio recordings
- Professional emotional speech

## Installation

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure Dataset Structure**:
   ```
   backend/
   ├── dataset/
   │   ├── Actor_01/
   │   ├── Actor_02/
   │   ├── ...
   │   └── Actor_24/
   ├── model/          # (will be created after training)
   └── ...
   ```

## Quick Start

### 1. Train the Models

Run the quick training script:
```bash
python quick_train.py
```

Choose training option:
- **Quick training** (10 files/actor): ~5-10 minutes
- **Standard training** (30 files/actor): ~15-30 minutes  
- **Full training** (all files): ~1-2 hours

### 2. Start the Server

```bash
python app.py
```

The server will start on `http://localhost:5000`

### 3. Test the API

Check if everything is working:
```bash
curl http://localhost:5000/health
```

## Configuration

- **Secret key**: set `APP_SECRET_KEY` in your shell (or `.env`) to secure auth tokens.  
  PowerShell example: `setx APP_SECRET_KEY "super-secret"`
- **Data directory**: user accounts and analysis history persist inside `backend/data/`.  
  Back up or delete this folder to reset your workspace.

## API Endpoints

### Main Prediction Endpoint
```http
POST /predict
Content-Type: multipart/form-data

Form Data:
- file: audio file (wav, mp3, etc.)
```

**Response:**
```json
{
  "emotion": {
    "prediction": "happy",
    "confidence": 85.2
  },
  "depression": {
    "prediction": "Not Depressed", 
    "confidence": 78.5
  },
  "prediction": "Not Depressed",
  "insights": [
    "Primary emotional tone detected: happy.",
    "No strong depressive markers were detected."
  ],
  "recommendations": [
    "Maintain regular voice check-ins to monitor long-term trends."
  ],
  "wellness_score": 88,
  "trend_label": "Thriving"
}
```

### Emotion Only
```http
POST /emotion
```

**Response:**
```json
{
  "emotion": "sad",
  "confidence": 92.1
}
```

### Depression Only
```http
POST /depression
```

**Response:**
```json
{
  "depression": "Depressed",
  "confidence": 67.8
}
```

### Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "models_loaded": ["emotion", "depression"],
  "scalers_loaded": ["emotion", "depression"],
  "encoders_loaded": ["emotion"],
  "auth_ready": true
}
```

### Authentication & History

#### Register
```http
POST /auth/register
Content-Type: application/json

{
  "name": "Avery Lee",
  "email": "avery@example.com",
  "password": "securepass"
}
```
**Response**
```json
{
  "token": "JWT-LIKE-TOKEN",
  "user": {
    "name": "Avery Lee",
    "email": "avery@example.com"
  }
}
```

#### Login
```http
POST /auth/login
```
Same payload/response shape as register. Save the returned token and send it as  
`Authorization: Bearer <token>` for protected endpoints.

#### Profile
```http
GET /auth/me
Authorization: Bearer <token>
```
Returns the authenticated user's profile.

#### Analysis History
```http
GET /analysis/history
Authorization: Bearer <token>
```
Returns the latest 25 analyses (emotion, depression, insights, wellness score, timestamps).  
History entries are automatically created when an authenticated request hits `/predict`.

## Architecture

### Feature Extraction Pipeline
- **MFCC Features**: 78 features (13 coefficients × 6 statistics)
- **Spectral Features**: 16 features (centroid, rolloff, bandwidth, ZCR)
- **Chroma Features**: 48 features (12 chroma × 4 statistics)
- **Mel Features**: 512 features (128 mel bins × 4 statistics)
- **Contrast Features**: 28 features (7 contrast bands × 4 statistics)
- **Rhythm Features**: 5 features (tempo, RMS energy statistics)
- **Prosodic Features**: 5 features (pitch statistics)

**Total: 692 features per audio sample**

### Machine Learning Pipeline
1. **Data Loading**: Parse RAVDESS dataset structure
2. **Feature Extraction**: Extract comprehensive audio features
3. **Preprocessing**: StandardScaler normalization
4. **Model Training**: Multiple algorithms with cross-validation
5. **Model Selection**: Best performing model for each task
6. **Inference**: Real-time prediction with confidence scores

### Models Used
- **Random Forest**: Ensemble method with 100 trees
- **Gradient Boosting**: Sequential ensemble learning
- **Support Vector Machine**: RBF kernel classification
- **Logistic Regression**: Linear classification with regularization

## File Structure

```
backend/
├── app.py                 # Flask API server
├── train_models.py        # Model training pipeline
├── quick_train.py         # Quick training script
├── data_loader.py         # RAVDESS dataset loader
├── utils.py              # Feature extraction utilities
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── dataset/              # RAVDESS dataset
│   ├── Actor_01/
│   ├── Actor_02/
│   └── ...
└── model/                # Trained models (created after training)
    ├── emotion_classifier.pkl
    ├── depression_classifier.pkl
    ├── emotion_scaler.pkl
    ├── depression_scaler.pkl
    ├── emotion_encoder.pkl
    └── feature_extractor.pkl
```

## Troubleshooting

### Common Issues

1. **"Model not found" error**:
   - Run `python quick_train.py` to train models first

2. **"Feature extraction failed"**:
   - Check audio file format (supports wav, mp3, flac, etc.)
   - Ensure audio is not corrupted
   - Minimum duration: 0.5 seconds

3. **Memory issues during training**:
   - Reduce `max_files_per_actor` in training script
   - Use option 1 (quick training) for limited resources

4. **CORS errors in frontend**:
   - Backend includes `flask-cors` for cross-origin requests
   - Ensure frontend calls `http://localhost:5000`

### Performance Tips

- **For production**: Use option 3 (full training) for best accuracy
- **For development**: Use option 1 (quick training) for faster iteration
- **Audio quality**: Higher quality audio gives better results
- **Audio length**: 2-5 seconds is optimal for analysis

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is for educational and research purposes. Please ensure compliance with the RAVDESS dataset license terms.

## Acknowledgments

- **RAVDESS Dataset**: Ryerson Audio-Visual Database of Emotional Speech and Song
- **librosa**: Audio analysis library
- **scikit-learn**: Machine learning library
- **Flask**: Web framework
