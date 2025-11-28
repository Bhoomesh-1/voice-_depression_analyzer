#!/usr/bin/env python3
"""
Test script to verify the voice emotion and depression analyzer system.
"""

import os
import sys
import numpy as np
from data_loader import RAVDESSDataLoader
from utils import AudioFeatureExtractor

def test_data_loader():
    """Test the data loader functionality."""
    print("🧪 Testing Data Loader...")
    
    loader = RAVDESSDataLoader("dataset")
    
    # Test with a small subset
    audio_paths, emotions, depression_labels = loader.load_dataset(max_files_per_actor=2)
    
    if len(audio_paths) == 0:
        print("❌ No audio files found. Check dataset path.")
        return False
    
    print(f"✅ Loaded {len(audio_paths)} audio files")
    print(f"✅ Found {len(set(emotions))} different emotions")
    print(f"✅ Depression indicators: {sum(depression_labels)}/{len(depression_labels)}")
    
    return True

def test_feature_extraction():
    """Test the feature extraction functionality."""
    print("\n🧪 Testing Feature Extraction...")
    
    loader = RAVDESSDataLoader("dataset")
    extractor = AudioFeatureExtractor()
    
    # Get a sample file
    audio_paths, _, _ = loader.load_dataset(max_files_per_actor=1)
    
    if len(audio_paths) == 0:
        print("❌ No audio files available for testing")
        return False
    
    sample_file = audio_paths[0]
    print(f"Testing with: {os.path.basename(sample_file)}")
    
    # Extract features
    features = extractor.extract_all_features(sample_file)
    
    if features is None:
        print("❌ Feature extraction failed")
        return False
    
    print(f"✅ Extracted {len(features)} features")
    print(f"✅ Feature shape: {features.shape}")
    print(f"✅ Feature range: [{np.min(features):.3f}, {np.max(features):.3f}]")
    
    return True

def test_model_loading():
    """Test if models can be loaded."""
    print("\n🧪 Testing Model Loading...")
    
    model_dir = "model"
    
    if not os.path.exists(model_dir):
        print("❌ Model directory not found. Run training first.")
        return False
    
    # Check for required model files
    required_files = [
        "emotion_classifier.pkl",
        "depression_classifier.pkl", 
        "emotion_scaler.pkl",
        "depression_scaler.pkl",
        "emotion_encoder.pkl",
        "feature_extractor.pkl"
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(os.path.join(model_dir, file)):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing model files: {missing_files}")
        print("Run 'python quick_train.py' to train models first.")
        return False
    
    print("✅ All model files found")
    
    # Try to load models
    try:
        import joblib
        
        emotion_model = joblib.load(os.path.join(model_dir, "emotion_classifier.pkl"))
        depression_model = joblib.load(os.path.join(model_dir, "depression_classifier.pkl"))
        emotion_scaler = joblib.load(os.path.join(model_dir, "emotion_scaler.pkl"))
        depression_scaler = joblib.load(os.path.join(model_dir, "depression_scaler.pkl"))
        emotion_encoder = joblib.load(os.path.join(model_dir, "emotion_encoder.pkl"))
        feature_extractor = joblib.load(os.path.join(model_dir, "feature_extractor.pkl"))
        
        print("✅ All models loaded successfully")
        return True
        
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return False

def test_full_pipeline():
    """Test the complete prediction pipeline."""
    print("\n🧪 Testing Full Prediction Pipeline...")
    
    # Load test data
    loader = RAVDESSDataLoader("dataset")
    audio_paths, emotions, depression_labels = loader.load_dataset(max_files_per_actor=1)
    
    if len(audio_paths) == 0:
        print("❌ No test data available")
        return False
    
    # Load models
    try:
        import joblib
        
        model_dir = "model"
        emotion_model = joblib.load(os.path.join(model_dir, "emotion_classifier.pkl"))
        depression_model = joblib.load(os.path.join(model_dir, "depression_classifier.pkl"))
        emotion_scaler = joblib.load(os.path.join(model_dir, "emotion_scaler.pkl"))
        depression_scaler = joblib.load(os.path.join(model_dir, "depression_scaler.pkl"))
        emotion_encoder = joblib.load(os.path.join(model_dir, "emotion_encoder.pkl"))
        feature_extractor = joblib.load(os.path.join(model_dir, "feature_extractor.pkl"))
        
    except Exception as e:
        print(f"❌ Cannot load models: {e}")
        return False
    
    # Test prediction
    test_file = audio_paths[0]
    true_emotion = emotions[0]
    true_depression = depression_labels[0]
    
    print(f"Testing with: {os.path.basename(test_file)}")
    print(f"True emotion: {true_emotion}")
    print(f"True depression: {'Depressed' if true_depression else 'Not Depressed'}")
    
    # Extract features
    features = feature_extractor.extract_all_features(test_file)
    if features is None:
        print("❌ Feature extraction failed")
        return False
    
    # Make predictions
    try:
        # Emotion prediction
        features_scaled = emotion_scaler.transform([features])
        emotion_pred = emotion_model.predict(features_scaled)[0]
        emotion_prob = emotion_model.predict_proba(features_scaled)[0]
        emotion_name = emotion_encoder.inverse_transform([emotion_pred])[0]
        emotion_confidence = max(emotion_prob) * 100
        
        # Depression prediction
        features_scaled = depression_scaler.transform([features])
        depression_pred = depression_model.predict(features_scaled)[0]
        depression_prob = depression_model.predict_proba(features_scaled)[0]
        depression_confidence = max(depression_prob) * 100
        
        print(f"✅ Emotion prediction: {emotion_name} (confidence: {emotion_confidence:.1f}%)")
        print(f"✅ Depression prediction: {'Depressed' if depression_pred else 'Not Depressed'} (confidence: {depression_confidence:.1f}%)")
        
        return True
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Voice Emotion & Depression Analyzer - System Test")
    print("=" * 60)
    
    tests = [
        ("Data Loader", test_data_loader),
        ("Feature Extraction", test_feature_extraction),
        ("Model Loading", test_model_loading),
        ("Full Pipeline", test_full_pipeline)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Run 'python app.py' to start the server")
        print("2. Test with your frontend application")
    else:
        print("\n⚠️ Some tests failed. Please check the issues above.")
        if not any(name == "Model Loading" and result for name, result in results):
            print("💡 Run 'python quick_train.py' to train the models first.")
    
    return 0 if passed == len(results) else 1

if __name__ == "__main__":
    sys.exit(main())
