import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

from data_loader import RAVDESSDataLoader
from utils import AudioFeatureExtractor

class ModelTrainer:
    """
    Train emotion classification and depression detection models.
    """
    
    def __init__(self, dataset_path="dataset", model_save_path="model"):
        self.dataset_path = dataset_path
        self.model_save_path = model_save_path
        self.data_loader = RAVDESSDataLoader(dataset_path)
        self.feature_extractor = AudioFeatureExtractor()
        
        # Create model directory if it doesn't exist
        os.makedirs(model_save_path, exist_ok=True)
        
        # Initialize models
        self.models = {
            'emotion_classifier': {
                'rf': RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight='balanced_subsample'),
                'hgb': HistGradientBoostingClassifier(random_state=42, early_stopping=True, validation_fraction=0.1, max_iter=300),
                'lr': LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs', class_weight='balanced')
            },
            'depression_classifier': {
                'rf': RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight='balanced_subsample'),
                'hgb': HistGradientBoostingClassifier(random_state=42, early_stopping=True, validation_fraction=0.1, max_iter=300),
                'lr': LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs', class_weight='balanced')
            }
        }
        
        self.scalers = {}
        self.label_encoders = {}
        self.best_models = {}
    
    def load_and_preprocess_data(self, max_files_per_actor=20):
        """
        Load dataset and extract features.
        
        Args:
            max_files_per_actor: Maximum number of files to load per actor
        """
        print("Loading dataset...")
        audio_paths, emotions, depression_labels = self.data_loader.load_dataset(max_files_per_actor)
        
        print(f"Extracting features from {len(audio_paths)} audio files...")
        features_list = []
        valid_indices = []
        
        for i, audio_path in enumerate(audio_paths):
            if i % 50 == 0:
                print(f"Processing file {i+1}/{len(audio_paths)}")
            
            features = self.feature_extractor.extract_all_features(audio_path)
            if features is not None:
                features_list.append(features)
                valid_indices.append(i)
        
        # Filter labels to match valid features
        valid_emotions = [emotions[i] for i in valid_indices]
        valid_depression_labels = [depression_labels[i] for i in valid_indices]
        
        X = np.array(features_list)
        y_emotion = np.array(valid_emotions)
        y_depression = np.array(valid_depression_labels)
        
        print(f"Successfully extracted features from {len(X)} files")
        print(f"Feature vector shape: {X.shape}")
        print(f"Emotion distribution: {pd.Series(y_emotion).value_counts().to_dict()}")
        print(f"Depression distribution: {pd.Series(y_depression).value_counts().to_dict()}")
        
        return X, y_emotion, y_depression
    
    def train_emotion_classifier(self, X, y_emotion):
        """
        Train emotion classification models.
        """
        print("\n" + "="*50)
        print("TRAINING EMOTION CLASSIFIER")
        print("="*50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_emotion, test_size=0.2, random_state=42, stratify=y_emotion
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers['emotion'] = scaler
        
        # Encode labels
        label_encoder = LabelEncoder()
        y_train_encoded = label_encoder.fit_transform(y_train)
        y_test_encoded = label_encoder.transform(y_test)
        self.label_encoders['emotion'] = label_encoder
        
        best_score = 0
        best_model_name = None
        
        # Train and evaluate each model
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for model_name, model in self.models['emotion_classifier'].items():
            print(f"\nTraining {model_name.upper()}...")
            
            # Optional light tuning for RF/HGB
            tuned_model = model
            if model_name == 'rf':
                param_grid = { 'n_estimators': [200, 300, 400], 'max_depth': [None, 20], 'min_samples_leaf': [1, 2] }
                grid = GridSearchCV(model, param_grid, scoring='f1_macro', cv=3, n_jobs=-1, verbose=0)
                grid.fit(X_train_scaled, y_train_encoded)
                tuned_model = grid.best_estimator_
                print(f"Best RF params: {grid.best_params_}")
            elif model_name == 'hgb':
                param_grid = { 'max_depth': [None, 8, 12], 'learning_rate': [0.05, 0.1] }
                grid = GridSearchCV(model, param_grid, scoring='f1_macro', cv=3, n_jobs=-1, verbose=0)
                grid.fit(X_train_scaled, y_train_encoded)
                tuned_model = grid.best_estimator_
                print(f"Best HGB params: {grid.best_params_}")
            else:
                tuned_model.fit(X_train_scaled, y_train_encoded)
            
            # Cross-validation
            cv_scores = cross_val_score(tuned_model, X_train_scaled, y_train_encoded, cv=skf, n_jobs=-1, scoring='f1_macro')
            print(f"CV f1-macro: {cv_scores} | mean={cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            # Test evaluation
            y_pred = tuned_model.predict(X_test_scaled)
            test_accuracy = accuracy_score(y_test_encoded, y_pred)
            test_f1 = f1_score(y_test_encoded, y_pred, average='macro')
            test_precision = precision_score(y_test_encoded, y_pred, average='macro', zero_division=0)
            test_recall = recall_score(y_test_encoded, y_pred, average='macro', zero_division=0)
            print(f"Test: acc={test_accuracy:.4f} f1_macro={test_f1:.4f} precision={test_precision:.4f} recall={test_recall:.4f}")
            
            # Keep track of best model
            if cv_scores.mean() > best_score:
                best_score = cv_scores.mean()
                best_model_name = model_name
                self.best_models['emotion'] = tuned_model
        
        print(f"\nBest emotion classifier: {best_model_name} (CV score: {best_score:.4f})")
        
        # Final evaluation on test set
        y_pred = self.best_models['emotion'].predict(X_test_scaled)
        print("\nFinal Emotion Classification Report:")
        print(classification_report(y_test_encoded, y_pred, 
                                  target_names=label_encoder.classes_))
        # Save metrics
        self._save_metrics('emotion', {
            'cv_f1_macro': float(best_score),
            'test_accuracy': float(accuracy_score(y_test_encoded, y_pred)),
            'test_f1_macro': float(f1_score(y_test_encoded, y_pred, average='macro')),
            'test_precision_macro': float(precision_score(y_test_encoded, y_pred, average='macro', zero_division=0)),
            'test_recall_macro': float(recall_score(y_test_encoded, y_pred, average='macro', zero_division=0))
        })
        
        return self.best_models['emotion']
    
    def train_depression_classifier(self, X, y_depression):
        """
        Train depression detection models.
        """
        print("\n" + "="*50)
        print("TRAINING DEPRESSION CLASSIFIER")
        print("="*50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_depression, test_size=0.2, random_state=42, stratify=y_depression
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers['depression'] = scaler
        
        best_score = 0
        best_model_name = None
        
        # Train and evaluate each model
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for model_name, model in self.models['depression_classifier'].items():
            print(f"\nTraining {model_name.upper()}...")
            
            tuned_model = model
            if model_name == 'rf':
                param_grid = { 'n_estimators': [200, 300, 400], 'max_depth': [None, 12, 20], 'min_samples_leaf': [1, 2] }
                grid = GridSearchCV(model, param_grid, scoring='f1', cv=3, n_jobs=-1, verbose=0)
                grid.fit(X_train_scaled, y_train)
                tuned_model = grid.best_estimator_
                print(f"Best RF params: {grid.best_params_}")
            elif model_name == 'hgb':
                param_grid = { 'max_depth': [None, 8, 12], 'learning_rate': [0.05, 0.1] }
                grid = GridSearchCV(model, param_grid, scoring='f1', cv=3, n_jobs=-1, verbose=0)
                grid.fit(X_train_scaled, y_train)
                tuned_model = grid.best_estimator_
                print(f"Best HGB params: {grid.best_params_}")
            else:
                tuned_model.fit(X_train_scaled, y_train)
            
            # Cross-validation
            cv_scores = cross_val_score(tuned_model, X_train_scaled, y_train, cv=skf, n_jobs=-1, scoring='f1')
            print(f"CV f1: {cv_scores} | mean={cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            # Test evaluation
            y_pred = tuned_model.predict(X_test_scaled)
            test_accuracy = accuracy_score(y_test, y_pred)
            test_f1 = f1_score(y_test, y_pred)
            test_precision = precision_score(y_test, y_pred, zero_division=0)
            test_recall = recall_score(y_test, y_pred, zero_division=0)
            print(f"Test: acc={test_accuracy:.4f} f1={test_f1:.4f} precision={test_precision:.4f} recall={test_recall:.4f}")
            
            # Keep track of best model
            if cv_scores.mean() > best_score:
                best_score = cv_scores.mean()
                best_model_name = model_name
                self.best_models['depression'] = tuned_model
        
        print(f"\nBest depression classifier: {best_model_name} (CV score: {best_score:.4f})")
        
        # Final evaluation on test set
        y_pred = self.best_models['depression'].predict(X_test_scaled)
        print("\nFinal Depression Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Normal', 'Depression']))
        self._save_metrics('depression', {
            'cv_f1': float(best_score),
            'test_accuracy': float(accuracy_score(y_test, y_pred)),
            'test_f1': float(f1_score(y_test, y_pred)),
            'test_precision': float(precision_score(y_test, y_pred, zero_division=0)),
            'test_recall': float(recall_score(y_test, y_pred, zero_division=0))
        })
        
        return self.best_models['depression']
    
    def save_models(self):
        """
        Save trained models and preprocessing objects.
        """
        print("\n" + "="*50)
        print("SAVING MODELS")
        print("="*50)
        
        # Save emotion classifier
        if 'emotion' in self.best_models:
            emotion_model_path = os.path.join(self.model_save_path, 'emotion_classifier.pkl')
            joblib.dump(self.best_models['emotion'], emotion_model_path)
            print(f"Emotion classifier saved to: {emotion_model_path}")
        
        # Save depression classifier
        if 'depression' in self.best_models:
            depression_model_path = os.path.join(self.model_save_path, 'depression_classifier.pkl')
            joblib.dump(self.best_models['depression'], depression_model_path)
            print(f"Depression classifier saved to: {depression_model_path}")
        
        # Save scalers
        for scaler_name, scaler in self.scalers.items():
            scaler_path = os.path.join(self.model_save_path, f'{scaler_name}_scaler.pkl')
            joblib.dump(scaler, scaler_path)
            print(f"{scaler_name} scaler saved to: {scaler_path}")
        
        # Save label encoders
        for encoder_name, encoder in self.label_encoders.items():
            encoder_path = os.path.join(self.model_save_path, f'{encoder_name}_encoder.pkl')
            joblib.dump(encoder, encoder_path)
            print(f"{encoder_name} encoder saved to: {encoder_path}")
        
        # Save feature extractor
        extractor_path = os.path.join(self.model_save_path, 'feature_extractor.pkl')
        joblib.dump(self.feature_extractor, extractor_path)
        print(f"Feature extractor saved to: {extractor_path}")
        
        print("\nAll models saved successfully!")

    def _save_metrics(self, name: str, metrics: dict):
        try:
            path = os.path.join(self.model_save_path, f"{name}_metrics.json")
            import json
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, indent=2)
            print(f"Saved {name} metrics to {path}")
        except Exception as e:
            print(f"Warning: failed to save metrics for {name}: {e}")
    
    def train_all_models(self, max_files_per_actor=20):
        """
        Train both emotion and depression classifiers.
        """
        print("Starting model training...")
        
        # Load and preprocess data
        X, y_emotion, y_depression = self.load_and_preprocess_data(max_files_per_actor)
        
        # Train emotion classifier
        self.train_emotion_classifier(X, y_emotion)
        
        # Train depression classifier
        self.train_depression_classifier(X, y_depression)
        
        # Save all models
        self.save_models()
        
        print("\n" + "="*50)
        print("TRAINING COMPLETED!")
        print("="*50)

def main():
    """
    Main training function.
    """
    trainer = ModelTrainer()
    
    # Train models with a subset of data for faster training
    # Increase max_files_per_actor for better performance
    trainer.train_all_models(max_files_per_actor=30)

if __name__ == "__main__":
    main()
