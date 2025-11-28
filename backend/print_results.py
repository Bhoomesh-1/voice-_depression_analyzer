#!/usr/bin/env python3
"""
Script to print emotion recognition and depression detection results tables.
This script can either load existing results or generate placeholder tables.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from data_loader import RAVDESSDataLoader
from utils import AudioFeatureExtractor

class ResultsPrinter:
    """
    Class to print and format model evaluation results.
    """
    
    def __init__(self, model_path="model", dataset_path="dataset"):
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.results = {}
        
    def load_existing_results(self):
        """
        Load existing results from metrics files if they exist.
        """
        metrics_files = {
            'emotion': 'emotion_metrics.json',
            'depression': 'depression_metrics.json'
        }
        
        for task, filename in metrics_files.items():
            filepath = os.path.join(self.model_path, filename)
            if os.path.exists(filepath):
                try:
                    with open(filepath, 'r') as f:
                        self.results[task] = json.load(f)
                    print(f"✅ Loaded {task} results from {filename}")
                except Exception as e:
                    print(f"⚠️ Could not load {task} results: {e}")
            else:
                print(f"ℹ️ No existing {task} results found")
    
    def evaluate_models(self, max_files_per_actor=20):
        """
        Evaluate all models on held-out test set and generate results.
        """
        print("🔍 Evaluating all models on held-out test set...")
        
        # Load data
        loader = RAVDESSDataLoader(self.dataset_path)
        extractor = AudioFeatureExtractor()
        
        audio_paths, emotions, depression_labels = loader.load_dataset(max_files_per_actor)
        
        # Extract features
        print(f"Extracting features from {len(audio_paths)} files...")
        features_list = []
        valid_indices = []
        
        for i, audio_path in enumerate(audio_paths):
            if i % 50 == 0:
                print(f"Processing file {i+1}/{len(audio_paths)}")
            
            features = extractor.extract_all_features(audio_path)
            if features is not None:
                features_list.append(features)
                valid_indices.append(i)
        
        # Filter labels
        valid_emotions = [emotions[i] for i in valid_indices]
        valid_depression_labels = [depression_labels[i] for i in valid_indices]
        
        X = np.array(features_list)
        y_emotion = np.array(valid_emotions)
        y_depression = np.array(valid_depression_labels)
        
        # Initialize models for evaluation
        from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        
        # Emotion recognition evaluation
        print("\n📊 Evaluating emotion recognition...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_emotion, test_size=0.2, random_state=42, stratify=y_emotion
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Encode labels
        label_encoder = LabelEncoder()
        y_train_encoded = label_encoder.fit_transform(y_train)
        y_test_encoded = label_encoder.transform(y_test)
        
        # Define models
        models = {
            'rf': RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight='balanced_subsample'),
            'hgb': HistGradientBoostingClassifier(random_state=42, early_stopping=True, validation_fraction=0.1, max_iter=300),
            'lr': LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs', class_weight='balanced')
        }
        
        emotion_results = {}
        for model_name, model in models.items():
            print(f"  Training {model_name.upper()}...")
            model.fit(X_train_scaled, y_train_encoded)
            y_pred = model.predict(X_test_scaled)
            
            emotion_results[model_name] = {
                'accuracy': float(accuracy_score(y_test_encoded, y_pred)),
                'precision_macro': float(precision_score(y_test_encoded, y_pred, average='macro', zero_division=0)),
                'recall_macro': float(recall_score(y_test_encoded, y_pred, average='macro', zero_division=0)),
                'f1_macro': float(f1_score(y_test_encoded, y_pred, average='macro', zero_division=0))
            }
        
        self.results['emotion'] = emotion_results
        
        # Depression detection evaluation
        print("📊 Evaluating depression detection...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_depression, test_size=0.2, random_state=42, stratify=y_depression
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        depression_results = {}
        for model_name, model in models.items():
            print(f"  Training {model_name.upper()}...")
            
            # Check if we have both classes for depression detection
            unique_classes = np.unique(y_train)
            if len(unique_classes) < 2:
                print(f"    Warning: Only {len(unique_classes)} class(es) found in depression data. Skipping {model_name}.")
                depression_results[model_name] = {
                    'accuracy': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1': 0.0
                }
                continue
            
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            depression_results[model_name] = {
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'precision': float(precision_score(y_test, y_pred, zero_division=0)),
                'recall': float(recall_score(y_test, y_pred, zero_division=0)),
                'f1': float(f1_score(y_test, y_pred))
            }
        
        self.results['depression'] = depression_results
        
        print("✅ All model evaluations completed!")
        return True
    
    def print_emotion_recognition_table(self):
        """
        Print emotion recognition results table.
        """
        print("\n" + "="*80)
        print("EMOTION RECOGNITION (Multi-class) on RAVDESS Speech Subset (Held-out Test)")
        print("="*80)
        
        # Table header
        print(f"{'Model':<20} {'Acc':<8} {'P_macro':<10} {'R_macro':<10} {'F1_macro':<10}")
        print("-" * 80)
        
        # Check if we have results
        if 'emotion' in self.results:
            results = self.results['emotion']
            # Print all models
            print(f"{'Untuned RF':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            
            if 'rf' in results:
                rf_results = results['rf']
                print(f"{'Tuned RF (ours)':<20} {rf_results['accuracy']:<8.3f} {rf_results['precision_macro']:<10.3f} {rf_results['recall_macro']:<10.3f} {rf_results['f1_macro']:<10.3f}")
            else:
                print(f"{'Tuned RF (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            
            if 'hgb' in results:
                hgb_results = results['hgb']
                print(f"{'Tuned HGB (ours)':<20} {hgb_results['accuracy']:<8.3f} {hgb_results['precision_macro']:<10.3f} {hgb_results['recall_macro']:<10.3f} {hgb_results['f1_macro']:<10.3f}")
            else:
                print(f"{'Tuned HGB (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            
            if 'lr' in results:
                lr_results = results['lr']
                print(f"{'Tuned LR (ours)':<20} {lr_results['accuracy']:<8.3f} {lr_results['precision_macro']:<10.3f} {lr_results['recall_macro']:<10.3f} {lr_results['f1_macro']:<10.3f}")
            else:
                print(f"{'Tuned LR (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
        else:
            # Placeholder table
            print(f"{'Untuned RF':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            print(f"{'Tuned RF (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            print(f"{'Tuned HGB (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            print(f"{'Tuned LR (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
    
    def print_depression_detection_table(self):
        """
        Print depression detection results table.
        """
        print("\n" + "="*80)
        print("DEPRESSION-INDICATOR DETECTION (Binary) on RAVDESS-derived Labels")
        print("="*80)
        
        # Table header
        print(f"{'Model':<20} {'Acc':<8} {'Precision':<10} {'Recall':<10} {'F1':<10}")
        print("-" * 80)
        
        # Check if we have results
        if 'depression' in self.results:
            results = self.results['depression']
            # Print all models
            print(f"{'Untuned RF':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            
            if 'rf' in results:
                rf_results = results['rf']
                print(f"{'Tuned RF (ours)':<20} {rf_results['accuracy']:<8.3f} {rf_results['precision']:<10.3f} {rf_results['recall']:<10.3f} {rf_results['f1']:<10.3f}")
            else:
                print(f"{'Tuned RF (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            
            if 'hgb' in results:
                hgb_results = results['hgb']
                print(f"{'Tuned HGB (ours)':<20} {hgb_results['accuracy']:<8.3f} {hgb_results['precision']:<10.3f} {hgb_results['recall']:<10.3f} {hgb_results['f1']:<10.3f}")
            else:
                print(f"{'Tuned HGB (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            
            if 'lr' in results:
                lr_results = results['lr']
                print(f"{'Tuned LR (ours)':<20} {lr_results['accuracy']:<8.3f} {lr_results['precision']:<10.3f} {lr_results['recall']:<10.3f} {lr_results['f1']:<10.3f}")
            else:
                print(f"{'Tuned LR (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
        else:
            # Placeholder table
            print(f"{'Untuned RF':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            print(f"{'Tuned RF (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            print(f"{'Tuned HGB (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
            print(f"{'Tuned LR (ours)':<20} {'–':<8} {'–':<10} {'–':<10} {'–':<10}")
    
    def print_all_results(self):
        """
        Print both result tables.
        """
        print("🎤 VOICE EMOTION & DEPRESSION ANALYZER - RESULTS")
        print("="*80)
        
        # Try to load existing results first
        self.load_existing_results()
        
        # If no results found, try to evaluate models
        if not self.results:
            print("\nNo existing results found. Attempting to evaluate models...")
            if not self.evaluate_models():
                print("⚠️ Could not evaluate models. Showing placeholder tables.")
        
        # Print tables
        self.print_emotion_recognition_table()
        self.print_depression_detection_table()
        
        print("\n" + "="*80)
        print("NOTES:")
        print("• Acc = Accuracy")
        print("• P_macro = Precision (macro-averaged)")
        print("• R_macro = Recall (macro-averaged)")
        print("• F1_macro = F1-score (macro-averaged)")
        print("• '–' indicates results not available")
        print("="*80)

def main():
    """
    Main function to print results.
    """
    printer = ResultsPrinter()
    printer.print_all_results()

if __name__ == "__main__":
    main()
