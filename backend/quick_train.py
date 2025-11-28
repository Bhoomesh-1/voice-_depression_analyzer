#!/usr/bin/env python3
"""
Quick training script for the voice emotion and depression analyzer.
This script will train models using the RAVDESS dataset.
"""

import os
import sys
from train_models import ModelTrainer

def main():
    """
    Main function to train the models.
    """
    print("🎤 Voice Emotion & Depression Analyzer - Model Training")
    print("=" * 60)
    
    # Check if dataset exists
    dataset_path = "dataset"
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at {dataset_path}")
        print("Please ensure the RAVDESS dataset is in the 'dataset' directory")
        return
    
    # Initialize trainer
    trainer = ModelTrainer(dataset_path=dataset_path)
    
    # Ask user for training parameters
    print("\nTraining Configuration:")
    print("1. Quick training (10 files per actor) - ~5-10 minutes")
    print("2. Standard training (30 files per actor) - ~15-30 minutes") 
    print("3. Full training (all files) - ~1-2 hours")
    
    choice = input("\nSelect training option (1-3): ").strip()
    
    max_files = {
        '1': 10,
        '2': 30, 
        '3': None
    }
    
    if choice not in max_files:
        print("Invalid choice. Using quick training...")
        choice = '1'
    
    max_files_per_actor = max_files[choice]
    
    print(f"\n🚀 Starting training with {max_files_per_actor or 'all'} files per actor...")
    
    try:
        # Train models
        trainer.train_all_models(max_files_per_actor=max_files_per_actor)
        
        print("\n✅ Training completed successfully!")
        print("\nNext steps:")
        print("1. Run 'python app.py' to start the Flask server")
        print("2. Open your frontend application")
        print("3. Test the emotion and depression analysis")
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        print("Please check the error message and try again.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
