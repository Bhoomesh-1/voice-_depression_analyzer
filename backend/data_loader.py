import os
import numpy as np
import pandas as pd
import librosa
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

class RAVDESSDataLoader:
    """
    Data loader for RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset.
    
    Filename format: 03-01-XX-XX-XX-XX-XX.wav
    Where: [Modality-Vocal Channel-Emotion-Emotional Intensity-Statement-Repetition-Actor]
    
    Emotions:
    01 = neutral, 02 = calm, 03 = happy, 04 = sad, 05 = angry, 06 = fearful, 07 = disgust, 08 = surprised
    """
    
    def __init__(self, dataset_path: str):
        self.dataset_path = dataset_path
        self.emotion_labels = {
            '01': 'neutral',
            '02': 'calm', 
            '03': 'happy',
            '04': 'sad',
            '05': 'angry',
            '06': 'fearful',
            '07': 'disgust',
            '08': 'surprised'
        }
        
        # Depression indicators based on emotional patterns
        self.depression_indicators = ['sad', 'angry', 'fearful', 'disgust']
        self.non_depression_indicators = ['neutral', 'calm', 'happy', 'surprised']
    
    def parse_filename(self, filename: str) -> Dict:
        """Parse RAVDESS filename to extract metadata."""
        parts = filename.split('-')
        if len(parts) >= 6:
            return {
                'modality': parts[0],
                'vocal_channel': parts[1], 
                'emotion': parts[2],
                'emotional_intensity': parts[3],
                'statement': parts[4],
                'repetition': parts[5],
                'actor': parts[6].split('.')[0]
            }
        return {}
    
    def get_emotion_from_filename(self, filename: str) -> str:
        """Extract emotion label from filename."""
        metadata = self.parse_filename(filename)
        emotion_code = metadata.get('emotion', '01')
        return self.emotion_labels.get(emotion_code, 'neutral')
    
    def is_depression_indicator(self, emotion: str) -> int:
        """Convert emotion to depression indicator (1 for depression-related, 0 for normal)."""
        return 1 if emotion in self.depression_indicators else 0
    
    def load_dataset(self, max_files_per_actor: int = None) -> Tuple[List, List, List]:
        """
        Load the entire dataset.
        
        Returns:
            audio_paths: List of file paths
            emotions: List of emotion labels
            depression_labels: List of depression indicators (1 for depression-related emotions, 0 for normal)
        """
        audio_paths = []
        emotions = []
        depression_labels = []
        
        actor_dirs = [d for d in os.listdir(self.dataset_path) if d.startswith('Actor_')]
        
        for actor_dir in sorted(actor_dirs):
            actor_path = os.path.join(self.dataset_path, actor_dir)
            if not os.path.isdir(actor_path):
                continue
                
            files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
            
            # Limit files per actor if specified
            if max_files_per_actor:
                files = files[:max_files_per_actor]
            
            for filename in sorted(files):
                file_path = os.path.join(actor_path, filename)
                emotion = self.get_emotion_from_filename(filename)
                depression_label = self.is_depression_indicator(emotion)
                
                audio_paths.append(file_path)
                emotions.append(emotion)
                depression_labels.append(depression_label)
        
        print(f"Loaded {len(audio_paths)} audio files from {len(actor_dirs)} actors")
        print(f"Emotion distribution: {pd.Series(emotions).value_counts().to_dict()}")
        print(f"Depression indicators: {sum(depression_labels)}/{len(depression_labels)}")
        
        return audio_paths, emotions, depression_labels
    
    def get_actor_specific_data(self, actor_id: str) -> Tuple[List, List, List]:
        """Load data for a specific actor."""
        actor_dir = f"Actor_{actor_id.zfill(2)}"
        actor_path = os.path.join(self.dataset_path, actor_dir)
        
        if not os.path.exists(actor_path):
            return [], [], []
        
        audio_paths = []
        emotions = []
        depression_labels = []
        
        files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
        
        for filename in sorted(files):
            file_path = os.path.join(actor_path, filename)
            emotion = self.get_emotion_from_filename(filename)
            depression_label = self.is_depression_indicator(emotion)
            
            audio_paths.append(file_path)
            emotions.append(emotion)
            depression_labels.append(depression_label)
        
        return audio_paths, emotions, depression_labels

# Example usage
if __name__ == "__main__":
    loader = RAVDESSDataLoader("dataset")
    audio_paths, emotions, depression_labels = loader.load_dataset(max_files_per_actor=10)
    
    # Create a summary DataFrame
    df = pd.DataFrame({
        'file_path': audio_paths,
        'emotion': emotions,
        'depression_label': depression_labels
    })
    
    print("\nDataset Summary:")
    print(df.head())
    print(f"\nTotal samples: {len(df)}")
    print(f"Depression cases: {df['depression_label'].sum()}")
    print(f"Normal cases: {len(df) - df['depression_label'].sum()}")
