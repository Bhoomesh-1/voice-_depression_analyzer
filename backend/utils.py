import librosa
import numpy as np
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

class AudioFeatureExtractor:
    """
    Comprehensive audio feature extraction for emotion and depression analysis.
    """
    
    def __init__(self, sr=22050, duration=3, offset=0.5):
        self.sr = sr
        self.duration = duration
        self.offset = offset
    
    def extract_mfcc_features(self, y, sr):
        """Extract MFCC features with statistics."""
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        # Calculate statistics for each MFCC coefficient
        mfcc_stats = []
        for mfcc in mfccs:
            mfcc_stats.extend([
                np.mean(mfcc),
                np.std(mfcc),
                np.min(mfcc),
                np.max(mfcc),
                skew(mfcc),
                kurtosis(mfcc)
            ])
        
        return np.array(mfcc_stats)
    
    def extract_spectral_features(self, y, sr):
        """Extract spectral features."""
        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        
        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        
        # Combine with statistics
        features = []
        for feature in [spectral_centroids, spectral_rolloff, spectral_bandwidth, zcr]:
            features.extend([
                np.mean(feature),
                np.std(feature),
                np.min(feature),
                np.max(feature)
            ])
        
        return np.array(features)
    
    def extract_chroma_features(self, y, sr):
        """Extract chroma features."""
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        
        # Calculate statistics for chroma features
        chroma_stats = []
        for c in chroma:
            chroma_stats.extend([
                np.mean(c),
                np.std(c),
                np.min(c),
                np.max(c)
            ])
        
        return np.array(chroma_stats)
    
    def extract_mel_features(self, y, sr):
        """Extract mel-frequency cepstral coefficients."""
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        
        # Convert to log scale
        log_mel = librosa.power_to_db(mel, ref=np.max)
        
        # Calculate statistics
        mel_stats = []
        for m in log_mel:
            mel_stats.extend([
                np.mean(m),
                np.std(m),
                np.min(m),
                np.max(m)
            ])
        
        return np.array(mel_stats)
    
    def extract_contrast_features(self, y, sr):
        """Extract spectral contrast features."""
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        
        contrast_stats = []
        for c in contrast:
            contrast_stats.extend([
                np.mean(c),
                np.std(c),
                np.min(c),
                np.max(c)
            ])
        
        return np.array(contrast_stats)
    
    def extract_rhythm_features(self, y, sr):
        """Extract rhythm and tempo features."""
        # Tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        
        # RMS energy
        rms = librosa.feature.rms(y=y)[0]
        
        # Rhythm features
        rhythm_features = [
            tempo,
            np.mean(rms),
            np.std(rms),
            np.min(rms),
            np.max(rms)
        ]
        
        return np.array(rhythm_features)
    
    def extract_prosodic_features(self, y, sr):
        """Extract prosodic features important for emotion detection."""
        # Pitch using librosa's piptrack
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        
        # Get pitch values where magnitude is above threshold
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        if len(pitch_values) == 0:
            pitch_values = [0]
        
        pitch_features = [
            np.mean(pitch_values),
            np.std(pitch_values),
            np.min(pitch_values),
            np.max(pitch_values),
            len(pitch_values) / len(y) * sr  # Pitch density
        ]
        
        return np.array(pitch_features)
    
    def extract_all_features(self, audio_path):
        """
        Extract all features from an audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            numpy array of concatenated features
        """
        try:
            # Load audio
            y, sr = librosa.load(audio_path, sr=self.sr, duration=self.duration, offset=self.offset)
            
            # Ensure we have enough audio data
            if len(y) < self.sr * 0.5:  # At least 0.5 seconds
                # Pad with zeros if too short
                y = np.pad(y, (0, max(0, self.sr - len(y))), mode='constant')
            
            # Extract all feature types
            mfcc_features = self.extract_mfcc_features(y, sr)
            spectral_features = self.extract_spectral_features(y, sr)
            chroma_features = self.extract_chroma_features(y, sr)
            mel_features = self.extract_mel_features(y, sr)
            contrast_features = self.extract_contrast_features(y, sr)
            rhythm_features = self.extract_rhythm_features(y, sr)
            prosodic_features = self.extract_prosodic_features(y, sr)
            
            # Combine all features
            all_features = np.concatenate([
                mfcc_features,
                spectral_features,
                chroma_features,
                mel_features,
                contrast_features,
                rhythm_features,
                prosodic_features
            ])
            
            return all_features
            
        except Exception as e:
            print(f"Error extracting features from {audio_path}: {e}")
            return None

# Backward compatibility function
def extract_features(audio_path):
    """
    Legacy function for backward compatibility.
    Extracts comprehensive features from an audio file.
    """
    extractor = AudioFeatureExtractor()
    return extractor.extract_all_features(audio_path)
