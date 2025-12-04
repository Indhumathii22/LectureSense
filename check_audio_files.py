import os
import pandas as pd
import librosa
import numpy as np

def check_audio_files():
    """Check audio files in the dataset"""
    print("Checking LJ Speech Dataset Audio Files...")
    print("="*50)
    
    # Paths
    metadata_path = "Dataset/metadata.csv"
    wavs_path = "Dataset/wavs"
    
    # Check if paths exist
    if not os.path.exists(metadata_path):
        print(f"❌ Metadata file not found: {metadata_path}")
        return
    
    if not os.path.exists(wavs_path):
        print(f"❌ WAV directory not found: {wavs_path}")
        return
    
    print(f"✅ Metadata file found: {metadata_path}")
    print(f"✅ WAV directory found: {wavs_path}")
    
    # Load metadata
    try:
        metadata = pd.read_csv(metadata_path, sep='|', header=None, names=['id', 'transcription', 'normalized'])
        print(f"✅ Metadata loaded: {len(metadata)} entries")
    except Exception as e:
        print(f"❌ Error loading metadata: {e}")
        return
    
    # Check WAV files
    wav_files = [f for f in os.listdir(wavs_path) if f.endswith('.wav')]
    print(f"✅ Found {len(wav_files)} WAV files")
    
    # Check first few files
    print(f"\nChecking first 5 audio files:")
    print("-" * 30)
    
    for i, row in metadata.head(5).iterrows():
        audio_id = row['id']
        audio_path = os.path.join(wavs_path, f"{audio_id}.wav")
        
        if os.path.exists(audio_path):
            try:
                # Load audio to check format
                audio, sr = librosa.load(audio_path, sr=None)
                duration = len(audio) / sr
                
                print(f"✅ {audio_id}.wav")
                print(f"   Duration: {duration:.2f}s")
                print(f"   Sample Rate: {sr} Hz")
                print(f"   Text: {row['normalized'][:60]}...")
                print()
                
            except Exception as e:
                print(f"❌ {audio_id}.wav - Error loading: {e}")
        else:
            print(f"❌ {audio_id}.wav - File not found")
    
    # Sample a few random files
    print("Sampling 3 random files:")
    print("-" * 30)
    
    sample_indices = np.random.choice(len(metadata), 3, replace=False)
    for idx in sample_indices:
        row = metadata.iloc[idx]
        audio_id = row['id']
        audio_path = os.path.join(wavs_path, f"{audio_id}.wav")
        
        if os.path.exists(audio_path):
            try:
                audio, sr = librosa.load(audio_path, sr=None)
                duration = len(audio) / sr
                
                print(f"✅ {audio_id}.wav - {duration:.2f}s - {sr}Hz")
                
            except Exception as e:
                print(f"❌ {audio_id}.wav - Error: {e}")
        else:
            print(f"❌ {audio_id}.wav - Not found")
    
    print(f"\n{'='*50}")
    print("DATASET SUMMARY")
    print("="*50)
    print(f"Total metadata entries: {len(metadata)}")
    print(f"Total WAV files found: {len(wav_files)}")
    print(f"Dataset appears ready for processing!")

if __name__ == "__main__":
    check_audio_files()