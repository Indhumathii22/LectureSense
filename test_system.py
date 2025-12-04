"""
Test script for Audio Transcription System
"""

import os
import sys
import traceback

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing imports...")
    
    required_packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('sentence_transformers', 'Sentence Transformers'),
        ('faiss', 'FAISS'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy')
    ]
    
    optional_packages = [
        ('whisper', 'OpenAI Whisper'),
        ('librosa', 'Librosa'),
        ('speech_recognition', 'SpeechRecognition'),
        ('pyttsx3', 'pyttsx3'),
        ('reportlab', 'ReportLab'),
        ('docx', 'python-docx')
    ]
    
    # Test required packages
    print("\nRequired packages:")
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"✓ {name}")
        except ImportError as e:
            print(f"✗ {name} - {e}")
    
    # Test optional packages
    print("\nOptional packages:")
    for package, name in optional_packages:
        try:
            __import__(package)
            print(f"✓ {name}")
        except ImportError as e:
            print(f"✗ {name} - {e}")

def test_dataset():
    """Test if dataset is available"""
    print("\nTesting dataset...")
    
    dataset_path = "Dataset"
    metadata_path = os.path.join(dataset_path, "metadata.csv")
    wavs_path = os.path.join(dataset_path, "wavs")
    
    if os.path.exists(metadata_path):
        print(f"✓ Metadata file found")
        
        # Check metadata content
        try:
            import pandas as pd
            metadata = pd.read_csv(metadata_path, sep='|', header=None, nrows=5)
            print(f"✓ Metadata readable ({len(metadata)} sample rows)")
        except Exception as e:
            print(f"✗ Error reading metadata: {e}")
    else:
        print(f"✗ Metadata file not found at {metadata_path}")
    
    if os.path.exists(wavs_path):
        wav_files = [f for f in os.listdir(wavs_path) if f.endswith('.wav')]
        print(f"✓ WAV directory found ({len(wav_files)} files)")
    else:
        print(f"✗ WAV directory not found at {wavs_path}")

def test_models():
    """Test if models can be loaded"""
    print("\nTesting model loading...")
    
    try:
        from transformers import BartTokenizer, BartForConditionalGeneration
        print("✓ BART imports successful")
        
        # Try loading a small model
        tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
        print("✓ BART tokenizer loaded")
        
    except Exception as e:
        print(f"✗ BART model loading failed: {e}")
    
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✓ Sentence-BERT model loaded")
        
    except Exception as e:
        print(f"✗ Sentence-BERT loading failed: {e}")

def test_demo_script():
    """Test if demo script can run"""
    print("\nTesting demo script...")
    
    try:
        from demo_transcription import SimpleTranscriptionDemo
        demo = SimpleTranscriptionDemo()
        print("✓ Demo class instantiated")
        
        # Test loading transcripts
        demo.load_ljspeech_transcripts()
        if demo.transcripts:
            print(f"✓ Transcripts loaded ({len(demo.transcripts)} items)")
        else:
            print("✗ No transcripts loaded")
            
    except Exception as e:
        print(f"✗ Demo script test failed: {e}")
        traceback.print_exc()

def test_basic_functionality():
    """Test basic text processing functionality"""
    print("\nTesting basic functionality...")
    
    try:
        # Test text summarization
        from transformers import pipeline
        
        # Create a simple summarizer
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        
        test_text = """
        Printing, in the only sense with which we are at present concerned, differs from most if not from all the arts and crafts represented in the Exhibition in being comparatively modern. For although the Chinese took impressions from wood blocks engraved in relief for centuries before the woodcutters of the Netherlands, by a similar process produced the block books, which were the immediate predecessors of the true printed book, the invention of movable metal letters in the middle of the fifteenth century may justly be considered as the invention of the art of printing.
        """
        
        summary = summarizer(test_text, max_length=50, min_length=10, do_sample=False)
        print(f"✓ Text summarization working: {summary[0]['summary_text']}")
        
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")

def run_all_tests():
    """Run all tests"""
    print("=" * 60)
    print("AUDIO TRANSCRIPTION SYSTEM - TEST SUITE")
    print("=" * 60)
    
    test_imports()
    test_dataset()
    test_models()
    test_demo_script()
    test_basic_functionality()
    
    print("\n" + "=" * 60)
    print("TEST SUITE COMPLETED")
    print("=" * 60)
    print("\nIf you see ✗ marks above, please:")
    print("1. Run 'python setup.py' to install missing packages")
    print("2. Download the LJ Speech dataset if missing")
    print("3. Check your internet connection for model downloads")

if __name__ == "__main__":
    run_all_tests()