import subprocess
import sys
import os

def install_streamlit():
    """Install Streamlit if not available"""
    try:
        import streamlit
        print("✅ Streamlit already installed")
    except ImportError:
        print("📦 Installing Streamlit...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit"])
        print("✅ Streamlit installed successfully!")

def run_streamlit_app():
    """Run the Streamlit application"""
    print("🚀 Starting Streamlit Audio Transcription Interface...")
    print("🌐 The app will open in your default web browser")
    print("🔗 URL: http://localhost:8501")
    print("\n📋 Instructions:")
    print("1. Click 'Load AI Models' in the sidebar first")
    print("2. Use the navigation to switch between features")
    print("3. Upload audio files in the 'File Processing' tab")
    print("4. Try semantic search after processing files")
    print("\n⚠️  Note: Voice commands work better in desktop version")
    print("💡 Tip: Use Chrome or Firefox for best experience")
    
    # Run Streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", 
        "streamlit_interface.py",
        "--server.port=8501",
        "--server.address=localhost"
    ])

if __name__ == "__main__":
    install_streamlit()
    run_streamlit_app()