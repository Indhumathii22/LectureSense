import subprocess
import sys

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ {package} installed successfully")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {package}")
        return False

def main():
    print("Installing required packages...")
    
    # Essential packages
    packages = [
        "torch",
        "transformers",
        "openai-whisper", 
        "sentence-transformers",
        "faiss-cpu",
        "pandas",
        "numpy",
        "librosa"
    ]
    
    for package in packages:
        install_package(package)
    
    print("\nInstallation complete! Run: python simple_audio_processor.py")

if __name__ == "__main__":
    main()