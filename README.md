# Audio Transcription and Summarization System

A comprehensive system for transcribing audio files, generating summaries, and enabling semantic search with voice command functionality.

## Features

### 🎵 Audio Transcription
- **Whisper Integration**: OpenAI's Whisper model for high-quality transcription with timestamps
- **Wav2Vec2 Support**: Facebook's Wav2Vec2 for alternative transcription
- **LJ Speech Dataset**: Process the entire LJ Speech dataset automatically

### 📝 Text Summarization
- **Short Summaries**: BART model for concise key points
- **Detailed Summaries**: T5 model for comprehensive explanations
- **Long Summaries**: PEGASUS model for extended summaries (optional)

### 🔍 Semantic Search
- **Sentence-BERT Embeddings**: Generate embeddings for all transcript sentences
- **FAISS Index**: Fast similarity search across all transcripts
- **Query Examples**: "What did the speaker say about X?"

### 🎤 Voice Commands
- **Speech Recognition**: Listen for predefined voice commands
- **Time-based Summarization**: "Summarize last X minutes"
- **Export Commands**: "Export summary"
- **Text-to-Speech**: "Read short summary aloud"

### 📄 Export Options
- **PDF Export**: Professional formatted reports
- **DOCX Export**: Microsoft Word compatible documents
- **TXT Export**: Plain text files

## Installation

### Quick Setup
```bash
python setup.py
```

### Manual Installation
```bash
pip install -r requirements.txt
```

### Required Packages
- torch>=1.9.0
- transformers>=4.20.0
- sentence-transformers>=2.2.0
- faiss-cpu>=1.7.0
- pandas>=1.3.0
- numpy>=1.21.0

### Optional Packages (for full functionality)
- openai-whisper
- librosa
- SpeechRecognition
- pyttsx3
- reportlab
- python-docx

## Dataset Setup

1. Download the LJ Speech Dataset from: https://keithito.com/LJ-Speech-Dataset/
2. Extract to a folder named `Dataset` in the project directory
3. Ensure the structure is:
   ```
   Dataset/
   ├── metadata.csv
   ├── wavs/
   │   ├── LJ001-0001.wav
   │   ├── LJ001-0002.wav
   │   └── ...
   └── README
   ```

## Usage

### Basic Demo (Text Processing Only)
```bash
python demo_transcription.py
```

This demo:
- Loads transcripts from LJ Speech metadata
- Generates short and detailed summaries
- Creates semantic search index
- Demonstrates search functionality
- Exports results to text file

### Full System (Audio + Voice Commands)
```bash
python audio_transcription_system.py
```

This includes:
- Audio transcription with Whisper/Wav2Vec2
- Real-time voice command processing
- Interactive session with speech recognition
- Complete export functionality

### Process New Audio File
```python
from audio_transcription_system import AudioTranscriptionSystem

system = AudioTranscriptionSystem()
system.load_models()

# Process a new audio file
result = system.process_new_audio_file("path/to/audio.wav")
print(result['transcription'])
print(result['short_summary'])
print(result['detailed_summary'])
```

### Semantic Search
```python
# Search for specific content
results = system.semantic_search("What did the speaker say about printing?")
for result in results:
    print(f"Audio ID: {result['audio_id']}")
    print(f"Sentence: {result['sentence']}")
    print(f"Score: {result['score']}")
```

## Voice Commands

The system recognizes these voice commands:

- **"Summarize last X minutes"**: Generate summaries for recent audio
- **"Export summary"**: Save current summaries to PDF/DOCX/TXT
- **"Read short summary"**: Use text-to-speech to read summary aloud
- **"Quit"**: Exit the interactive session

## System Architecture

### Core Components

1. **AudioTranscriptionSystem**: Main class handling all functionality
2. **Model Management**: Lazy loading of AI models
3. **Voice Processing**: Speech recognition and text-to-speech
4. **Export Engine**: Multi-format document generation
5. **Search Engine**: FAISS-based semantic search

### Models Used

- **Whisper (base)**: Audio transcription with timestamps
- **Wav2Vec2**: Alternative transcription model
- **BART (large-cnn)**: Short summary generation
- **T5 (small)**: Detailed summary generation
- **PEGASUS**: Long summary generation (optional)
- **Sentence-BERT**: Text embeddings for search

### Data Flow

```
Audio File → Transcription → Sentence Splitting → Embeddings → FAISS Index
                ↓
         Summary Generation → Export Options
                ↓
         Voice Commands → Interactive Processing
```

## Example Output

### Transcription
```
Original Audio: "Printing, in the only sense with which we are at present concerned..."
Whisper Result: "Printing, in the only sense with which we are at present concerned, differs from most if not from all the arts and crafts represented in the Exhibition"
```

### Summaries
```
Short Summary (BART): The text discusses printing as an art form that differs from other crafts in exhibitions.

Detailed Summary (T5): The passage explains that printing, in its current context, is distinct from most other arts and crafts that are typically displayed in exhibitions, highlighting its unique characteristics and importance.
```

### Semantic Search
```
Query: "What did the speaker say about printing?"
Results:
1. "Printing, in the only sense with which we are at present concerned, differs from most if not from all the arts and crafts" (Score: 0.8234)
2. "the invention of movable metal letters in the middle of the fifteenth century may justly be considered as the invention of the art of printing" (Score: 0.7891)
```

## Performance Notes

- **GPU Acceleration**: Automatically uses CUDA if available
- **Memory Management**: Models loaded on-demand
- **Batch Processing**: Efficient processing of multiple files
- **Caching**: Results cached for repeated access

## Troubleshooting

### Common Issues

1. **Model Download Errors**: Ensure stable internet connection
2. **Audio Format Issues**: Convert to WAV format if needed
3. **Memory Errors**: Use smaller models or reduce batch size
4. **Voice Recognition Issues**: Check microphone permissions

### System Requirements

- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 5GB for models and data
- **Python**: 3.7 or higher
- **OS**: Windows, macOS, or Linux

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI for Whisper model
- Hugging Face for transformer models
- Facebook for Wav2Vec2 and BART
- Google for T5 and PEGASUS
- Sentence Transformers team
- LJ Speech Dataset creators

## Future Enhancements

- [ ] Real-time audio streaming
- [ ] Multiple language support
- [ ] Custom model fine-tuning
- [ ] Web interface
- [ ] API endpoints
- [ ] Database integration
- [ ] Advanced voice commands
- [ ] Batch processing GUI