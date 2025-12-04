import os
import pandas as pd
import whisper
import torch
from transformers import BartTokenizer, BartForConditionalGeneration, pipeline
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json
import time

class SimpleAudioProcessor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load models
        print("Loading Whisper...")
        self.whisper_model = whisper.load_model("base")
        
        print("Loading BART...")
        self.bart_tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
        self.bart_model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")
        
        print("Loading summarization pipeline...")
        self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        
        print("Loading Sentence-BERT...")
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        self.results = {}
        
    def transcribe_audio(self, audio_path):
        """Transcribe audio with Whisper"""
        result = self.whisper_model.transcribe(audio_path)
        return result['text'], result.get('segments', [])
    
    def generate_summaries(self, text):
        """Generate summaries using pipeline"""
        if len(text) < 50:
            return text, text
        
        try:
            # Short summary
            short_summary = self.summarizer(text, max_length=50, min_length=10, do_sample=False)[0]['summary_text']
            
            # Detailed summary  
            detailed_summary = self.summarizer(text, max_length=150, min_length=30, do_sample=False)[0]['summary_text']
            
            return short_summary, detailed_summary
        except:
            return "Summary generation failed", "Summary generation failed"
    
    def process_audio_files(self, num_files=5):
        """Process audio files from LJ Speech dataset"""
        metadata_path = "Dataset/metadata.csv"
        wavs_path = "Dataset/wavs"
        
        # Load metadata
        metadata = pd.read_csv(metadata_path, sep='|', header=None, names=['id', 'transcription', 'normalized'])
        
        print(f"Processing {num_files} audio files...")
        
        for i, row in metadata.head(num_files).iterrows():
            audio_id = row['id']
            audio_path = os.path.join(wavs_path, f"{audio_id}.wav")
            
            if os.path.exists(audio_path):
                print(f"Processing {audio_id}...")
                start_time = time.time()
                
                # Transcribe
                whisper_text, segments = self.transcribe_audio(audio_path)
                
                # Generate summaries
                short_summary, detailed_summary = self.generate_summaries(whisper_text)
                
                # Store results
                self.results[audio_id] = {
                    'original_text': row['normalized'],
                    'whisper_transcription': whisper_text,
                    'segments': segments,
                    'short_summary': short_summary,
                    'detailed_summary': detailed_summary,
                    'processing_time': time.time() - start_time
                }
                
                print(f"  Completed in {self.results[audio_id]['processing_time']:.2f}s")
            else:
                print(f"Audio file not found: {audio_path}")
    
    def create_search_index(self):
        """Create FAISS search index"""
        sentences = []
        for audio_id, data in self.results.items():
            text_sentences = data['whisper_transcription'].split('.')
            for sentence in text_sentences:
                if len(sentence.strip()) > 10:
                    sentences.append({'audio_id': audio_id, 'sentence': sentence.strip()})
        
        if sentences:
            embeddings = self.sentence_model.encode([s['sentence'] for s in sentences])
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            index = faiss.IndexFlatIP(dimension)
            faiss.normalize_L2(embeddings.astype('float32'))
            index.add(embeddings.astype('float32'))
            
            self.sentences = sentences
            self.index = index
            print(f"Created search index with {len(sentences)} sentences")
    
    def search(self, query, top_k=5):
        """Search for similar sentences"""
        if not hasattr(self, 'index'):
            print("Search index not created")
            return []
        
        query_embedding = self.sentence_model.encode([query])
        faiss.normalize_L2(query_embedding.astype('float32'))
        
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            results.append({
                'sentence': self.sentences[idx]['sentence'],
                'audio_id': self.sentences[idx]['audio_id'],
                'score': float(scores[0][i])
            })
        return results
    
    def export_results(self):
        """Export all results"""
        report = "AUDIO PROCESSING RESULTS\n" + "="*50 + "\n\n"
        
        for audio_id, data in self.results.items():
            report += f"AUDIO ID: {audio_id}\n"
            report += f"Original: {data['original_text']}\n"
            report += f"Whisper: {data['whisper_transcription']}\n"
            report += f"Short Summary: {data['short_summary']}\n"
            report += f"Detailed Summary: {data['detailed_summary']}\n"
            report += f"Processing Time: {data['processing_time']:.2f}s\n"
            report += "-"*50 + "\n\n"
        
        with open("simple_audio_results.txt", "w", encoding="utf-8") as f:
            f.write(report)
        
        with open("simple_audio_results.json", "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        print("Results exported to simple_audio_results.txt and simple_audio_results.json")

def main():
    processor = SimpleAudioProcessor()
    
    # Process audio files
    processor.process_audio_files(num_files=3)
    
    # Create search index
    processor.create_search_index()
    
    # Show results
    print("\n" + "="*50)
    print("PROCESSING COMPLETE")
    print("="*50)
    
    for audio_id, data in processor.results.items():
        print(f"\n{audio_id}:")
        print(f"Original: {data['original_text']}")
        print(f"Whisper: {data['whisper_transcription']}")
        print(f"Short: {data['short_summary']}")
        print(f"Detailed: {data['detailed_summary']}")
    
    # Demo search
    if hasattr(processor, 'index'):
        print(f"\n{'='*30}")
        print("SEARCH DEMO")
        print("="*30)
        
        results = processor.search("printing", 3)
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['sentence'][:60]}... (Score: {result['score']:.3f})")
    
    processor.export_results()

if __name__ == "__main__":
    main()