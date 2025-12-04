import os
import pandas as pd
import whisper
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
import json

class WorkingDemo:
    def __init__(self):
        print("Loading models...")
        self.whisper_model = whisper.load_model("base")
        self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.results = {}
        
    def process_audio_files(self, num_files=3):
        metadata = pd.read_csv("Dataset/metadata.csv", sep='|', header=None, names=['id', 'text', 'normalized'])
        
        for i, row in metadata.head(num_files).iterrows():
            audio_id = row['id']
            audio_path = f"Dataset/wavs/{audio_id}.wav"
            
            if os.path.exists(audio_path):
                print(f"Processing {audio_id}...")
                
                # Transcribe
                result = self.whisper_model.transcribe(audio_path)
                whisper_text = result['text']
                
                # Summarize
                if len(whisper_text) > 50:
                    short = self.summarizer(whisper_text, max_length=50, min_length=10)[0]['summary_text']
                    detailed = self.summarizer(whisper_text, max_length=100, min_length=30)[0]['summary_text']
                else:
                    short = whisper_text
                    detailed = whisper_text
                
                self.results[audio_id] = {
                    'original': row['normalized'],
                    'whisper': whisper_text,
                    'short_summary': short,
                    'detailed_summary': detailed
                }
                
                print(f"✅ {audio_id} completed")
    
    def create_search_index(self):
        sentences = []
        for audio_id, data in self.results.items():
            for sentence in data['whisper'].split('.'):
                if len(sentence.strip()) > 10:
                    sentences.append({'audio_id': audio_id, 'sentence': sentence.strip()})
        
        if sentences:
            embeddings = self.sentence_model.encode([s['sentence'] for s in sentences])
            
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)
            faiss.normalize_L2(embeddings.astype('float32'))
            self.index.add(embeddings.astype('float32'))
            self.sentences = sentences
            print(f"Search index created with {len(sentences)} sentences")
    
    def search(self, query, top_k=3):
        if not hasattr(self, 'index'):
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
    
    def show_results(self):
        print("\n" + "="*50)
        print("RESULTS")
        print("="*50)
        
        for audio_id, data in self.results.items():
            print(f"\n{audio_id}:")
            print(f"Original: {data['original']}")
            print(f"Whisper: {data['whisper']}")
            print(f"Short: {data['short_summary']}")
            print(f"Detailed: {data['detailed_summary']}")
        
        # Search demo
        if hasattr(self, 'index'):
            print(f"\nSearch 'printing':")
            results = self.search("printing")
            for i, r in enumerate(results, 1):
                print(f"{i}. {r['sentence'][:60]}... ({r['score']:.3f})")
        
        # Export
        with open("results.json", "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"\nResults saved to results.json")

def main():
    demo = WorkingDemo()
    demo.process_audio_files(3)
    demo.create_search_index()
    demo.show_results()

if __name__ == "__main__":
    main()