import os
import torch
import whisper
import soundfile as sf
import subprocess
import numpy as np
from transformers import Wav2Vec2ForCTC, Wav2Vec2Tokenizer, pipeline
from sentence_transformers import SentenceTransformer
import faiss
import speech_recognition as sr
import pyttsx3
import json
import re
import time
import warnings
import tempfile
import math
warnings.filterwarnings("ignore")


class AudioTranscriptionSystem:
    def __init__(self, dataset_path="Dataset", chunk_length_s=60):
        self.dataset_path = dataset_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.chunk_length_s = chunk_length_s  # seconds per chunk

        # Models (loaded later)
        self.whisper_model = None
        self.wav2vec_model = None
        self.wav2vec_tokenizer = None
        self.summarizer = None
        self.sentence_model = None

        # Speech recognition and TTS (microphone created lazily)
        self.recognizer = sr.Recognizer()
        self.microphone = None
        self.tts_engine = pyttsx3.init()

        # Storage
        self.transcripts = {}   # audio_id -> dict
        self.embeddings = None
        self.faiss_index = None
        self.sentence_list = []

        # Current summaries (for voice commands)
        self.current_short_summary = None
        self.current_detailed_summary = None

        print("Audio Transcription System initialized")

    # -------------------------
    # Model loading
    # -------------------------
    def load_models(self, load_whisper=True, load_wav2vec=True, load_summarizer=True, load_sentence_model=True):
        """Load the heavy models once."""
        print("Loading models...")
        if load_whisper:
            # Whisper (keeps on cpu or gpu depending)
            self.whisper_model = whisper.load_model("base")  # choose small/base/large as needed
            print("Loaded Whisper model.")
        if load_wav2vec:
            self.wav2vec_tokenizer = Wav2Vec2Tokenizer.from_pretrained("facebook/wav2vec2-base-960h")
            self.wav2vec_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").to(self.device)
            print("Loaded Wav2Vec2 model.")
        if load_summarizer:
            self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device=0 if torch.cuda.is_available() else -1)
            print("Loaded summarizer (BART).")
        if load_sentence_model:
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            print("Loaded Sentence-BERT model.")
        print("All requested models loaded successfully!")

    # -------------------------
    # Helpers: conversion & chunking
    # -------------------------
    def _convert_to_wav_16k_mono(self, input_path, out_path):
        """Use ffmpeg to convert to 16kHz mono WAV (overwrites out_path)."""
        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-ac", "1", "-ar", "16000",
            "-vn", "-f", "wav", out_path
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            return out_path
        except Exception as e:
            raise RuntimeError(f"FFmpeg conversion failed: {e}")

    def _chunk_wav(self, wav_path, chunk_length_s=None, tmp_dir=None):
        """Stream the wav and write chunk files (returns list of (chunk_path, start_time_seconds))."""
        if chunk_length_s is None:
            chunk_length_s = self.chunk_length_s
        if tmp_dir is None:
            tmp_dir = tempfile.mkdtemp(prefix="audio_chunks_")

        chunks = []
        with sf.SoundFile(wav_path, "r") as f:
            sr = f.samplerate
            frames_per_chunk = int(chunk_length_s * sr)
            total_frames = len(f)
            num_chunks = math.ceil(total_frames / frames_per_chunk)
            chunk_idx = 0
            f.seek(0)
            while True:
                frames = f.read(frames_per_chunk, dtype='int16')
                if len(frames) == 0:
                    break
                chunk_file = os.path.join(tmp_dir, f"chunk_{chunk_idx:04d}.wav")
                sf.write(chunk_file, frames, sr)
                start_time = chunk_idx * chunk_length_s
                chunks.append((chunk_file, start_time))
                chunk_idx += 1
        return chunks, tmp_dir

    # -------------------------
    # ASR: Whisper streaming-safe
    # -------------------------
    def transcribe_with_whisper_stream(self, audio_path):
        """Transcribe by chunking audio and calling whisper on each chunk, preserving timestamps."""
        if self.whisper_model is None:
            raise RuntimeError("Whisper model not loaded. Call load_models() first.")

        # Convert input audio to 16k mono wav in temp file
        tmp_conv = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_conv.close()
        conv_path = tmp_conv.name
        self._convert_to_wav_16k_mono(audio_path, conv_path)

        # Chunk it
        chunks, tmp_dir = self._chunk_wav(conv_path, self.chunk_length_s)

        full_text = []
        segments = []

        for chunk_path, offset in chunks:
            # transcribe each chunk; disable fp16 to avoid CUDA memory issues
            res = self.whisper_model.transcribe(chunk_path, word_timestamps=True, fp16=False)
            # res['text'] is chunk text
            chunk_text = res.get("text", "").strip()
            full_text.append(chunk_text)
            # adjust segment timestamps by offset
            for seg in res.get("segments", []):
                segments.append({
                    'start': seg['start'] + offset,
                    'end': seg['end'] + offset,
                    'text': seg['text'].strip()
                })

        # cleanup
        try:
            os.remove(conv_path)
        except:
            pass
        # remove chunk files and dir
        try:
            for p, _ in chunks:
                if os.path.exists(p):
                    os.remove(p)
            if os.path.isdir(tmp_dir):
                os.rmdir(tmp_dir)
        except:
            pass

        return {
            'full_text': " ".join(full_text).strip(),
            'segments': segments
        }

    # -------------------------
    # ASR: Wav2Vec2 on chunks
    # -------------------------
    def transcribe_with_wav2vec_stream(self, audio_path):
        """Run Wav2Vec2 on the same chunked files to avoid loading whole file."""
        if self.wav2vec_model is None or self.wav2vec_tokenizer is None:
            raise RuntimeError("Wav2Vec2 model/tokenizer not loaded.")

        # convert and chunk similarly
        tmp_conv = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_conv.close()
        conv_path = tmp_conv.name
        self._convert_to_wav_16k_mono(audio_path, conv_path)
        chunks, tmp_dir = self._chunk_wav(conv_path, self.chunk_length_s)

        all_text = []
        for chunk_path, offset in chunks:
            # librosa load small chunk (safe)
            import librosa
            audio, sr = librosa.load(chunk_path, sr=16000)
            inputs = self.wav2vec_tokenizer(audio, sampling_rate=16000, return_tensors="pt", padding="longest")
            input_values = inputs.input_values.to(self.device)
            with torch.no_grad():
                logits = self.wav2vec_model(input_values).logits
            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = self.wav2vec_tokenizer.batch_decode(predicted_ids)[0]
            all_text.append(transcription.strip())

        # cleanup
        try:
            os.remove(conv_path)
        except:
            pass
        try:
            for p, _ in chunks:
                if os.path.exists(p):
                    os.remove(p)
            if os.path.isdir(tmp_dir):
                os.rmdir(tmp_dir)
        except:
            pass

        return " ".join(all_text).strip()

    # -------------------------
    # Summarization helpers (handles very long text)
    # -------------------------
    def _split_text_for_summarizer(self, text, max_chars=1000):
        """Split a long text into chunks of ~max_chars on sentence boundaries."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current = ""
        for s in sentences:
            if len(current) + len(s) <= max_chars:
                current = f"{current} {s}".strip()
            else:
                if current:
                    chunks.append(current)
                current = s
        if current:
            chunks.append(current)
        return chunks

    def generate_short_summary(self, text):
        """Generate short summary using BART; chunk if needed."""
        if not self.summarizer:
            return "Summarizer not loaded"
        if len(text) < 80:
            return text
        try:
            chunks = self._split_text_for_summarizer(text, max_chars=800)
            summaries = []
            for c in chunks:
                out = self.summarizer(c, max_length=80, min_length=10, do_sample=False)[0]['summary_text']
                summaries.append(out.strip())
            # If multiple chunk summaries, summarize the summaries
            if len(summaries) > 1:
                merged = " ".join(summaries)
                final = self.summarizer(merged, max_length=100, min_length=20, do_sample=False)[0]['summary_text']
                return final.strip()
            else:
                return summaries[0].strip()
        except Exception as e:
            return f"Summary generation failed: {e}"

    def generate_detailed_summary(self, text):
        """Generate detailed summary using BART (longer)."""
        if not self.summarizer:
            return "Summarizer not loaded"
        if len(text) < 100:
            return text
        try:
            chunks = self._split_text_for_summarizer(text, max_chars=1200)
            summaries = []
            for c in chunks:
                out = self.summarizer(c, max_length=200, min_length=60, do_sample=False)[0]['summary_text']
                summaries.append(out.strip())
            if len(summaries) > 1:
                merged = " ".join(summaries)
                final = self.summarizer(merged, max_length=250, min_length=80, do_sample=False)[0]['summary_text']
                return final.strip()
            else:
                return summaries[0].strip()
        except Exception as e:
            return f"Detailed summary failed: {e}"

    # -------------------------
    # Sentence splitting and embeddings / search
    # -------------------------
    def split_into_sentences(self, text):
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences

    def create_embeddings_index(self):
        """Create FAISS index for semantic search using stored transcripts."""
        if not self.sentence_model:
            raise RuntimeError("Sentence model not loaded.")

        all_sentences = []
        for audio_id, data in self.transcripts.items():
            sentences = self.split_into_sentences(data['whisper_transcription'])
            for sentence in sentences:
                all_sentences.append({
                    'audio_id': audio_id,
                    'sentence': sentence
                })
        self.sentence_list = all_sentences
        if len(all_sentences) == 0:
            self.faiss_index = None
            print("No sentences to index.")
            return
        sentences_text = [item['sentence'] for item in all_sentences]
        embeddings = self.sentence_model.encode(sentences_text, convert_to_numpy=True)
        # normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)  # inner product on L2-normalized vectors => cosine
        index.add(embeddings.astype('float32'))
        self.faiss_index = index
        print(f"Created FAISS index with {len(all_sentences)} sentences")

    def semantic_search(self, query, top_k=5):
        if self.faiss_index is None:
            print("FAISS index not created. Run create_embeddings_index() first.")
            return []
        q_emb = self.sentence_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        scores, indices = self.faiss_index.search(q_emb.astype('float32'), top_k)
        results = []
        for rank, idx in enumerate(indices[0]):
            results.append({
                'sentence': self.sentence_list[idx]['sentence'],
                'audio_id': self.sentence_list[idx]['audio_id'],
                'score': float(scores[0][rank])
            })
        return results

    # -------------------------
    # Export helper
    # -------------------------
    def export_to_txt(self, content, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Content exported to {filename}")

    # -------------------------
    # Voice commands (lazy microphone)
    # -------------------------
    def listen_for_voice_commands(self):
        print("Listening for voice commands...")
        try:
            if self.microphone is None:
                self.microphone = sr.Microphone()
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source)
                audio = self.recognizer.listen(source, timeout=6, phrase_time_limit=8)
            command = self.recognizer.recognize_google(audio).lower()
            print(f"Recognized command: {command}")
            return command
        except sr.UnknownValueError:
            print("Could not understand audio")
            return None
        except sr.RequestError as e:
            print(f"Error with speech recognition: {e}")
            return None
        except sr.WaitTimeoutError:
            print("Listening timeout")
            return None

    def speak_text(self, text):
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()

    # -------------------------
    # Voice command processing
    # -------------------------
    def process_voice_command(self, command):
        if not command:
            return
        if "summarize last" in command and "minutes" in command:
            minutes = re.findall(r'\d+', command)
            if minutes:
                minutes = int(minutes[0])
                print(f"Summarizing last {minutes} minutes...")
                self.summarize_time_segment(minutes)
        elif "export summary" in command:
            print("Exporting summary...")
            self.export_current_summaries()
        elif "read short summary" in command:
            print("Reading short summary...")
            if self.current_short_summary:
                self.speak_text(self.current_short_summary)
            else:
                self.speak_text("No summary available")

    def summarize_time_segment(self, minutes):
        """Summarize last X minutes of the latest transcript (based on timestamps)."""
        if not self.transcripts:
            print("No transcripts available.")
            return
        # pick most recent audio (by insertion)
        audio_id = list(self.transcripts.keys())[-1]
        data = self.transcripts[audio_id]
        segments = data.get('whisper_segments', [])
        if not segments:
            # fallback to whole text
            text = data.get('whisper_transcription', '')
        else:
            # find cutoff time from end
            end_time = segments[-1]['end']
            cutoff = max(0, end_time - (minutes * 60))
            selected_texts = [s['text'] for s in segments if s['end'] >= cutoff]
            text = " ".join(selected_texts)

        short_summary = self.generate_short_summary(text)
        detailed_summary = self.generate_detailed_summary(text)
        self.current_short_summary = short_summary
        self.current_detailed_summary = detailed_summary
        print(f"Short Summary: {short_summary}")
        print(f"Detailed Summary: {detailed_summary}")

    def export_current_summaries(self):
        if self.current_short_summary:
            content = f"SHORT SUMMARY:\n{self.current_short_summary}\n\nDETAILED SUMMARY:\n{self.current_detailed_summary}"
            self.export_to_txt(content, "summary.txt")
        else:
            print("No summaries available to export")

    # -------------------------
    # Main pipeline entrypoint
    # -------------------------
    def process_new_audio_file(self, audio_path):
        """Process a new audio file with full pipeline (streaming/chunking safe)."""
        print(f"Processing new audio file: {audio_path}")

        # Transcribe with whisper (streamed)
        whisper_result = self.transcribe_with_whisper_stream(audio_path)

        # Also run wav2vec2 on chunks (optional)
        try:
            wav2vec_result = self.transcribe_with_wav2vec_stream(audio_path)
        except Exception as e:
            wav2vec_result = ""
            print(f"Wav2Vec2 transcription failed: {e}")

        # Summaries
        short_summary = self.generate_short_summary(whisper_result['full_text'])
        detailed_summary = self.generate_detailed_summary(whisper_result['full_text'])

        # Save
        audio_id = os.path.basename(audio_path).split('.')[0]
        self.transcripts[audio_id] = {
            'whisper_transcription': whisper_result['full_text'],
            'whisper_segments': whisper_result['segments'],
            'wav2vec_transcription': wav2vec_result,
            'short_summary': short_summary,
            'detailed_summary': detailed_summary,
            'audio_path': audio_path
        }

        # Rebuild search index
        try:
            self.create_embeddings_index()
        except Exception as e:
            print(f"Failed to create embeddings index: {e}")

        # Save current summaries for voice commands
        self.current_short_summary = short_summary
        self.current_detailed_summary = detailed_summary

        print("Processing completed!")
        return {
            'transcription': whisper_result['full_text'],
            'short_summary': short_summary,
            'detailed_summary': detailed_summary
        }

    # -------------------------
    # Process LJ Speech dataset (keeps chunking)
    # -------------------------
    def process_ljspeech_dataset(self, num_files=5):
        metadata_path = os.path.join(self.dataset_path, "metadata.csv")
        wavs_path = os.path.join(self.dataset_path, "wavs")
        if not os.path.exists(metadata_path):
            print(f"Metadata file not found at {metadata_path}")
            return
        meta = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) >= 3:
                    meta.append(parts)
        print(f"Processing {num_files} audio files...")
        count = 0
        for row in meta:
            if count >= num_files:
                break
            audio_id = row[0]
            audio_path = os.path.join(wavs_path, f"{audio_id}.wav")
            if os.path.exists(audio_path):
                print(f"Processing {audio_id}...")
                whisper_result = self.transcribe_with_whisper_stream(audio_path)
                short_summary = self.generate_short_summary(whisper_result['full_text'])
                detailed_summary = self.generate_detailed_summary(whisper_result['full_text'])
                self.transcripts[audio_id] = {
                    'original_text': row[2],
                    'whisper_transcription': whisper_result['full_text'],
                    'whisper_segments': whisper_result['segments'],
                    'short_summary': short_summary,
                    'detailed_summary': detailed_summary,
                    'audio_path': audio_path
                }
                count += 1
        print("Dataset processing completed!")

    # -------------------------
    # Interactive session (unchanged)
    # -------------------------
    def run_interactive_session(self):
        print("Starting interactive session...")
        print("Available commands:")
        print("- 'Summarize last X minutes'")
        print("- 'Export summary'")
        print("- 'Read short summary'")
        print("- 'quit' to exit")
        while True:
            try:
                command = self.listen_for_voice_commands()
                if command and "quit" in command:
                    break
                self.process_voice_command(command)
            except KeyboardInterrupt:
                print("\nExiting interactive session...")
                break
