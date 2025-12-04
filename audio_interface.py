import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import os
from fixed_audio_system import AudioTranscriptionSystem

class AudioTranscriptionInterface:
    def __init__(self, root):
        self.root = root
        self.root.title("Audio Transcription & Summarization System")
        self.root.geometry("1000x700")
        
        # Initialize system
        self.system = AudioTranscriptionSystem()
        self.models_loaded = False
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main notebook for tabs
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Tab 1: File Processing
        self.file_tab = ttk.Frame(notebook)
        notebook.add(self.file_tab, text="File Processing")
        self.setup_file_tab()
        
        # Tab 2: Voice Commands
        self.voice_tab = ttk.Frame(notebook)
        notebook.add(self.voice_tab, text="Voice Commands")
        self.setup_voice_tab()
        
        # Tab 3: Search
        self.search_tab = ttk.Frame(notebook)
        notebook.add(self.search_tab, text="Semantic Search")
        self.setup_search_tab()
        
        # Tab 4: Dataset Processing
        self.dataset_tab = ttk.Frame(notebook)
        notebook.add(self.dataset_tab, text="Dataset Processing")
        self.setup_dataset_tab()
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready - Click 'Load Models' to start")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
    def setup_file_tab(self):
        # Load Models button
        ttk.Button(self.file_tab, text="Load Models", command=self.load_models_thread).pack(pady=10)
        
        # File selection
        file_frame = ttk.Frame(self.file_tab)
        file_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(file_frame, text="Audio File:").pack(side=tk.LEFT)
        self.file_path_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.file_path_var, width=50).pack(side=tk.LEFT, padx=5)
        ttk.Button(file_frame, text="Browse", command=self.browse_file).pack(side=tk.LEFT)
        ttk.Button(file_frame, text="Process", command=self.process_file_thread).pack(side=tk.LEFT, padx=5)
        
        # Results display
        results_frame = ttk.LabelFrame(self.file_tab, text="Results")
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Transcription
        ttk.Label(results_frame, text="Transcription:").pack(anchor=tk.W)
        self.transcription_text = scrolledtext.ScrolledText(results_frame, height=6)
        self.transcription_text.pack(fill=tk.BOTH, padx=5, pady=2)
        
        # Short Summary
        ttk.Label(results_frame, text="Short Summary:").pack(anchor=tk.W)
        self.short_summary_text = scrolledtext.ScrolledText(results_frame, height=3)
        self.short_summary_text.pack(fill=tk.BOTH, padx=5, pady=2)
        
        # Detailed Summary
        ttk.Label(results_frame, text="Detailed Summary:").pack(anchor=tk.W)
        self.detailed_summary_text = scrolledtext.ScrolledText(results_frame, height=4)
        self.detailed_summary_text.pack(fill=tk.BOTH, padx=5, pady=2)
        
        # Export button
        ttk.Button(results_frame, text="Export to TXT", command=self.export_results).pack(pady=5)
        
    def setup_voice_tab(self):
        voice_frame = ttk.LabelFrame(self.voice_tab, text="Voice Commands")
        voice_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Instructions
        instructions = """Available Voice Commands:
        • "Summarize last X minutes" - Generate summaries for recent audio
        • "Export summary" - Save current summaries to TXT file
        • "Read short summary" - Speak the short summary aloud
        • "Quit" - Exit voice command mode"""
        
        ttk.Label(voice_frame, text=instructions, justify=tk.LEFT).pack(pady=10)
        
        # Voice command buttons
        button_frame = ttk.Frame(voice_frame)
        button_frame.pack(pady=10)
        
        self.voice_active = False
        self.voice_button = ttk.Button(button_frame, text="Start Voice Commands", command=self.toggle_voice_commands)
        self.voice_button.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="Test TTS", command=self.test_tts).pack(side=tk.LEFT, padx=5)
        
        # Voice command log
        ttk.Label(voice_frame, text="Voice Command Log:").pack(anchor=tk.W, pady=(20,0))
        self.voice_log = scrolledtext.ScrolledText(voice_frame, height=15)
        self.voice_log.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
    def setup_search_tab(self):
        search_frame = ttk.LabelFrame(self.search_tab, text="Semantic Search")
        search_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Search input
        search_input_frame = ttk.Frame(search_frame)
        search_input_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(search_input_frame, text="Search Query:").pack(side=tk.LEFT)
        self.search_query_var = tk.StringVar()
        search_entry = ttk.Entry(search_input_frame, textvariable=self.search_query_var, width=40)
        search_entry.pack(side=tk.LEFT, padx=5)
        search_entry.bind('<Return>', lambda e: self.perform_search())
        
        ttk.Button(search_input_frame, text="Search", command=self.perform_search).pack(side=tk.LEFT, padx=5)
        
        # Results display
        ttk.Label(search_frame, text="Search Results:").pack(anchor=tk.W, pady=(10,0))
        self.search_results = scrolledtext.ScrolledText(search_frame, height=20)
        self.search_results.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
    def setup_dataset_tab(self):
        dataset_frame = ttk.LabelFrame(self.dataset_tab, text="LJ Speech Dataset Processing")
        dataset_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Number of files to process
        files_frame = ttk.Frame(dataset_frame)
        files_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(files_frame, text="Number of files to process:").pack(side=tk.LEFT)
        self.num_files_var = tk.StringVar(value="5")
        ttk.Entry(files_frame, textvariable=self.num_files_var, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Button(files_frame, text="Process Dataset", command=self.process_dataset_thread).pack(side=tk.LEFT, padx=5)
        
        # Progress and results
        self.progress_var = tk.StringVar()
        ttk.Label(dataset_frame, textvariable=self.progress_var).pack(pady=5)
        
        ttk.Label(dataset_frame, text="Processing Log:").pack(anchor=tk.W)
        self.dataset_log = scrolledtext.ScrolledText(dataset_frame, height=20)
        self.dataset_log.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
    def load_models_thread(self):
        """Load models in separate thread"""
        def load_models():
            self.status_var.set("Loading models...")
            try:
                self.system.load_models()
                self.models_loaded = True
                self.status_var.set("Models loaded successfully!")
            except Exception as e:
                self.status_var.set(f"Error loading models: {str(e)}")
                messagebox.showerror("Error", f"Failed to load models: {str(e)}")
        
        threading.Thread(target=load_models, daemon=True).start()
        
    def browse_file(self):
        """Browse for audio file"""
        file_path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio Files", "*.wav *.mp3 *.m4a *.flac"), ("All Files", "*.*")]
        )
        if file_path:
            self.file_path_var.set(file_path)
            
    def process_file_thread(self):
        """Process audio file in separate thread"""
        if not self.models_loaded:
            messagebox.showwarning("Warning", "Please load models first!")
            return
            
        file_path = self.file_path_var.get()
        if not file_path or not os.path.exists(file_path):
            messagebox.showwarning("Warning", "Please select a valid audio file!")
            return
            
        def process_file():
            self.status_var.set("Processing audio file...")
            try:
                result = self.system.process_new_audio_file(file_path)
                
                # Update UI
                self.transcription_text.delete(1.0, tk.END)
                self.transcription_text.insert(1.0, result['transcription'])
                
                self.short_summary_text.delete(1.0, tk.END)
                self.short_summary_text.insert(1.0, result['short_summary'])
                
                self.detailed_summary_text.delete(1.0, tk.END)
                self.detailed_summary_text.insert(1.0, result['detailed_summary'])
                
                self.status_var.set("File processed successfully!")
                
            except Exception as e:
                self.status_var.set(f"Error processing file: {str(e)}")
                messagebox.showerror("Error", f"Failed to process file: {str(e)}")
        
        threading.Thread(target=process_file, daemon=True).start()
        
    def export_results(self):
        """Export results to TXT file"""
        transcription = self.transcription_text.get(1.0, tk.END).strip()
        short_summary = self.short_summary_text.get(1.0, tk.END).strip()
        detailed_summary = self.detailed_summary_text.get(1.0, tk.END).strip()
        
        if not transcription:
            messagebox.showwarning("Warning", "No results to export!")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="Save Results",
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")]
        )
        
        if file_path:
            content = f"TRANSCRIPTION:\n{transcription}\n\n"
            content += f"SHORT SUMMARY:\n{short_summary}\n\n"
            content += f"DETAILED SUMMARY:\n{detailed_summary}"
            
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                messagebox.showinfo("Success", f"Results exported to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export: {str(e)}")
                
    def toggle_voice_commands(self):
        """Toggle voice command mode"""
        if not self.models_loaded:
            messagebox.showwarning("Warning", "Please load models first!")
            return
            
        if not self.voice_active:
            self.voice_active = True
            self.voice_button.config(text="Stop Voice Commands")
            self.start_voice_commands()
        else:
            self.voice_active = False
            self.voice_button.config(text="Start Voice Commands")
            
    def start_voice_commands(self):
        """Start voice command loop"""
        def voice_loop():
            self.log_voice("Voice commands started. Say 'quit' to stop.")
            
            while self.voice_active:
                try:
                    command = self.system.listen_for_voice_commands()
                    if command:
                        self.log_voice(f"Command: {command}")
                        
                        if "quit" in command.lower():
                            self.voice_active = False
                            self.voice_button.config(text="Start Voice Commands")
                            break
                            
                        self.system.process_voice_command(command)
                        
                except Exception as e:
                    self.log_voice(f"Error: {str(e)}")
                    
            self.log_voice("Voice commands stopped.")
            
        threading.Thread(target=voice_loop, daemon=True).start()
        
    def log_voice(self, message):
        """Log voice command messages"""
        self.voice_log.insert(tk.END, f"{message}\n")
        self.voice_log.see(tk.END)
        
    def test_tts(self):
        """Test text-to-speech"""
        if not self.models_loaded:
            messagebox.showwarning("Warning", "Please load models first!")
            return
            
        def speak():
            self.system.speak_text("Text to speech is working correctly.")
            
        threading.Thread(target=speak, daemon=True).start()
        
    def perform_search(self):
        """Perform semantic search"""
        if not self.models_loaded:
            messagebox.showwarning("Warning", "Please load models first!")
            return
            
        query = self.search_query_var.get().strip()
        if not query:
            messagebox.showwarning("Warning", "Please enter a search query!")
            return
            
        if not hasattr(self.system, 'faiss_index') or self.system.faiss_index is None:
            messagebox.showwarning("Warning", "No search index available. Process some audio files first!")
            return
            
        try:
            results = self.system.semantic_search(query, top_k=10)
            
            self.search_results.delete(1.0, tk.END)
            
            if results:
                self.search_results.insert(tk.END, f"Search Results for: '{query}'\n")
                self.search_results.insert(tk.END, "="*50 + "\n\n")
                
                for i, result in enumerate(results, 1):
                    self.search_results.insert(tk.END, f"{i}. Audio ID: {result['audio_id']}\n")
                    self.search_results.insert(tk.END, f"   Sentence: {result['sentence']}\n")
                    self.search_results.insert(tk.END, f"   Score: {result['score']:.4f}\n\n")
            else:
                self.search_results.insert(tk.END, "No results found.")
                
        except Exception as e:
            messagebox.showerror("Error", f"Search failed: {str(e)}")
            
    def process_dataset_thread(self):
        """Process dataset in separate thread"""
        if not self.models_loaded:
            messagebox.showwarning("Warning", "Please load models first!")
            return
            
        try:
            num_files = int(self.num_files_var.get())
        except ValueError:
            messagebox.showwarning("Warning", "Please enter a valid number!")
            return
            
        def process_dataset():
            self.progress_var.set(f"Processing {num_files} files...")
            self.dataset_log.delete(1.0, tk.END)
            
            try:
                # Redirect system output to log
                original_print = print
                def log_print(*args, **kwargs):
                    message = ' '.join(str(arg) for arg in args)
                    self.dataset_log.insert(tk.END, f"{message}\n")
                    self.dataset_log.see(tk.END)
                    original_print(*args, **kwargs)
                
                import builtins
                builtins.print = log_print
                
                self.system.process_ljspeech_dataset(num_files)
                self.system.create_embeddings_index()
                
                builtins.print = original_print
                
                self.progress_var.set(f"Completed processing {num_files} files!")
                
            except Exception as e:
                self.progress_var.set(f"Error: {str(e)}")
                self.dataset_log.insert(tk.END, f"Error: {str(e)}\n")
                
        threading.Thread(target=process_dataset, daemon=True).start()

def main():
    root = tk.Tk()
    app = AudioTranscriptionInterface(root)
    root.mainloop()

if __name__ == "__main__":
    main()