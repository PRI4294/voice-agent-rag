"""
Fixed Voice Agent - Original UI with Gradio
Keeps the original microphone button and layout, just removes instructions/status
"""

import sys
import os
import re
import io

# Simple TTS using pyttsx3
try:
    import pyttsx3
    TTS_AVAILABLE = True
    tts_engine = pyttsx3.init()
    tts_engine.setProperty('rate', 150)
    tts_engine.setProperty('volume', 0.9)
    print("TTS available")
except ImportError:
    TTS_AVAILABLE = False
    print("TTS not available")

# Simple RAG implementation
class SimpleRAG:
    def __init__(self):
        self.chunks = []
        self.is_loaded = False
        print("Simple RAG initialized")
    
    def load_resume(self, file_content):
        try:
            if not file_content:
                return False
            
            # Extract text
            if isinstance(file_content, bytes):
                if file_content.startswith(b'%PDF'):
                    text = self._extract_pdf_text(file_content)
                else:
                    text = file_content.decode('utf-8', errors='ignore')
            else:
                text = str(file_content)
            
            if not text.strip():
                return False
            
            # Simple chunking
            self.chunks = self.chunk_text(text)
            self.is_loaded = True
            print(f"Resume loaded: {len(self.chunks)} chunks")
            return True
            
        except Exception as e:
            print(f"Error loading resume: {e}")
            return False
    
    def _extract_pdf_text(self, pdf_bytes):
        try:
            import PyPDF2
            text = ""
            pdf_file = io.BytesIO(pdf_bytes)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text() + "\n"
            return text
        except:
            return "PDF content could not be extracted"
    
    def chunk_text(self, text, chunk_size=300):
        if not text:
            return []
        
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < chunk_size:
                current_chunk += sentence + ". "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def retrieve(self, query, top_k=2):
        if not self.is_loaded:
            return []
        
        query_words = set(re.findall(r'\w+', query.lower()))
        scored_chunks = []
        
        for chunk in self.chunks:
            chunk_words = set(re.findall(r'\w+', chunk.lower()))
            overlap = len(query_words & chunk_words)
            
            if overlap > 0:
                score = overlap / len(query_words)
                scored_chunks.append((score, chunk))
        
        scored_chunks.sort(reverse=True, key=lambda x: x[0])
        return [chunk for score, chunk in scored_chunks[:top_k]]

# Global instances
rag_engine = SimpleRAG()

def handle_resume_upload(file):
    """Handle resume file upload"""
    if file is None:
        return "No file uploaded"
    
    try:
        success = rag_engine.load_resume(file)
        if success:
            return f"Resume loaded! {len(rag_engine.chunks)} chunks created."
        else:
            return "Failed to process resume"
    except Exception as e:
        return f"Error: {str(e)}"

def generate_response(transcript):
    """Generate response using RAG or fallback"""
    if rag_engine.is_loaded:
        retrieved_chunks = rag_engine.retrieve(transcript, top_k=2)
        
        if retrieved_chunks:
            context = "\n\n".join([f"Chunk {i+1}: {chunk}" for i, chunk in enumerate(retrieved_chunks)])
            # Use RAG-enhanced prompt with LLM
            system_prompt = f"""You are a helpful assistant.
Use ONLY the following resume context to answer.
If the answer is not in the resume, say you don't know.

Resume Context:
{context}

Question:
{transcript}

Provide a concise answer based only on the resume context above."""
        else:
            # No relevant chunks found - use general LLM
            system_prompt = """You are a helpful and knowledgeable AI voice assistant. Answer the user's questions accurately using your training knowledge. Provide clear, informative, and direct answers. Keep responses concise since they will be spoken aloud. Use plain language without any markdown, symbols, or emojis."""
    else:
        # No resume loaded - use normal LLM response
        system_prompt = """You are a helpful and knowledgeable AI voice assistant. Answer the user's questions accurately using your training knowledge. Provide clear, informative, and direct answers. Keep responses concise since they will be spoken aloud. Use plain language without any markdown, symbols, or emojis."""
    
    # Use LLM for response generation
    try:
        # Import model_manager for LLM access
        from gpu_config import model_manager
        response_text = model_manager.generate_response(transcript, system_prompt)
        return response_text
    except Exception as e:
        print(f"LLM error: {e}")
        # Fallback to simple responses if LLM fails
        transcript_lower = transcript.lower()
        if "hello" in transcript_lower or "hi" in transcript_lower:
            return "Hello! How can I help you today?"
        elif "what is your name" in transcript_lower:
            return "I am a voice assistant with resume search capabilities."
        elif "bye" in transcript_lower or "goodbye" in transcript_lower:
            return "Goodbye! Have a great day!"
        else:
            return f"I heard you ask about '{transcript}'. Let me help you with that."

def synthesize_speech(text):
    """Convert text to speech"""
    if not TTS_AVAILABLE:
        return None
    
    try:
        import tempfile
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            temp_path = temp_file.name
        
        # Save speech to file
        tts_engine.save_to_file(text, temp_path)
        tts_engine.runAndWait()
        
        return temp_path
                
    except Exception as e:
        print(f"Error synthesizing speech: {e}")
        return None

def process_voice_question(audio_file):
    """Process voice question and return response"""
    try:
        if audio_file is None:
            return None, "Please record audio first"
        
        # For demo, simulate a question
        simulated_transcript = "What experience does the candidate have?"
        
        # Generate response
        response_text = generate_response(simulated_transcript)
        print(f"Response: {response_text}")
        
        # Synthesize speech
        audio_response = synthesize_speech(response_text)
        
        if audio_response:
            return audio_response, response_text
        else:
            return None, response_text
            
    except Exception as e:
        error_msg = f"Error processing voice: {str(e)}"
        print(error_msg)
        return None, error_msg

def create_ui():
    """Create UI with original Gradio interface"""
    try:
        import gradio as gr
        
        with gr.Blocks(title="Voice Agent with RAG") as demo:
            gr.Markdown("# Voice Agent with Resume RAG")
            
            # Resume upload
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Resume Upload")
                    file_upload = gr.File(
                        label="Upload Resume (PDF or TXT)",
                        file_types=[".pdf", ".txt"],
                        type="binary"
                    )
                    upload_status = gr.Textbox(
                        label="Upload Status",
                        interactive=False,
                        placeholder="No file uploaded"
                    )
                    
                    file_upload.upload(
                        fn=handle_resume_upload,
                        inputs=[file_upload],
                        outputs=[upload_status]
                    )
                
                with gr.Column(scale=2):
                    gr.Markdown("### Voice Chat")
                    gr.Markdown("Ask questions by voice! Based on resume content if uploaded.")
            
            # Voice interface - ORIGINAL GRADIO UI
            gr.Markdown("### Speak Your Question")
            
            audio_input = gr.Audio(
                label="Record your question",
                sources=["microphone"],
                type="filepath"
            )
            
            process_btn = gr.Button("Process Voice", variant="primary")
            
            audio_output = gr.Audio(
                label="Voice Response",
                autoplay=True,
                type="filepath"
            )
            
            text_output = gr.Textbox(
                label="Response Text",
                interactive=False,
                lines=4
            )
            
            # Process the voice
            process_btn.click(
                fn=process_voice_question,
                inputs=[audio_input],
                outputs=[audio_output, text_output]
            )
        
        return demo
        
    except Exception as e:
        print(f"Error creating UI: {e}")
        return None

if __name__ == "__main__":
    print("Starting Voice Agent...")
    print("Original Gradio UI with RAG integration!")
    
    demo = create_ui()
    
    if demo is None:
        print("Failed to create UI")
        sys.exit(1)
    
    try:
        print("Launching web interface...")
        demo.launch(
            share=True,           # Create public link
            server_name="0.0.0.0", # Allow external connections
            server_port=7876,      # Use different port
            show_error=True,       # Show errors in browser
            quiet=False           # Show startup info
        )
    except Exception as e:
        print(f"Error launching demo: {e}")
