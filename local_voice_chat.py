import sys
import numpy as np
import gradio as gr

from fastrtc import ReplyOnPause, Stream
from loguru import logger
from gpu_config import (
    setup_gpu_environment, 
    check_gpu_availability, 
    get_optimal_model_config, 
    cleanup_gpu_memory,
    load_local_models,
    model_manager
)

# Simple RAG implementation without heavy dependencies
import re
import io

class SimpleRAG:
    """Lightweight RAG for resume processing"""
    
    def __init__(self):
        self.chunks = []
        self.is_loaded = False
        print("Simple RAG initialized")
    
    def load_resume(self, file_content):
        """Load resume from file content"""
        try:
            if not file_content:
                return False
            
            # Extract text from content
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
        """Extract text from PDF bytes"""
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
        """Simple text chunking"""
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
        """Simple keyword-based retrieval"""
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

# Global RAG instance
rag_engine = SimpleRAG()

# Setup GPU environment
setup_gpu_environment()

# Check GPU availability (continue on CPU if not available)
if not check_gpu_availability():
    print("Warning: GPU not available. Running on CPU - performance will be limited")

# Load all local models
print("Loading local models...")
# Try to load models, but continue even if they fail
try:
    if not load_local_models():
        print("Some models failed to load, but continuing with fallback...")
except Exception as e:
    print(f"Model loading failed: {e}")
    print("Continuing with fallback functionality...")

# Configure logger
logger.remove()  # Remove all existing handlers
logger.add(sys.stderr, level="DEBUG")

def handle_resume_upload(file):
    """Handle resume file upload"""
    if file is None:
        return "No file uploaded"
    
    try:
        success = rag_engine.load_resume(file)
        if success:
            logger.info(f"Resume uploaded and processed successfully")
            return f"✅ Resume loaded! {len(rag_engine.chunks)} chunks created."
        else:
            logger.error("Failed to process resume")
            return "❌ Failed to process resume"
    except Exception as e:
        logger.error(f"Error processing resume: {e}")
        return f"❌ Error: {str(e)}"


def echo(audio):
    """Echo function with RAG integration"""
    # Speech-to-Text with local Moonshine model
    transcript = model_manager.transcribe_audio(audio)
    logger.debug(f"Transcript: {transcript}")
    
    # Clean up GPU memory after STT
    cleanup_gpu_memory()
    
    # Check if we have resume context for RAG
    if rag_engine.is_loaded:
        # Retrieve relevant chunks from resume
        retrieved_chunks = rag_engine.retrieve(transcript, top_k=3)
        
        if retrieved_chunks:
            # Construct RAG-enhanced prompt
            context = "\n\n".join([f"Chunk {i+1}: {chunk}" for i, chunk in enumerate(retrieved_chunks)])
            
            system_prompt = f"""You are a helpful assistant.
Use ONLY the following resume context to answer.
If the answer is not in the resume, say you don't know.

Resume Context:
{context}

Question:
{transcript}

Provide a concise answer based only on the resume context above."""
        else:
            # No relevant chunks found
            system_prompt = """You are a helpful assistant.
I couldn't find relevant information in the resume to answer your question.
Please let the user know that the information isn't available in the resume."""
    else:
        # No resume loaded - use normal LLM response
        system_prompt = """You are a helpful and knowledgeable AI voice assistant. Answer the user's questions accurately using your training knowledge. Provide clear, informative, and direct answers. Keep responses concise since they will be spoken aloud. Use plain language without any markdown, symbols, or emojis."""
    
    # LLM inference with local Llama model
    response_text = model_manager.generate_response(transcript, system_prompt)
    logger.debug(f"Response: {response_text}")
    
    # Clean up GPU memory after LLM
    cleanup_gpu_memory()
    
    # Text-to-Speech with local TTS model
    audio_result = model_manager.synthesize_speech(response_text, voice="af_heart")
    
    if audio_result is not None:
        sample_rate, audio_data = audio_result
        # Convert to chunks for streaming
        chunk_size = 1024
        for i in range(0, len(audio_data), chunk_size):
            chunk = audio_data[i:i + chunk_size]
            yield (sample_rate, chunk)
    else:
        logger.error("Failed to synthesize speech")
    
    # Final GPU memory cleanup
    cleanup_gpu_memory()


def create_stream():
    """Create the original stream"""
    return Stream(ReplyOnPause(echo), modality="audio", mode="send-receive")


def create_ui():
    """Create UI with original voice agent + resume upload"""
    # Create the original stream
    stream = create_stream()
    
    # Create Gradio interface with the original UI plus resume upload
    with gr.Blocks(title="Voice Agent with RAG") as demo:
        gr.Markdown("# 🎤 Voice Assistant with Resume RAG")
        
        # Add resume upload section at the top
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📄 Resume Upload")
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
                
                # Handle file upload
                file_upload.upload(
                    fn=handle_resume_upload,
                    inputs=[file_upload],
                    outputs=[upload_status]
                )
            
            with gr.Column(scale=2):
                gr.Markdown("### 🎤 Voice Chat")
                gr.Markdown("Ask questions by voice! If a resume is uploaded, answers will be based on the resume content.")
        
        # Add the original voice chat interface
        gr.Markdown("### 🎤 Speak Your Question")
        
        # Use the stream's UI components
        audio_input = gr.Audio(
            label="Speak your question",
            sources=["microphone"],
            type="numpy"
        )
        audio_output = gr.Audio(
            label="Assistant Response",
            autoplay=True
        )
        
        # Connect the stream
        stream.ui.setup(audio_input, audio_output)
        
        gr.Markdown("### Instructions:")
        gr.Markdown("1. (Optional) Upload a resume file above")
        gr.Markdown("2. Click the microphone button and speak your question")
        gr.Markdown("3. The assistant will answer based on the resume (if uploaded) or general knowledge")
        gr.Markdown("4. You'll hear the response spoken back to you!")
    
    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.theme = gr.themes.Default(primary_hue="blue", secondary_hue="blue")
    logger.info("Launching Voice Agent with RAG...")
    
    # Launch with public sharing enabled
    demo.launch(
        share=True,           # Create public link
        server_name="0.0.0.0", # Allow external connections
        server_port=7868,      # Use different port
        show_error=True,       # Show errors in browser
        quiet=False           # Show startup info
    )
