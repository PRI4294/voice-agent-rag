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

# Setup GPU environment
setup_gpu_environment()

# Check GPU availability
if not check_gpu_availability():
    print("❌ GPU not available. Exiting...")
    sys.exit(1)

# Load all local models
print("🚀 Loading local models...")
if not load_local_models():
    print("❌ Failed to load local models. Exiting...")
    sys.exit(1)

# Configure logger
logger.remove()  # Remove all existing handlers
logger.add(sys.stderr, level="DEBUG")


def echo(audio):
    # Speech-to-Text with local Moonshine model
    transcript = model_manager.transcribe_audio(audio)
    logger.debug(f"🎤 Transcript: {transcript}")
    
    # Clean up GPU memory after STT
    cleanup_gpu_memory()
    
    # LLM inference with local Llama model
    system_prompt = """You are a helpful and knowledgeable AI voice assistant. Answer the user's questions accurately using your training knowledge. Provide clear, informative, and direct answers. Keep responses concise since they will be spoken aloud. Use plain language without any markdown, symbols, or emojis."""
    
    response_text = model_manager.generate_response(transcript, system_prompt)
    logger.debug(f"🤖 Response: {response_text}")
    
    # Clean up GPU memory after LLM
    cleanup_gpu_memory()
    
    # Text-to-Speech with local Kokoro model
    audio_result = model_manager.synthesize_speech(response_text, voice="af_heart")
    
    if audio_result is not None:
        sample_rate, audio_data = audio_result
        # Convert to chunks for streaming
        chunk_size = 1024
        for i in range(0, len(audio_data), chunk_size):
            chunk = audio_data[i:i + chunk_size]
            yield (sample_rate, chunk)
    else:
        logger.error("❌ Failed to synthesize speech")
    
    # Final GPU memory cleanup
    cleanup_gpu_memory()


def create_stream():
    return Stream(ReplyOnPause(echo), modality="audio", mode="send-receive")


if __name__ == "__main__":
    stream = create_stream()
    stream.ui.theme = gr.themes.Default(primary_hue="blue", secondary_hue="blue")
    logger.info("Launching with Gradio UI...")
    stream.ui.launch()
