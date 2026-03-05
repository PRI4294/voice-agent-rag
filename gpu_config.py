"""
GPU Configuration and Local Model Loading for Voice AI Agent
Handles local model loading, GPU optimization, and memory management
"""

import os
import sys
import torch
import gc
from pathlib import Path
# Import transformers components selectively to avoid torchvision conflicts
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    from transformers import AutoProcessor
    from transformers import MoonshineForConditionalGeneration
except ImportError as e:
    print(f"Error importing transformers: {e}")
    print("Please install transformers: pip install transformers")
    sys.exit(1)
# Import kokoro with error handling
try:
    from kokoro import KPipeline
    KOKORO_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Kokoro TTS not available: {e}")
    print("   Will use pyttsx3 fallback for TTS")
    KPipeline = None
    KOKORO_AVAILABLE = False

# Import pyttsx3 as fallback TTS
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    print("Warning: pyttsx3 TTS not available")
    PYTTSX3_AVAILABLE = False
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

class LocalModelManager:
    """Manages local model loading and GPU optimization"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.models = {}
        self.pipelines = {}
        
    def setup_gpu_environment(self):
        """Setup GPU environment and optimization"""
        if self.device == "cuda":
            # Enable memory efficient attention
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            
            # Set memory fraction to prevent OOM
            torch.cuda.set_per_process_memory_fraction(0.9)
            
            print(f"GPU Environment Setup Complete")
            print(f"   Device: {torch.cuda.get_device_name()}")
            print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("Running on CPU - performance will be limited")
    
    def check_gpu_availability(self):
        """Check if GPU is available and properly configured"""
        if not torch.cuda.is_available():
            print("CUDA not available")
            return False
            
        try:
            # Test GPU memory allocation
            test_tensor = torch.randn(1000, 1000).to(self.device)
            del test_tensor
            torch.cuda.empty_cache()
            return True
        except Exception as e:
            print(f"GPU memory allocation failed: {e}")
            return False
    
    def get_optimal_model_config(self):
        """Get optimal configuration based on available hardware"""
        if self.device == "cuda":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            if vram_gb >= 8:
                return {
                    "max_length": 256,
                    "temperature": 0.6,
                    "top_p": 0.9,
                    "do_sample": True,
                    "pad_token_id": None,
                    "repetition_penalty": 1.15
                }
            else:
                return {
                    "max_length": 120,
                    "temperature": 0.8,
                    "top_p": 0.92,
                    "do_sample": True,
                    "pad_token_id": None,
                    "repetition_penalty": 1.1
                }
        else:
            return {
                "max_length": 100,
                "temperature": 0.8,
                "top_p": 0.92,
                "do_sample": True,
                "pad_token_id": None,
                "repetition_penalty": 1.1
            }
    
    def load_llama_model(self, model_path="./Llama-3.2-1B"):
        """Load Llama 3.2 1B model locally"""
        try:
            print("Loading Llama 3.2 1B model...")
            
            # Check if model path exists
            if not Path(model_path).exists():
                print(f"Model path does not exist: {model_path}")
                return None
            
            # Check for required files
            required_files = ["config.json", "tokenizer.json"]
            for file in required_files:
                if not Path(model_path, file).exists():
                    print(f"Required file missing: {file}")
                    return None
            
            print(f"   Model path: {model_path}")
            print(f"   Device: {self.device}")
            print(f"   Data type: {self.torch_dtype}")
            
            # Load tokenizer
            print("   Loading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True
            )
            
            # Set pad token if not set
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # Load model with error handling
            print("   Loading model...")
            if self.device == "cuda":
                # Use device_map for GPU
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    local_files_only=True,
                    dtype=self.torch_dtype,
                    device_map="auto",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
                # Don't specify device in pipeline when using device_map
                device_arg = None
            else:
                # Try to load on CPU with fallback
                try:
                    print("   Attempting to load model on CPU...")
                    model = AutoModelForCausalLM.from_pretrained(
                        model_path,
                        local_files_only=True,
                        dtype=torch.float32,
                        trust_remote_code=True,
                        low_cpu_mem_usage=True
                    )
                    device_arg = -1
                except OSError as e:
                    if "paging file is too small" in str(e):
                        print("   CPU memory insufficient, trying alternative approach...")
                        # Try loading with 8-bit quantization if available
                        try:
                            from transformers import BitsAndBytesConfig
                            quantization_config = BitsAndBytesConfig(
                                load_in_8bit=True,
                                llm_int8_threshold=6.0
                            )
                            model = AutoModelForCausalLM.from_pretrained(
                                model_path,
                                local_files_only=True,
                                quantization_config=quantization_config,
                                trust_remote_code=True,
                                device_map="cpu"
                            )
                            device_arg = None
                            print("   Model loaded with 8-bit quantization")
                        except ImportError:
                            print("   BitsAndBytes not available, using fallback LLM")
                            return self._create_fallback_llm()
                    else:
                        raise e
            
            # Create pipeline
            print("   Creating pipeline...")
            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                device=device_arg,
                dtype=self.torch_dtype
            )
            
            self.pipelines["llama"] = pipe
            print("Llama 3.2 1B model loaded successfully")
            return pipe
            
        except Exception as e:
            print(f"Failed to load Llama model: {e}")
            import traceback
            traceback.print_exc()
            return self._create_fallback_llm()
    
    def _create_fallback_llm(self):
        """Create a fallback LLM using a smaller approach"""
        print("   Using fallback LLM (rule-based responses)")
        # Create a simple fallback pipeline that returns basic responses
        class FallbackLLM:
            def __call__(self, prompt, **kwargs):
                # Simple rule-based responses for common questions
                prompt_lower = prompt.lower()
                if "hello" in prompt_lower or "hi" in prompt_lower:
                    return [{"generated_text": "Hello! How can I help you today?"}]
                elif "what is your name" in prompt_lower:
                    return [{"generated_text": "I am a voice assistant powered by local models."}]
                elif "bye" in prompt_lower or "goodbye" in prompt_lower:
                    return [{"generated_text": "Goodbye! Have a great day!"}]
                else:
                    return [{"generated_text": "I'm a simple assistant. The full LLM model couldn't be loaded due to memory constraints."}]
        
        self.pipelines["llama"] = FallbackLLM()
        print("Fallback LLM created")
        return FallbackLLM()
    
    def load_moonshine_model(self, model_path="./moonshine-base"):
        """Load Moonshine STT model locally"""
        try:
            print("Loading Moonshine STT model...")
            
            # Check if model path exists
            if not Path(model_path).exists():
                print(f"Model path does not exist: {model_path}")
                return None, None
            
            print(f"   Model path: {model_path}")
            print(f"   Device: {self.device}")
            
            # Load model
            print("   Loading model...")
            model = MoonshineForConditionalGeneration.from_pretrained(
                model_path,
                local_files_only=True,
                dtype=self.torch_dtype,
                device_map="auto" if self.device == "cuda" else None
            )
            
            # Load processor
            print("   Loading processor...")
            processor = AutoProcessor.from_pretrained(
                model_path,
                local_files_only=True
            )
            
            if self.device == "cpu":
                model = model.to(self.device)
            
            self.models["moonshine"] = model
            self.models["moonshine_processor"] = processor
            print("Moonshine STT model loaded successfully")
            return model, processor
            
        except Exception as e:
            print(f"Failed to load Moonshine model: {e}")
            import traceback
            traceback.print_exc()
            return None, None
    
    def load_kokoro_model(self, model_path="./Kokoro-82M"):
        """Load Kokoro TTS model locally"""
        if not KOKORO_AVAILABLE:
            print("Kokoro TTS not available - skipping")
            return None
            
        try:
            print("Loading Kokoro TTS model...")
            
            # Check if model path exists
            if not Path(model_path).exists():
                print(f"Model path does not exist: {model_path}")
                return None
            
            print(f"   Model path: {model_path}")
            print(f"   Device: {self.device}")
            
            # Initialize Kokoro pipeline
            print("   Initializing Kokoro pipeline...")
            pipeline = KPipeline(
                lang_code='a',  # English
                device=self.device
            )
            
            self.pipelines["kokoro"] = pipeline
            print("Kokoro TTS model loaded successfully")
            return pipeline
            
        except Exception as e:
            print(f"Failed to load Kokoro model: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def cleanup_gpu_memory(self):
        """Clean up GPU memory"""
        if self.device == "cuda":
            torch.cuda.empty_cache()
            gc.collect()
    
    def generate_response(self, text, system_prompt=None):
        """Generate response using local Llama model"""
        if "llama" not in self.pipelines:
            return "Error: Llama model not loaded"
        
        try:
            # Prepare messages
            if system_prompt:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text}
                ]
            else:
                messages = [{"role": "user", "content": text}]
            
            # Format for Llama
            prompt = self._format_llama_prompt(messages)
            
            # Generate response
            config = self.get_optimal_model_config()
            response = self.pipelines["llama"](
                prompt,
                max_new_tokens=config["max_length"],
                temperature=config["temperature"],
                top_p=config["top_p"],
                do_sample=config["do_sample"],
                repetition_penalty=config.get("repetition_penalty", 1.0),
                pad_token_id=self.pipelines["llama"].tokenizer.eos_token_id,
                eos_token_id=self.pipelines["llama"].tokenizer.eos_token_id
            )
            
            # Extract response text
            generated_text = response[0]["generated_text"]
            if prompt in generated_text:
                response_text = generated_text[len(prompt):].strip()
            else:
                response_text = generated_text.strip()
            
            return response_text
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return "I'm sorry, I encountered an error processing your request."
    
    def _format_llama_prompt(self, messages):
        """Format messages for Llama model"""
        prompt = ""
        for message in messages:
            role = message["role"]
            content = message["content"]
            
            if role == "system":
                prompt += f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>"
            elif role == "user":
                prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>"
            elif role == "assistant":
                prompt += f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
        
        prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return prompt
    
    def transcribe_audio(self, audio_data, sample_rate=16000):
        """Transcribe audio using local Moonshine model"""
        if "moonshine" not in self.models or "moonshine_processor" not in self.models:
            return "Error: Moonshine model not loaded"
        
        try:
            import numpy as np
            from scipy import signal
            
            # Handle audio format from FastRTC (sample_rate, numpy_array) tuple
            if isinstance(audio_data, tuple):
                sample_rate, audio_array = audio_data
                audio_data = audio_array
            
            # Convert to numpy array if needed
            if not isinstance(audio_data, np.ndarray):
                audio_data = np.array(audio_data)
            
            # Convert stereo to mono if needed (take mean of channels)
            if len(audio_data.shape) > 1:
                if audio_data.shape[0] == 2:  # (channels, samples)
                    audio_data = np.mean(audio_data, axis=0)
                elif audio_data.shape[1] == 2:  # (samples, channels)
                    audio_data = np.mean(audio_data, axis=1)
            
            # Ensure audio is 1D array
            audio_data = audio_data.flatten()
            
            # Convert to float32 if needed and normalize
            if audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)
            
            # Normalize audio to [-1, 1] range if needed
            if audio_data.max() > 1.0 or audio_data.min() < -1.0:
                audio_data = audio_data / np.abs(audio_data).max()
            
            # Resample audio to 16kHz if needed (Moonshine expects 16kHz)
            target_sample_rate = 16000
            if sample_rate != target_sample_rate:
                # Calculate number of samples after resampling
                num_samples = int(len(audio_data) * target_sample_rate / sample_rate)
                audio_data = signal.resample(audio_data, num_samples)
                sample_rate = target_sample_rate
            
            # Process audio
            inputs = self.models["moonshine_processor"](
                audio_data,
                return_tensors="pt",
                sampling_rate=sample_rate
            )
            
            # Move to device and convert to correct dtype (float16 for GPU)
            if self.device == "cuda":
                inputs = {k: v.to(self.device).to(self.torch_dtype) for k, v in inputs.items()}
            else:
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate transcription
            with torch.no_grad():
                generated_ids = self.models["moonshine"].generate(
                    **inputs,
                    max_length=512,
                    num_beams=1,
                    do_sample=False
                )
            
            # Decode transcription
            transcript = self.models["moonshine_processor"].decode(
                generated_ids[0], 
                skip_special_tokens=True
            )
            
            return transcript.strip()
            
        except Exception as e:
            print(f"Error transcribing audio: {e}")
            import traceback
            traceback.print_exc()
            return "Error transcribing audio"
    
    def synthesize_speech(self, text, voice="af_heart"):
        """Synthesize speech using local TTS model"""
        if KOKORO_AVAILABLE and "kokoro" in self.pipelines:
            return self._synthesize_with_kokoro(text, voice)
        elif PYTTSX3_AVAILABLE:
            return self._synthesize_with_pyttsx3(text)
        else:
            print("TTS not available")
            return None
    
    def _synthesize_with_kokoro(self, text, voice):
        """Synthesize speech using Kokoro model"""
        try:
            # Generate audio
            generator = self.pipelines["kokoro"](text, voice=voice)
            
            # Collect audio chunks
            audio_chunks = []
            for gs, ps, audio in generator:
                audio_chunks.append(audio)
            
            if audio_chunks:
                # Concatenate all audio chunks
                import numpy as np
                full_audio = np.concatenate(audio_chunks)
                # Kokoro outputs at 24kHz sample rate
                return (24000, full_audio)
            else:
                return None
                
        except Exception as e:
            print(f"Error synthesizing speech with Kokoro: {e}")
            return None
    
    def _synthesize_with_pyttsx3(self, text):
        """Synthesize speech using pyttsx3 (Windows fallback)"""
        try:
            import io
            import wave
            import tempfile
            
            # Initialize TTS engine
            engine = pyttsx3.init()
            
            # Get available voices
            voices = engine.getProperty('voices')
            if voices:
                engine.setProperty('voice', voices[0].id)  # Use first available voice
            
            # Set properties
            engine.setProperty('rate', 150)  # Speech rate
            engine.setProperty('volume', 0.9)  # Volume
            
            # Create temporary file for audio
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_path = temp_file.name
            
            # Save speech to file
            engine.save_to_file(text, temp_path)
            engine.runAndWait()
            
            # Read the WAV file and return as numpy array
            try:
                import soundfile as sf
                audio_data, sample_rate = sf.read(temp_path)
                return (sample_rate, audio_data)
            except ImportError:
                # Fallback without soundfile
                import wave
                with wave.open(temp_path, 'rb') as wav_file:
                    sample_rate = wav_file.getframerate()
                    frames = wav_file.readframes(-1)
                    import numpy as np
                    audio_data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                    return (sample_rate, audio_data)
            finally:
                # Clean up temp file
                import os
                try:
                    os.unlink(temp_path)
                except:
                    pass
                    
        except Exception as e:
            print(f"Error synthesizing speech with pyttsx3: {e}")
            return None

# Global model manager instance
model_manager = LocalModelManager()

# Convenience functions for backward compatibility
def setup_gpu_environment():
    return model_manager.setup_gpu_environment()

def check_gpu_availability():
    return model_manager.check_gpu_availability()

def get_optimal_model_config():
    return model_manager.get_optimal_model_config()

def cleanup_gpu_memory():
    return model_manager.cleanup_gpu_memory()

def load_local_models():
    """Load all local models"""
    print("Loading all local models...")
    
    # Load models
    print("\n--- Loading Llama 3.2 1B ---")
    llama_pipe = model_manager.load_llama_model()
    
    print("\n--- Loading Moonshine STT ---")
    moonshine_model, moonshine_processor = model_manager.load_moonshine_model()
    
    print("\n--- Loading Kokoro TTS ---")
    kokoro_pipe = model_manager.load_kokoro_model()
    
    # Check results
    results = {
        "Llama": llama_pipe is not None,
        "Moonshine": moonshine_model is not None and moonshine_processor is not None,
        "Kokoro": kokoro_pipe is not None
    }
    
    print(f"\nModel Loading Results:")
    for model_name, success in results.items():
        status = "OK" if success else "FAIL"
        print(f"   {status} {model_name}")
    
    # Check if essential models are loaded (Llama + Moonshine)
    essential_loaded = results["Llama"] and results["Moonshine"]
    
    if essential_loaded:
        if results["Kokoro"]:
            print("\nAll models loaded successfully!")
        else:
            print("\nEssential models loaded (TTS using fallback)")
        return True
    else:
        print(f"\nFailed to load essential models. Exiting...")
        return False

if __name__ == "__main__":
    # Test model loading
    setup_gpu_environment()
    if check_gpu_availability():
        load_local_models()
    else:
        print("GPU not available, exiting...")
