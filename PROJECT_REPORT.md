# Local Voice AI Agent - Project Report

## 1. Project Overview

**Local Voice AI Agent** is a real-time voice conversation application powered entirely by local AI models. It enables natural voice interactions with an AI assistant running on the user's machine, ensuring complete data privacy with zero cloud dependencies.

### Key Highlights

- 100% local execution — no data leaves the machine
- Real-time voice-to-voice conversation via WebRTC
- GPU-accelerated inference on NVIDIA GPUs
- Web-based interface accessible via browser

---

## 2. Current Functionality

### 2.1 Speech-to-Text (STT)

Captures user voice input through the browser microphone and converts it to text using the Moonshine model.

- **Model**: Moonshine Base
- **Input**: Raw audio stream (any sample rate, mono/stereo)
- **Output**: Transcribed text string
- **Processing**: Automatic stereo-to-mono conversion, resampling to 16kHz, amplitude normalization
- **Inference**: GPU-accelerated with float16 precision

### 2.2 Language Model (LLM) Inference

Takes the transcribed text and generates an intelligent, context-aware response.

- **Model**: Llama 3.2 1B
- **Prompt Format**: Llama 3 chat template with system/user/assistant roles
- **System Prompt**: Instructs the model to provide accurate, knowledgeable, and concise answers suitable for voice output
- **Generation Parameters** (RTX 4060, 8GB VRAM):
  - `max_new_tokens`: 256
  - `temperature`: 0.6
  - `top_p`: 0.9
  - `repetition_penalty`: 1.15

### 2.3 Text-to-Speech (TTS)

Converts the LLM's text response into natural-sounding speech audio.

- **Model**: Kokoro 82M
- **Voice**: `af_heart` (English, female)
- **Output**: 24kHz audio waveform
- **Delivery**: Streamed in 1024-sample chunks for real-time playback

### 2.4 Web Interface

Provides a browser-based UI for voice interaction.

- **Framework**: Gradio (via FastRTC)
- **Protocol**: WebRTC for low-latency audio streaming
- **Theme**: Custom blue theme
- **Interaction Mode**: Push-to-talk with automatic pause detection (`ReplyOnPause`)

### 2.5 GPU Memory Management

Automatic GPU memory optimization and cleanup between pipeline stages.

- TF32 precision enabled for faster matrix operations
- VRAM usage capped at 90% to prevent out-of-memory errors
- Explicit cache clearing after each pipeline stage (STT, LLM, TTS)
- Hardware-adaptive configuration based on detected VRAM

---

## 3. Architecture Diagram

### 3.1 High-Level Pipeline

```
+-------------------+       +-------------------+       +-------------------+       +-------------------+
|                   |       |                   |       |                   |       |                   |
|   User Voice      | ----> |   Moonshine STT   | ----> |   Llama 3.2 LLM   | ----> |   Kokoro TTS      |
|   (Microphone)    |       |   (Speech-to-Text)|       |   (Text Generation)|       |   (Text-to-Speech)|
|                   |       |                   |       |                   |       |                   |
+-------------------+       +-------------------+       +-------------------+       +-------------------+
        |                           |                           |                           |
        |                     Transcribed Text            Response Text               Audio Waveform
        |                                                                                   |
        +-----------------------------------------------------------------------------------+
                                    WebRTC Audio Stream (via FastRTC + Gradio)
```

### 3.2 System Component Architecture

```
+------------------------------------------------------------------+
|                        Web Browser (Client)                       |
|                     Gradio UI + WebRTC Audio                      |
+------------------------------+-----------------------------------+
                               |
                        WebRTC Stream
                               |
+------------------------------v-----------------------------------+
|                     local_voice_chat.py                           |
|                     (Application Layer)                           |
|                                                                  |
|   +------------------+   +----------------+   +----------------+ |
|   | echo() callback  |   | create_stream()|   | Gradio Theme   | |
|   | - STT -> LLM ->  |   | - FastRTC      |   | - Blue theme   | |
|   |   TTS pipeline   |   | - ReplyOnPause |   |                | |
|   +--------+---------+   +----------------+   +----------------+ |
|            |                                                     |
+------------|-----------------------------------------------------+
             |
+------------v-----------------------------------------------------+
|                        gpu_config.py                              |
|                     (Core Engine Layer)                           |
|                                                                  |
|   +-----------------------------------------------------------+  |
|   |              LocalModelManager (Singleton)                 |  |
|   |                                                           |  |
|   |  +-----------------+  +----------------+  +-----------+   |  |
|   |  | load_llama_     |  | load_moonshine_|  | load_     |   |  |
|   |  | model()         |  | model()        |  | kokoro_   |   |  |
|   |  |                 |  |                |  | model()   |   |  |
|   |  | generate_       |  | transcribe_    |  | synthesize|   |  |
|   |  | response()      |  | audio()        |  | _speech() |   |  |
|   |  +-----------------+  +----------------+  +-----------+   |  |
|   |                                                           |  |
|   |  +-----------------------------------------------------+ |  |
|   |  | GPU Management: setup, check, cleanup, config        | |  |
|   |  +-----------------------------------------------------+ |  |
|   +-----------------------------------------------------------+  |
|                                                                  |
+------------------------------------------------------------------+
             |                    |                    |
   +---------v--------+ +--------v--------+ +---------v--------+
   |  Llama-3.2-1B/   | | moonshine-base/ | |   Kokoro-82M/    |
   |  (LLM Weights)   | | (STT Weights)   | |  (TTS Weights)   |
   |  ~2.5 GB         | | ~300 MB         | |  ~320 MB         |
   +------------------+ +-----------------+ +------------------+
```

### 3.3 Data Flow Sequence

```
User speaks into microphone
        |
        v
FastRTC captures audio via WebRTC
        |
        v
ReplyOnPause detects speech end
        |
        v
echo() callback triggered with audio data
        |
        v
[Stage 1] Moonshine STT: audio -> text
        |   - Stereo to mono conversion
        |   - Resample to 16kHz
        |   - Normalize amplitude
        |   - Generate transcription
        v
GPU memory cleanup
        |
        v
[Stage 2] Llama 3.2 LLM: text -> response
        |   - Format with Llama 3 chat template
        |   - Apply system prompt
        |   - Generate response tokens
        |   - Extract assistant reply
        v
GPU memory cleanup
        |
        v
[Stage 3] Kokoro TTS: response -> audio
        |   - Generate 24kHz waveform
        |   - Chunk into 1024-sample segments
        |   - Yield chunks for streaming
        v
Audio streamed back to browser via WebRTC
```

---

## 4. Tech Stack

### 4.1 Tech Stack by Functionality

| Functionality | Technology | Role |
|---------------|-----------|------|
| **Speech-to-Text** | Moonshine Base + HuggingFace Transformers | Local STT inference |
| **Language Model** | Llama 3.2 1B + HuggingFace Transformers | Local text generation |
| **Text-to-Speech** | Kokoro 82M + KPipeline | Local speech synthesis |
| **WebRTC Streaming** | FastRTC | Real-time audio communication |
| **Web Interface** | Gradio | Browser-based UI |
| **GPU Acceleration** | PyTorch + CUDA | Model inference on GPU |
| **Memory Management** | PyTorch CUDA APIs + gc | VRAM optimization |
| **Logging** | Loguru | Structured debug logging |
| **Audio Processing** | NumPy + SciPy | Resampling, normalization |

### 4.2 Programming Language

| Language | Version | Usage |
|----------|---------|-------|
| Python | 3.13+ | Entire application |

### 4.3 Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU** | NVIDIA GTX 1060 6GB | NVIDIA RTX 4060/4080 |
| **VRAM** | 6 GB | 8+ GB |
| **RAM** | 16 GB DDR4 | 32 GB DDR4 |
| **CUDA** | 12.1+ | Latest stable |

---

## 5. Dependencies

### 5.1 Core Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `fastrtc[stt]` | >= 0.0.19 | WebRTC audio streaming framework with STT support |
| `kokoro` | >= 0.9.4 | Text-to-Speech synthesis engine |
| `loguru` | >= 0.7.3 | Structured logging |

### 5.2 Local Model Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `transformers` | >= 4.43.0 | HuggingFace model loading and inference (Llama, Moonshine) |
| `torch` | >= 2.0.0 | Deep learning framework, CUDA GPU acceleration |
| `accelerate` | >= 0.20.0 | Efficient model loading with `device_map="auto"` |
| `safetensors` | >= 0.3.0 | Safe and fast model weight loading format |

### 5.3 Audio and Numerical Processing

| Package | Version | Purpose |
|---------|---------|---------|
| `numpy` | >= 1.24.0 | Array operations, audio data handling |
| `scipy` | >= 1.10.0 | Audio resampling (`scipy.signal.resample`) |

### 5.4 Transitive Dependencies (Auto-installed)

| Package | Installed By | Purpose |
|---------|-------------|---------|
| `gradio` | `fastrtc` | Web UI framework |
| `tokenizers` | `transformers` | Fast tokenization |
| `huggingface-hub` | `transformers` | Model utilities |
| `sentencepiece` | `transformers` | Tokenizer backend |

---

## 6. Frameworks Used

### 6.1 FastRTC

- **Type**: WebRTC Communication Framework
- **Role**: Handles real-time audio streaming between browser and server
- **Key Features Used**:
  - `Stream` — Creates WebRTC audio stream
  - `ReplyOnPause` — Detects when user stops speaking and triggers the AI response pipeline
  - `stream.ui` — Auto-generates Gradio web interface

### 6.2 HuggingFace Transformers

- **Type**: Machine Learning Model Framework
- **Role**: Loads and runs Llama 3.2 and Moonshine models
- **Key Features Used**:
  - `AutoModelForCausalLM` — Loads Llama 3.2 for text generation
  - `MoonshineForConditionalGeneration` — Loads Moonshine for speech-to-text
  - `AutoTokenizer` / `AutoProcessor` — Tokenization and audio preprocessing
  - `pipeline("text-generation")` — High-level text generation API
  - `device_map="auto"` — Automatic GPU placement

### 6.3 Kokoro (KPipeline)

- **Type**: Text-to-Speech Framework
- **Role**: Converts text responses to natural speech audio
- **Key Features Used**:
  - `KPipeline` — TTS synthesis pipeline
  - Voice selection (`af_heart`)
  - Streaming audio chunk generation

### 6.4 PyTorch

- **Type**: Deep Learning Framework
- **Role**: Backend for all model inference and GPU acceleration
- **Key Features Used**:
  - CUDA device management
  - TF32 precision optimization
  - Memory management (`empty_cache`, `set_per_process_memory_fraction`)
  - `torch.no_grad()` — Inference without gradient computation

### 6.5 Gradio

- **Type**: Web UI Framework
- **Role**: Provides browser-based interface for voice interaction
- **Key Features Used**:
  - WebRTC audio component (via FastRTC)
  - Theme customization (`gr.themes.Default` with blue color scheme)
  - Auto-launch in browser

---

## 7. Project File Structure

```
local-voice-ai-agent/
|-- local_voice_chat.py      # Application entry point (78 lines)
|-- gpu_config.py            # Core model engine (482 lines)
|-- requirements.txt         # Python dependencies
|-- pyproject.toml           # Project metadata
|-- uv.lock                  # Dependency lockfile
|-- README.md                # Project overview
|-- LOCAL_MODELS_README.md   # Local setup guide
|-- LICENSE                  # MIT License
|-- Llama-3.2-1B/            # LLM model weights (~2.5 GB)
|-- moonshine-base/          # STT model weights (~300 MB)
|-- Kokoro-82M/              # TTS model weights (~320 MB)
```

| File | Lines | Responsibility |
|------|-------|---------------|
| `gpu_config.py` | 482 | Model loading, GPU config, inference (STT, LLM, TTS), memory management |
| `local_voice_chat.py` | 78 | WebRTC stream setup, audio pipeline callback, Gradio UI launch |

---

## 8. Performance Characteristics

| Metric | RTX 4060 (8GB) | RTX 4080 (16GB) | CPU Only |
|--------|----------------|-----------------|----------|
| **Total Latency** | 1.5 - 3.3 sec | 1 - 2 sec | 10+ sec |
| **VRAM Usage** | 6 - 8 GB | 4 - 6 GB | N/A |
| **Precision** | float16 | float16 | float32 |
| **Max Response Tokens** | 256 | 256 | 100 |

---

## 9. Security and Privacy

- **No cloud APIs** — All inference runs locally on the user's GPU
- **No network calls** — Models are loaded from local directories, no internet required after setup
- **No data logging** — Audio and transcripts are processed in-memory only
- **No external telemetry** — Zero third-party data collection

---

*Report generated for Local Voice AI Agent v0.1.0*
