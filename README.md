<div align="center">

# 🎙️ Local Voice AI Agent with RAG

**A real-time voice conversation system powered entirely by local AI models with Resume-based Question Answering.**
**No cloud APIs. No data leaving your machine. Complete privacy by design.**

[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1%2B-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<img src="architecture-overview.png" alt="Local Voice AI Agent — Architecture Overview" width="420"/>

</div>

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Real-time Speech-to-Text** | Moonshine model converts voice to text locally |
| **Local LLM Inference** | Llama 3.2 1B generates intelligent responses on-device |
| **Text-to-Speech Synthesis** | Kokoro 82M produces natural-sounding voice output |
| **Resume RAG Integration** | Upload resumes for context-aware question answering |
| **Web Interface** | Browser-based UI via Gradio and WebRTC |
| **GPU Acceleration** | Optimized for NVIDIA RTX 4060/4080 with CUDA |
| **Complete Privacy** | All processing happens locally — zero telemetry |

## 🏗️ Architecture

```
User Voice → [ Moonshine STT ] → Text → [ RAG Engine ] → Context → [ Llama 3.2 LLM ] → Response → [ Kokoro TTS ] → Audio Output
                                                ↑                                      ↑
                                      Resume Upload                    WebRTC Stream (FastRTC + Gradio)
```

| Stage | Model/Component | Role |
|-------|----------------|------|
| Speech-to-Text | Moonshine Base | Converts audio to text (16 kHz, beam search) |
| RAG Engine | SimpleRAG | Processes resumes, retrieves relevant chunks |
| Language Model | Llama 3.2 1B | Generates responses using resume context |
| Text-to-Speech | Kokoro 82M | Synthesizes 24 kHz speech audio |

## 🚀 Quick Start

### Prerequisites

- **Python 3.13+**
- **NVIDIA GPU** with 6 GB+ VRAM (RTX 4060 / 4080 recommended)
- **CUDA 12.1+**

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/voice-agent-local.git
cd voice-agent-local

# Create & activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

### Download Models

Download and place the following model directories in the project root:

| Model | Directory | Source |
|-------|-----------|--------|
| Llama 3.2 1B | `Llama-3.2-1B/` | [HuggingFace](https://huggingface.co/meta-llama/Llama-3.2-1B) |
| Moonshine Base | `moonshine-base/` | [HuggingFace](https://huggingface.co/UsefulSensors/moonshine-base) |
| Kokoro 82M | `Kokoro-82M/` | [HuggingFace](https://huggingface.co/hexgrad/Kokoro-82M) |

### Run

```bash
python fixed_voice_agent.py
```

The Gradio web interface will launch automatically in your default browser.

## 📁 Project Structure

```
voice-agent-local/
├── fixed_voice_agent.py       # Main application — Voice agent with RAG integration
├── local_voice_chat.py        # Original voice agent — WebRTC stream + Gradio UI
├── gpu_config.py              # Core engine — model loading, inference, GPU management
├── rag_engine.py              # RAG functionality — Resume processing and retrieval
├── requirements.txt           # Python dependencies
├── pyproject.toml             # Project metadata
├── PROJECT_REPORT.md          # Detailed project report
├── architecture-overview.png  # System architecture infographic
├── LICENSE                    # MIT License
├── Llama-3.2-1B/              # LLM model weights   (not tracked in git)
├── moonshine-base/            # STT model weights   (not tracked in git)
└── Kokoro-82M/                # TTS model weights   (not tracked in git)
```

## 🛠️ Tech Stack

| Technology | Version | Purpose |
|-----------|---------|---------|
| [Python](https://www.python.org/) | 3.13+ | Primary language |
| [PyTorch](https://pytorch.org/) | ≥ 2.0.0 | Deep learning framework, CUDA acceleration |
| [Transformers](https://huggingface.co/docs/transformers) | ≥ 4.43.0 | Model loading & inference (Llama, Moonshine) |
| [FastRTC](https://github.com/frederik-ai/fastrtc) | ≥ 0.0.19 | WebRTC real-time audio streaming |
| [Gradio](https://www.gradio.app/) | via FastRTC | Browser-based web interface |
| [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) | ≥ 0.9.4 | Text-to-Speech synthesis |
| [Loguru](https://github.com/Delgan/loguru) | ≥ 0.7.3 | Structured logging |
| [NumPy](https://numpy.org/) | ≥ 1.24.0 | Audio data processing |
| [SciPy](https://scipy.org/) | ≥ 1.10.0 | Audio resampling |
| [Accelerate](https://huggingface.co/docs/accelerate) | ≥ 0.20.0 | Efficient GPU model loading |
| [Safetensors](https://huggingface.co/docs/safetensors) | ≥ 0.3.0 | Safe model weight format |

## 💻 System Requirements

| | Minimum | Recommended |
|---|---------|-------------|
| **CPU** | Intel i5-8400 / AMD Ryzen 5 2600 | Intel i7-10700K / AMD Ryzen 7 3700X |
| **RAM** | 16 GB DDR4 | 32 GB DDR4 |
| **GPU** | NVIDIA GTX 1060 6 GB | NVIDIA RTX 4060 / 4080 (8 GB+ VRAM) |
| **Storage** | 10 GB free | 20 GB free (SSD) |

## ⚡ Performance

| Metric | RTX 4060 (8 GB) | RTX 4080 (16 GB) |
|--------|-----------------|-------------------|
| Total Latency | 1.5 – 3.3 s | 1 – 2 s |
| VRAM Usage | 6 – 8 GB | 4 – 6 GB |
| Precision | float16 | float16 |
| Max Response Tokens | 256 | 256 |

## ⚙️ Configuration

### GPU Settings

GPU environment is auto-configured in `gpu_config.py`:

- TF32 precision enabled for faster matrix operations
- VRAM capped at 90 % to prevent OOM
- Automatic device detection (CUDA → CPU fallback)

### Generation Parameters

Tuned per VRAM tier in `gpu_config.py`:

```python
# RTX 4060 (8 GB+ VRAM)
{
    "max_length": 256,
    "temperature": 0.6,
    "top_p": 0.9,
    "repetition_penalty": 1.15,
}
```

## 🔧 Troubleshooting

<details>
<summary><strong>GPU Not Detected</strong></summary>

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```
</details>

<details>
<summary><strong>Model Loading Errors</strong></summary>

Verify all model directories exist and contain the required files:

```bash
ls Llama-3.2-1B/config.json
ls moonshine-base/config.json
ls Kokoro-82M/config.json
```
</details>

<details>
<summary><strong>Audio Issues</strong></summary>

Ensure your browser has microphone permissions enabled. FastRTC handles audio capture via WebRTC — no additional audio libraries needed.
</details>

## 🔒 Security & Privacy

- All inference runs locally on your GPU
- No network calls after initial model download
- Audio and transcripts are processed in-memory only
- Zero third-party data collection or telemetry

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

| Project | Contribution |
|---------|-------------|
| [FastRTC](https://github.com/frederik-ai/fastrtc) | WebRTC communication framework |
| [Meta Llama](https://llama.meta.com/) | Llama 3.2 language model |
| [Moonshine](https://huggingface.co/UsefulSensors/moonshine-base) | Speech-to-text model |
| [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) | Text-to-speech model |
| [NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit) | GPU acceleration toolkit |

---

<div align="center">

**Built for privacy-conscious AI enthusiasts.**

If you find this project useful, consider giving it a ⭐

</div>