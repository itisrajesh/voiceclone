# NeuTTSAir – Fast, Reference‑Based Text‑to‑Speech  

---

## Table of Contents
1. [Features](#features)  
2. [Installation](#installation)  
3. [Quick Start (CLI)](#quick-start-cli)  
4. [Python / Notebook Usage](#python-notebook-usage)  
5. [Web UI (`app.py`)](#web-ui)  
6. [Reference Encoding](#reference-encoding)  
7. [Streaming Inference](#streaming-inference)  
8. [Project Structure](#project-structure)  
9. [Contributing & License](#contributing--license)  

---

## Features
- **Reference‑based voice cloning** – generate speech that mimics a speaker from a short reference audio file.  
- **GGUF backbones** (`neuphonic/neutts-air-q4-gguf`, `neuphonic/neutts-air-q8-gguf`) for fast inference with `llama‑cpp‑python`.  
- **ONNX decoder** (`neuphonic/neucodec-onnx-decoder`) for ultra‑low‑latency inference without loading the full codec encoder.  
- **Streaming API** (`NeuTTSAir.infer_stream`) for real‑time audio playback.  
- **Flask web service** (`app.py`) with speaker management, voice recording, and audio generation endpoints.  
- Example notebooks covering batch generation, interactive use, and streaming.  

---

## Installation

```bash
# Clone the repository
git clone https://github.com/your-org/neuttsair.git
cd neuttsair

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # .\venv\Scripts\activate on Windows

# Install required packages
pip install -r requirements.txt   # (if provided) otherwise:
pip install torch numpy pyaudio soundfile flask nltk tqdm
pip install llama-cpp-python      # for GGUF backbones
pip install onnxruntime           # for ONNX decoder
```

> **Note:**  
> - On macOS with Apple Silicon, set `backbone_device="mps"` and `codec_device="mps"` as shown in the examples.  
> - The Flask app uses `pydub`/`ffmpeg` for converting WebM recordings to WAV – ensure `ffmpeg` is installed (`brew install ffmpeg` on macOS, `apt-get install ffmpeg` on Linux).

---

## Quick Start (CLI)

All example scripts can be executed as modules:

```bash
# Basic inference (no streaming)
python -m examples.basic_example \
  --input_text "My name is Dave, and um, I'm from London" \
  --ref_audio ./samples/dave.wav \
  --ref_text ./samples/dave.txt \
  --backbone neuphonic/neutts-air-q4-gguf
```

### Encode a reference once (reduces latency)

```bash
python -m examples.encode_reference \
  --ref_audio ./samples/dave.wav \
  --output_path encoded_reference.pt
```

### Run the ONNX‑only decoder (minimal latency)

```bash
python -m examples.onnx_example \
  --input_text "My name is Dave, and um, I'm from London" \
  --ref_codes samples/dave.pt \
  --ref_text samples/dave.txt \
  --backbone neuphonic/neutts-air-q4-gguf
```

### Stream audio to your speakers

```bash
python -m examples.basic_streaming_example \
  --input_text "Hello, this is a streamed output." \
  --ref_audio ./samples/dave.wav \
  --ref_text ./samples/dave.txt \
  --backbone neuphonic/neutts-air-q8-gguf
```

---

## Python / Notebook Usage  

### Batch Generation (`examples/full_para_to_voice.ipynb`)

```python
from neuttsair.neutts import NeuTTSAir

tts = NeuTTSAir(
    backbone_repo="neuphonic/neutts-air-q8-gguf",
    backbone_device="mps",
    codec_repo="neuphonic/neucodec",
    codec_device="mps"
)

ref_text = open("../samples/jo.txt").read().strip()
ref_codes = tts.encode_reference("../samples/jo.wav")
wav = tts.infer(paragraph, ref_codes, ref_text)
```

### Interactive Generation (`examples/interactive_example.ipynb`)

```python
from neuttsair.neutts import NeuTTSAir
tts = NeuTTSAir(...)

ref_codes = tts.encode_reference("../samples/dave.wav")
wav = tts.infer("Your prompt here", ref_codes, ref_text)
Audio(wav, rate=24000)
```

### Streaming (`examples/basic_streaming_example.py`)

```python
for chunk in tts.infer_stream(text, ref_codes, ref_text):
    audio = (chunk * 32767).astype(np.int16)
    stream.write(audio.tobytes())
```

All notebooks are located in the `examples/` directory.

---

## Web UI (`app.py`)

Run the Flask server:

```bash
python app.py
```

### Endpoints

| Route | Method | Description |
|------|--------|-------------|
| `/api/speakers` | GET | Returns a JSON list of speaker IDs (derived from `samples/*.wav`). |
| `/api/reference-text` | GET | Returns the fixed reference paragraph shown in the UI. |
| `/api/save-voice` | POST | Accepts a base‑64‑encoded WebM recording + optional name, stores `*.wav` and `*.txt` under `samples/`. |
| `/generate` | POST | Body: `{ "text": "...", "speaker": "jo" }` → Returns base‑64‑encoded WAV and per‑sentence timing metadata. |
| `/` | GET | Serves the HTML UI (`templates/index.html`). |

The UI lets users:  
1. Choose an existing speaker or record a new one.  
2. Type or paste a paragraph.  
3. Receive generated audio instantly (with start/end timestamps for each sentence).  

---

## Reference Encoding

NeuTTSAir separates **reference encoding** (speaker voice) from **text inference**.  
Pre‑encoding a reference reduces per‑generation latency:

```python
ref_codes = tts.encode_reference("samples/dave.wav")
torch.save(ref_codes, "samples/dave.pt")
```

Later you can pass `--ref_codes samples/dave.pt` to the CLI or `ref_codes` argument in Python.

---

## Streaming Inference

Streaming is currently only supported when the backbone is a GGUF model (see `basic_streaming_example.py`).  
The generator `tts.infer_stream` yields audio chunks that can be piped directly to a sound output device (e.g., via `pyaudio`).  

---

## Project Structure

```
├── app.py                     # Flask web service
├── examples/                  # Ready‑to‑run scripts & notebooks
│   ├── basic_example.py
│   ├── basic_streaming_example.py
│   ├── encode_reference.py
│   ├── full_para_to_voice.ipynb
│   ├── interactive_example.ipynb
│   └── onnx_example.py
├── samples/                   # Example reference wav & txt files (dave, jo, …)
├── neuttsair/                 # Library code (NeuTTSAir implementation)
│   └── neutts.py
├── templates/                 # HTML template for the Flask UI
│   └── index.html
└── README.md                  # **This file**
```
 