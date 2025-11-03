from flask import Flask, render_template, request, jsonify, send_file
import sys
import numpy as np
import nltk
import string
import json
import io
import base64
import os
from nltk.tokenize import sent_tokenize
from neuttsair.neutts import NeuTTSAir
import soundfile as sf

# Download required NLTK data
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)

# Initialize TTS model (do this once at startup)
print("Loading TTS model...")
tts = NeuTTSAir(
    backbone_repo="neuphonic/neutts-air-q8-gguf",
    backbone_device="mps",
    codec_repo="neuphonic/neucodec",
    codec_device="mps"
)
print("TTS model loaded successfully!")

SAMPLES_DIR = "./samples"
REFERENCE_TEXT = "The sun dipped below the horizon, painting the sky in shades of orange and pink. Birds returned to their nests as the cool evening breeze rustled through the trees. In the distance, the sound of laughter echoed from a nearby park where children played their final games before nightfall."

def get_available_speakers():
    """Get list of available speaker names from samples directory."""
    speakers = []
    if os.path.exists(SAMPLES_DIR):
        for filename in os.listdir(SAMPLES_DIR):
            if filename.endswith('.wav'):
                speaker_name = filename[:-4]  # Remove .wav extension
                txt_path = os.path.join(SAMPLES_DIR, f"{speaker_name}.txt")
                if os.path.exists(txt_path):
                    speakers.append(speaker_name)
    return sorted(speakers)

def get_unique_filename(base_name):
    """Generate a unique filename if the base_name already exists."""
    if not base_name:
        base_name = "speaker"
    
    # Sanitize filename
    base_name = "".join(c for c in base_name if c.isalnum() or c in (' ', '-', '_')).strip()
    base_name = base_name.replace(' ', '_').lower()
    
    if not base_name:
        base_name = "speaker"
    
    counter = 1
    unique_name = base_name
    
    while os.path.exists(os.path.join(SAMPLES_DIR, f"{unique_name}.wav")):
        unique_name = f"{base_name}_{counter}"
        counter += 1
    
    return unique_name

def convert_to_speech(paragraph, speaker_name, sample_rate=24000):
    """Convert paragraph to speech and return audio with timing metadata."""
    # Load speaker reference
    ref_text_path = os.path.join(SAMPLES_DIR, f"{speaker_name}.txt")
    ref_audio_path = os.path.join(SAMPLES_DIR, f"{speaker_name}.wav")
    
    if not os.path.exists(ref_text_path) or not os.path.exists(ref_audio_path):
        raise ValueError(f"Speaker '{speaker_name}' not found")
    
    ref_text = open(ref_text_path, "r").read().strip()
    ref_codes = tts.encode_reference(ref_audio_path)
    
    sentences = sent_tokenize(paragraph)
    chunks = []
    metadata = []
    
    current_time = 0.0
    audio_chunks = []
    
    for sentence in sentences:
        original_sentence = sentence
        
        # Clean the sentence
        cleaned_sentence = sentence.replace('\n', ' ').replace('\t', ' ')
        cleaned_sentence = cleaned_sentence.translate(str.maketrans('', '', string.punctuation))
        
        # Split into chunks if needed
        sentence_chunks = []
        if len(cleaned_sentence.split()) > 35: 
            for i in range(0, len(cleaned_sentence.split()), 35):
                sentence_chunks.append(" ".join(cleaned_sentence.split()[i:i+35]))
        else:
            sentence_chunks.append(cleaned_sentence)
        
        # Generate audio for all chunks of this sentence
        sentence_audio_chunks = []
        for chunk in sentence_chunks:
            wav = tts.infer(chunk, ref_codes, ref_text)
            sentence_audio_chunks.append(wav)
            audio_chunks.append(wav)
        
        # Concatenate all chunks for this sentence to get total duration
        sentence_audio = np.concatenate(sentence_audio_chunks, axis=0)
        duration = len(sentence_audio) / sample_rate
        
        # Create metadata entry for this sentence
        start_time = current_time
        end_time = current_time + duration
        
        metadata.append({
            "original_sentence": original_sentence,
            "cleaned_sentence": cleaned_sentence,
            "start_time": round(start_time, 3),
            "end_time": round(end_time, 3),
            "duration": round(duration, 3)
        })
        
        current_time = end_time
    
    # Concatenate all audio chunks into single audio file
    wav = np.concatenate(audio_chunks, axis=0)
    
    return wav, metadata

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/speakers', methods=['GET'])
def get_speakers():
    """Return list of available speakers."""
    speakers = get_available_speakers()
    return jsonify({'speakers': speakers})

@app.route('/api/reference-text', methods=['GET'])
def get_reference_text():
    """Return the reference text for recording."""
    return jsonify({'text': REFERENCE_TEXT})

@app.route('/api/save-voice', methods=['POST'])
def save_voice():
    """Save uploaded voice recording and text."""
    try:
        data = request.get_json()
        speaker_name = data.get('name', '').strip()
        audio_base64 = data.get('audio', '')
        text = data.get('text', REFERENCE_TEXT)
        
        if not audio_base64:
            return jsonify({'error': 'No audio data provided'}), 400
        
        # Generate unique filename
        unique_name = get_unique_filename(speaker_name)
        
        # Create samples directory if it doesn't exist
        os.makedirs(SAMPLES_DIR, exist_ok=True)
        
        # Decode audio data
        audio_data = base64.b64decode(audio_base64.split(',')[1] if ',' in audio_base64 else audio_base64)
        
        # Save as temporary WebM file first
        temp_webm_path = os.path.join(SAMPLES_DIR, f"{unique_name}_temp.webm")
        with open(temp_webm_path, 'wb') as f:
            f.write(audio_data)
        
        # Convert WebM to WAV using soundfile/pydub
        try:
            # Try using pydub for conversion
            from pydub import AudioSegment
            audio = AudioSegment.from_file(temp_webm_path, format="webm")
            
            # Export as WAV with proper settings
            audio_path = os.path.join(SAMPLES_DIR, f"{unique_name}.wav")
            audio.export(audio_path, format="wav", parameters=["-ar", "24000", "-ac", "1"])
            
            # Remove temporary file
            os.remove(temp_webm_path)
        except ImportError:
            # If pydub not available, try ffmpeg directly
            import subprocess
            audio_path = os.path.join(SAMPLES_DIR, f"{unique_name}.wav")
            subprocess.run([
                'ffmpeg', '-i', temp_webm_path, 
                '-ar', '24000', '-ac', '1', 
                '-y', audio_path
            ], check=True, capture_output=True)
            os.remove(temp_webm_path)
        
        # Save text
        text_path = os.path.join(SAMPLES_DIR, f"{unique_name}.txt")
        with open(text_path, 'w') as f:
            f.write(text)
        
        return jsonify({
            'success': True,
            'speaker_name': unique_name,
            'message': f'Voice saved as "{unique_name}"'
        })
    
    except Exception as e:
        # Clean up temp file if it exists
        try:
            if 'temp_webm_path' in locals() and os.path.exists(temp_webm_path):
                os.remove(temp_webm_path)
        except:
            pass
        return jsonify({'error': str(e)}), 500

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.get_json()
        text = data.get('text', '')
        speaker = data.get('speaker', 'jo')
        
        if not text.strip():
            return jsonify({'error': 'Text cannot be empty'}), 400
        
        # Generate speech
        wav, metadata = convert_to_speech(text, speaker)
        
        # Convert audio to base64 for sending to client
        buffer = io.BytesIO()
        sf.write(buffer, wav, 24000, format='WAV')
        buffer.seek(0)
        audio_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        
        return jsonify({
            'audio': audio_base64,
            'metadata': metadata
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)