#!/usr/bin/env python3
"""
Simple TTS server using TTS.api with proper male voice selection and streaming support
"""

import os
import logging
from flask import Flask, request, Response, stream_with_context
from TTS.api import TTS
import tempfile
import time
import io
import wave

# Configure logging
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)

class SimpleTTSModel:
    def __init__(self):
        self.tts = None
        
    def load(self):
        """Load the TTS model"""
        print("🚀 Loading TTS model...")
        
        # Try multiple models until one works
        models_to_try = [
            ("tts_models/en/vctk/vits", "Multi-speaker VITS"),
            ("tts_models/en/ljspeech/glow-tts", "Single speaker Glow-TTS"),
            ("tts_models/en/ljspeech/tacotron2-DDC", "Single speaker Tacotron2")
        ]
        
        for model_name, description in models_to_try:
            try:
                print(f"📦 Trying {description}: {model_name}")
                self.tts = TTS(model_name)
                print(f"✅ {description} loaded successfully!")
                
                # Check speakers
                if hasattr(self.tts, 'speakers') and self.tts.speakers:
                    speakers = list(self.tts.speakers)
                    print(f"🎤 Available speakers ({len(speakers)}): {speakers[:10]}...")
                    
                    # Find male speakers
                    known_male_speakers = ['p225', 'p226', 'p227', 'p232', 'p237', 'p241', 'p243', 'p245', 'p246', 'p247']
                    available_male = [s for s in speakers if s in known_male_speakers]
                    if available_male:
                        print(f"🎭 Male speakers available: {available_male}")
                    else:
                        print("⚠️  No known male speakers found")
                else:
                    print("🎤 Single speaker model")
                
                return  # Success, stop trying other models
                
            except Exception as e:
                print(f"❌ Failed to load {description}: {e}")
                continue
        
        raise Exception("All TTS models failed to load")

    def split_into_sentences(self, text):
        """Split text into sentences for chunk processing"""
        import re
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def generate_speech_chunk(self, text):
        """Generate speech for a single chunk/sentence and return audio bytes"""
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            tmp_path = tmp_file.name
        
        try:
            # Check if model supports speakers
            if hasattr(self.tts, 'speakers') and self.tts.speakers:
                speakers = list(self.tts.speakers)
                
                # FORCE specific male speakers in order of preference
                male_preference = ['p225', 'p226', 'p227', 'p232', 'p237', 'p241', 'p243', 'p245']
                speaker_to_use = None
                
                for preferred in male_preference:
                    if preferred in speakers:
                        speaker_to_use = preferred
                        break
                
                if not speaker_to_use:
                    speaker_to_use = speakers[1] if len(speakers) > 1 else speakers[0]
                
                # Generate with selected speaker
                self.tts.tts_to_file(text=text, speaker=speaker_to_use, file_path=tmp_path)
            else:
                # Single speaker model
                self.tts.tts_to_file(text=text, file_path=tmp_path)
            
            # Read the audio file
            with open(tmp_path, 'rb') as f:
                audio_data = f.read()
            
            return audio_data
            
        finally:
            # Clean up temp file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    
    def generate_speech_streaming(self, text, language="en"):
        """Generate speech chunks and yield them as they're ready"""
        print(f"🗣️  Generating speech (streaming): '{text[:50]}...'")
        print(f"📏 Text length: {len(text)} characters")
        
        # Split into sentences
        sentences = self.split_into_sentences(text)
        print(f"📝 Split into {len(sentences)} chunks")
        
        for i, sentence in enumerate(sentences, 1):
            print(f"🔊 Chunk {i}/{len(sentences)}: '{sentence[:40]}...'")
            start_time = time.time()
            
            try:
                audio_data = self.generate_speech_chunk(sentence)
                generation_time = time.time() - start_time
                print(f"✅ Chunk {i} generated in {generation_time:.2f}s ({len(audio_data)} bytes)")
                
                # Yield the audio data
                yield audio_data
                
            except Exception as e:
                print(f"❌ Error generating chunk {i}: {e}")
                continue

# Initialize the model
tts_model = SimpleTTSModel()

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('text', 'Hello, this is a test.')
        language = data.get('language', 'en')
        stream = data.get('stream', True)  # Enable streaming by default
        
        print(f"🎯 Request received - Text: {text[:50]}...")
        print(f"🌊 Streaming mode: {stream}")
        
        if stream:
            # Stream audio chunks as they're generated
            def generate():
                for chunk in tts_model.generate_speech_streaming(text, language):
                    yield chunk
            
            return Response(stream_with_context(generate()), 
                          mimetype='audio/wav',
                          headers={'X-Content-Type-Options': 'nosniff'})
        else:
            # Original non-streaming mode (kept for compatibility)
            audio_data = list(tts_model.generate_speech_streaming(text, language))
            return Response(b''.join(audio_data), mimetype='audio/wav')
        
    except Exception as e:
        print(f"❌ Error in predict endpoint: {e}")
        return {"error": str(e)}, 500

@app.route('/health', methods=['GET'])
def health():
    return {
        "status": "healthy", 
        "model": "TTS with Male Voice",
        "speaker": "FORCED MALE SPEAKER",
        "platform": "macOS"
    }

if __name__ == '__main__':
    print("🚀 Starting TTS Server with FORCED Male Voice...")
    print("⏳ Loading model...")
    
    try:
        tts_model.load()
        print("✅ Model loaded successfully!")
        print("🌐 Server starting on http://localhost:8081")
        print("📝 Endpoints:")
        print("   POST /predict - Generate speech")
        print("   GET /health - Check server status")
        print("\n🎤 Using TTS with FORCED MALE SPEAKER")
        print("🔥 Ready to generate speech!")
        
        app.run(host='0.0.0.0', port=8081, debug=False)
    except Exception as e:
        print(f"❌ Failed to start server: {e}")
