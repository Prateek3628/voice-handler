#!/usr/bin/env python3
"""
Interactive TTS client to test the local TTS server with streaming support
"""

import requests
import json
import os
import tempfile
import subprocess
import threading
import time
from queue import Queue

SERVER_URL = "http://localhost:8081"

def test_server():
    """Test if the server is running"""
    try:
        response = requests.get(f"{SERVER_URL}/health", timeout=5)
        if response.status_code == 200:
            print("✅ Server is running!")
            print(f"📊 Server info: {response.json()}")
            return True
        else:
            print(f"⚠️  Server responded with status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to server. Make sure the server is running on port 8081")
        return False
    except Exception as e:
        print(f"❌ Error checking server: {e}")
        return False

def play_audio_file(file_path):
    """Play an audio file using available player"""
    try:
        # Use afplay on macOS
        subprocess.run(['afplay', file_path], check=True, 
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        try:
            # Try ffplay as alternative
            subprocess.run(['ffplay', '-nodisp', '-autoexit', file_path], 
                         check=True, stderr=subprocess.DEVNULL)
            return True
        except:
            return False

def generate_speech_streaming(text, language="en"):
    """Generate speech with streaming - play chunks as they arrive"""
    try:
        print(f"\n🎤 Generating speech (streaming): '{text[:60]}...'")
        print(f"⏱️  Playing chunks as they're generated...")
        
        start_time = time.time()
        chunk_count = 0
        total_bytes = 0
        
        # Create a queue for audio chunks
        audio_queue = Queue()
        playback_done = threading.Event()
        
        # Player thread
        def player_thread():
            while True:
                item = audio_queue.get()
                if item is None:  # Sentinel to stop
                    break
                
                chunk_data, chunk_num = item
                
                # Save chunk to temp file and play
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                    tmp_file.write(chunk_data)
                    tmp_path = tmp_file.name
                
                print(f"🔊 Playing chunk {chunk_num}...")
                play_audio_file(tmp_path)
                
                # Clean up
                try:
                    os.unlink(tmp_path)
                except:
                    pass
            
            playback_done.set()
        
        # Start player thread
        player = threading.Thread(target=player_thread, daemon=True)
        player.start()
        
        # Stream request to server
        response = requests.post(
            f"{SERVER_URL}/predict",
            json={"text": text, "language": language, "stream": True},
            stream=True,
            timeout=60
        )
        
        if response.status_code == 200:
            # Read chunks from stream
            current_chunk = b''
            
            for data in response.iter_content(chunk_size=4096):
                if data:
                    current_chunk += data
                    
                    # Check if we have a complete WAV file (simple heuristic)
                    # WAV files start with "RIFF" and contain "WAVE"
                    if b'RIFF' in current_chunk and b'WAVE' in current_chunk:
                        # Try to find the end of this WAV file
                        if len(current_chunk) > 44:  # Minimum WAV header size
                            # Extract file size from RIFF header
                            try:
                                riff_size = int.from_bytes(current_chunk[4:8], 'little')
                                expected_size = riff_size + 8
                                
                                if len(current_chunk) >= expected_size:
                                    # We have a complete chunk
                                    chunk_count += 1
                                    chunk_data = current_chunk[:expected_size]
                                    total_bytes += len(chunk_data)
                                    
                                    # Add to queue for playback
                                    audio_queue.put((chunk_data, chunk_count))
                                    
                                    # Keep remainder for next chunk
                                    current_chunk = current_chunk[expected_size:]
                                    
                                    elapsed = time.time() - start_time
                                    print(f"✅ Chunk {chunk_count} received ({len(chunk_data)} bytes) - {elapsed:.1f}s elapsed")
                            except:
                                pass
            
            # Handle any remaining data
            if len(current_chunk) > 44 and b'RIFF' in current_chunk:
                chunk_count += 1
                total_bytes += len(current_chunk)
                audio_queue.put((current_chunk, chunk_count))
                print(f"✅ Final chunk {chunk_count} received ({len(current_chunk)} bytes)")
            
            # Signal player to stop
            audio_queue.put(None)
            
            # Wait for playback to finish
            print("⏳ Waiting for playback to complete...")
            playback_done.wait()
            
            total_time = time.time() - start_time
            print(f"\n✅ Complete! {chunk_count} chunks, {total_bytes} bytes in {total_time:.1f}s")
            return True
        else:
            print(f"❌ Error: Server returned status {response.status_code}")
            return False
            
    except requests.exceptions.Timeout:
        print("❌ Request timed out.")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def generate_speech(text, language="en", streaming=True):
    """Generate speech from text - with optional streaming"""
    if streaming:
        return generate_speech_streaming(text, language)
    else:
        # Fallback to non-streaming (original implementation)
        try:
            print(f"\n🎤 Generating speech (non-streaming): '{text}'")
            
            response = requests.post(
                f"{SERVER_URL}/predict",
                json={"text": text, "language": language, "stream": False},
                timeout=60
            )
            
            if response.status_code == 200:
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                    tmp_file.write(response.content)
                    tmp_path = tmp_file.name
                
                print(f"✅ Audio generated! ({len(response.content)} bytes)")
                print("🔊 Playing audio...")
                play_audio_file(tmp_path)
                print("✅ Done!")
                
                try:
                    os.unlink(tmp_path)
                except:
                    pass
                
                return True
            else:
                print(f"❌ Error: Server returned status {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Error: {e}")
            return False

def main():
    print("=" * 60)
    print("🎙️  TTS Client - Interactive Text-to-Speech Testing")
    print("=" * 60)
    print()
    
    # Test server connection
    if not test_server():
        print("\n❌ Please start the server first:")
        print("   python male_voice_server.py")
        return
    
    print("\n" + "=" * 60)
    print("💡 Instructions:")
    print("   - Type your text and press Enter to generate speech")
    print("   - Type 'quit' or 'exit' to stop")
    print("   - Type 'test' to run a quick test")
    print("=" * 60)
    
    while True:
        print()
        text = input("📝 Enter text to speak (or 'quit' to exit): ").strip()
        
        if not text:
            print("⚠️  Please enter some text!")
            continue
        
        if text.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if text.lower() == 'test':
            text = "Hello! This is a test of the text to speech system with a male voice."
            print(f"🧪 Running test with: '{text}'")
        
        generate_speech(text)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
