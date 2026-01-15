from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import whisper
import os
import tempfile
import uvicorn
import requests
import json
import threading
import logging
import time
import uuid
import subprocess
import numpy as np
import shutil

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Bulletproof Whisper API",
    description="Whisper transcription with robust error handling, validation, and chunking",
    version="1.0.0"
)

def clear_whisper_cache():
    """Clear Whisper model cache to force re-download"""
    try:
        import whisper
        cache_dir = whisper._MODELS_CACHE if hasattr(whisper, '_MODELS_CACHE') else os.path.expanduser("~/.cache/whisper")
        if os.path.exists(cache_dir):
            logger.info(f"Clearing Whisper cache: {cache_dir}")
            shutil.rmtree(cache_dir)
            os.makedirs(cache_dir, exist_ok=True)
            return True
    except Exception as e:
        logger.warning(f"Failed to clear cache: {e}")
    return False

def load_whisper_model_robust(model_name="turbo", max_retries=3):
    """
    Robust Whisper model loading with fallbacks and retries
    """
    models_to_try = [
        model_name,      # Try requested model first
        "base",          # Fallback to base model
        "tiny"           # Last resort - fastest/smallest
    ]
    
    for model in models_to_try:
        for attempt in range(max_retries):
            try:
                logger.info(f"Attempting to load Whisper model '{model}' (attempt {attempt + 1}/{max_retries})")
                
                # Clear cache on first retry attempt
                if attempt == 1:
                    clear_whisper_cache()
                
                # Try loading the model
                loaded_model = whisper.load_model(
                    model,
                    download_root=None,  # Use default cache location
                    in_memory=False      # Don't load in memory to save RAM
                )
                
                logger.info(f"Successfully loaded Whisper model: {model}")
                return loaded_model, model
                
            except Exception as e:
                logger.warning(f"Failed to load model '{model}' on attempt {attempt + 1}: {e}")
                
                # If it's a checksum error, clear cache and retry
                if "checksum" in str(e).lower() or "sha256" in str(e).lower():
                    logger.info("Checksum error detected, clearing cache...")
                    clear_whisper_cache()
                
                # Wait before retry
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 5  # Progressive backoff
                    logger.info(f"Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"All attempts failed for model '{model}': {e}")
    
    raise RuntimeError(f"Failed to load any Whisper model after trying: {models_to_try}")

# Load Whisper model with robust error handling
logger.info("Loading Whisper model...")
try:
    model, loaded_model_name = load_whisper_model_robust("turbo")
    logger.info(f"Whisper model '{loaded_model_name}' loaded successfully!")
except Exception as e:
    logger.error(f"Critical error: Failed to load any Whisper model: {e}")
    raise RuntimeError(f"Cannot start API without a working Whisper model: {e}")

# Ollama configuration
OLLAMA_URL = "http://host.docker.internal:11434"
OLLAMA_MODEL = "gemma3:4b"

# In-memory storage for jobs
jobs = {}

def validate_audio_file(audio_path):
    """
    Enhanced audio validation with comprehensive checks
    """
    try:
        # Basic file existence and size
        if not os.path.exists(audio_path):
            return False, "Audio file does not exist"
        
        file_size = os.path.getsize(audio_path)
        if file_size < 10000:  # 10KB minimum
            return False, f"File too small: {file_size} bytes (minimum 10KB)"
        
        if file_size > 500 * 1024 * 1024:  # 500MB maximum
            return False, f"File too large: {file_size} bytes (maximum 500MB)"
        
        # Use ffprobe for detailed validation
        result = subprocess.run([
            'ffprobe', '-v', 'quiet', '-print_format', 'json',
            '-show_format', '-show_streams', audio_path
        ], capture_output=True, text=True)
        
        if result.returncode != 0:
            return False, f"Invalid audio file format: {result.stderr}"
        
        try:
            info = json.loads(result.stdout)
        except json.JSONDecodeError:
            return False, "Could not parse audio file information"
        
        # Check for audio streams
        streams = info.get('streams', [])
        if not streams:
            return False, "No streams found in file"
        
        audio_streams = [s for s in streams if s and s.get('codec_type') == 'audio']
        if not audio_streams:
            return False, "No audio streams found in file"
        
        # Get format and duration info
        format_info = info.get('format', {})
        if not format_info:
            return False, "No format information found"
        
        duration = float(format_info.get('duration', 0))
        
        # Duration validation
        if duration < 2.0:  # Increased minimum for reliability
            return False, f"Audio too short: {duration:.1f}s (minimum 2.0s)"
        
        if duration > 7200:  # 2 hours maximum
            return False, f"Audio too long: {duration:.1f}s (maximum 2 hours)"
        
        # Audio stream validation
        audio_stream = audio_streams[0]
        sample_rate = int(audio_stream.get('sample_rate', 0))
        
        if sample_rate < 8000:
            return False, f"Sample rate too low: {sample_rate}Hz (minimum 8kHz)"
        
        logger.info(f"Audio validation passed: {duration:.1f}s, {sample_rate}Hz, {file_size} bytes")
        
        return True, {
            "duration": duration,
            "sample_rate": sample_rate,
            "file_size": file_size,
            "format": format_info.get('format_name', 'unknown'),
            "codec": audio_stream.get('codec_name', 'unknown')
        }
        
    except Exception as e:
        logger.error(f"Audio validation error: {e}")
        return False, f"Audio validation error: {str(e)}"

def convert_audio_for_whisper(input_path, output_path):
    """
    Convert audio to Whisper-friendly format with error handling
    """
    try:
        # Convert to 16kHz mono WAV with error handling
        result = subprocess.run([
            'ffmpeg', '-i', input_path,
            '-ar', '16000',          # 16kHz sample rate
            '-ac', '1',              # Mono
            '-c:a', 'pcm_s16le',     # 16-bit PCM
            '-avoid_negative_ts', 'make_zero',  # Handle timing issues
            '-y',                    # Overwrite output
            output_path
        ], capture_output=True, text=True)
        
        if result.returncode != 0:
            logger.error(f"Audio conversion failed: {result.stderr}")
            return False, result.stderr
        
        # Verify converted file
        if not os.path.exists(output_path) or os.path.getsize(output_path) < 1000:
            return False, "Conversion produced invalid file"
        
        logger.info("Audio converted to Whisper-friendly format")
        return True, "Conversion successful"
        
    except Exception as e:
        logger.error(f"Audio conversion error: {e}")
        return False, f"Conversion error: {str(e)}"

def chunk_and_transcribe(wav_path, total_duration, max_chunk_s=45):
    """
    Enhanced chunking with better error handling and no deprecated functions
    """
    try:
        # Import with error handling
        try:
            import librosa
            import scipy.io.wavfile
        except ImportError as e:
            raise Exception(f"Required audio libraries not available: {e}")
        
        # Load audio with validation
        try:
            y, sr = librosa.load(wav_path, sr=16000)
        except Exception as e:
            raise Exception(f"Failed to load audio with librosa: {e}")
        
        if len(y) == 0:
            raise Exception("Audio file contains no data after loading")
        
        total_secs = len(y) / sr
        logger.info(f"Chunking {total_secs:.1f}s audio into {max_chunk_s}s chunks")
        
        texts = []
        successful_chunks = 0
        
        for start in np.arange(0, total_secs, max_chunk_s):
            end = min(start + max_chunk_s, total_secs)
            start_sample = int(start * sr)
            end_sample = int(end * sr)
            chunk = y[start_sample:end_sample]
            
            # Skip very short chunks
            if len(chunk) < sr * 1.0:  # Skip chunks shorter than 1 second
                logger.warning(f"Skipping short chunk {start:.0f}-{end:.0f}s")
                continue
            
            # Create temporary file for chunk
            chunk_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                    chunk_path = tmp.name
                
                # Write chunk using scipy (replaces deprecated librosa.output.write_wav)
                chunk_int16 = (chunk * 32767).astype(np.int16)
                scipy.io.wavfile.write(chunk_path, sr, chunk_int16)
                
                # Transcribe chunk with simple settings
                chunk_result = model.transcribe(
                    chunk_path, 
                    language='en',
                    temperature=0,
                    word_timestamps=False  # Disable for chunking
                )
                
                # Validate chunk result
                if chunk_result and isinstance(chunk_result, dict):
                    text = chunk_result.get('text', '').strip()
                    if text:
                        texts.append(text)
                        successful_chunks += 1
                        logger.info(f"Chunk {successful_chunks} ({start:.0f}-{end:.0f}s): {len(text)} chars")
                    else:
                        logger.warning(f"Chunk {start:.0f}-{end:.0f}s produced empty text")
                else:
                    logger.warning(f"Chunk {start:.0f}-{end:.0f}s returned invalid result")
                    
            except Exception as chunk_error:
                logger.warning(f"Chunk {start:.0f}-{end:.0f}s failed: {chunk_error}")
            finally:
                # Clean up chunk file
                if chunk_path and os.path.exists(chunk_path):
                    try:
                        os.unlink(chunk_path)
                    except:
                        pass
        
        if not texts:
            raise Exception("No chunks produced valid transcription")
        
        combined_text = ' '.join(texts)
        logger.info(f"Chunking complete: {successful_chunks} successful chunks, {len(combined_text)} total characters")
        
        return combined_text
        
    except Exception as e:
        logger.error(f"Chunking failed: {e}")
        raise

def safe_whisper_transcribe(audio_path):
    """
    Bulletproof transcription with multiple fallback strategies
    """
    converted_path = None
    try:
        # Step 1: Validate audio file
        logger.info("Validating audio file...")
        valid, validation_result = validate_audio_file(audio_path)
        if not valid:
            raise Exception(f"Audio validation failed: {validation_result}")
        
        audio_info = validation_result
        duration = audio_info['duration']
        
        # Step 2: Convert to Whisper-friendly format
        logger.info("Converting audio format...")
        base, ext = os.path.splitext(audio_path)
        converted_path = f"{base}_converted.wav"
        
        conversion_success, conversion_msg = convert_audio_for_whisper(audio_path, converted_path)
        
        if conversion_success:
            use_path = converted_path
            logger.info("Using converted audio file")
        else:
            logger.warning(f"Conversion failed ({conversion_msg}), using original file")
            use_path = audio_path
        
        # Step 3: Choose transcription strategy based on duration
        if duration > 90:  # Use chunking for files longer than 1.5 minutes
            logger.info(f"Long audio ({duration:.1f}s), using chunking strategy")
            try:
                transcription_text = chunk_and_transcribe(use_path, duration)
                
                return True, {
                    'result': {
                        'text': transcription_text,
                        'language': 'en',
                        'segments': []  # Chunking doesn't preserve detailed segments
                    },
                    'audio_info': audio_info,
                    'method': 'chunked_transcription',
                    'chunks_used': True
                }
            except Exception as chunk_error:
                logger.warning(f"Chunking failed: {chunk_error}, falling back to regular transcription")
                # Continue to regular transcription
        
        # Step 4: Regular transcription with multiple attempts
        logger.info("Using regular transcription strategy")
        attempts = [
            # Attempt 1: Most basic and reliable
            {
                "language": "en",
                "temperature": 0,
                "word_timestamps": False
            },
            # Attempt 2: With word timestamps (can cause tensor issues)
            {
                "language": "en", 
                "temperature": 0,
                "word_timestamps": True
            },
            # Attempt 3: Auto-detect language fallback
            {
                "temperature": 0.2,
                "word_timestamps": False
            }
        ]
        
        last_error = None
        for i, params in enumerate(attempts, start=1):
            try:
                logger.info(f"Transcription attempt {i}/3 with params: {params}")
                
                # Perform transcription
                result = model.transcribe(use_path, **params)
                
                # Comprehensive result validation
                if result is None:
                    raise Exception("Whisper returned None result")
                
                if not isinstance(result, dict):
                    raise Exception(f"Whisper returned invalid type: {type(result)}")
                
                # Validate text content
                text = result.get('text')
                if text is None:
                    raise Exception("No 'text' field in result")
                
                text = text.strip()
                if not text:
                    raise Exception("Empty transcription text")
                
                # Validate and clean segments
                segments = result.get('segments', [])
                cleaned_segments = []
                
                if segments and isinstance(segments, list):
                    for seg in segments:
                        if seg and isinstance(seg, dict):
                            cleaned_seg = {
                                'start': float(seg.get('start', 0)),
                                'end': float(seg.get('end', 0)),
                                'text': str(seg.get('text', '')),
                                'words': []
                            }
                            
                            # Clean words if present
                            words = seg.get('words', [])
                            if words and isinstance(words, list):
                                for word in words:
                                    if word and isinstance(word, dict):
                                        cleaned_word = {
                                            'start': float(word.get('start', 0)),
                                            'end': float(word.get('end', 0)),
                                            'word': str(word.get('word', ''))
                                        }
                                        cleaned_seg['words'].append(cleaned_word)
                            
                            cleaned_segments.append(cleaned_seg)
                
                # Update result with cleaned data
                result['segments'] = cleaned_segments
                
                logger.info(f"Transcription successful on attempt {i}: {len(text)} characters, {len(cleaned_segments)} segments")
                
                return True, {
                    'result': result,
                    'audio_info': audio_info,
                    'method': f'regular_transcription_attempt_{i}',
                    'params_used': params
                }
                
            except Exception as e:
                last_error = str(e)
                logger.warning(f"Transcription attempt {i} failed: {e}")
                
                # Check for specific error types
                if any(keyword in str(e).lower() for keyword in ['tensor', 'reshape', 'cuda', 'memory']):
                    logger.error(f"Hardware/tensor error detected: {e}")
                    break  # Don't try more attempts for hardware issues
                
                continue
        
        # All attempts failed
        raise Exception(f"All transcription attempts failed. Last error: {last_error}")
        
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        return False, str(e)
    finally:
        # Clean up converted file
        if converted_path and os.path.exists(converted_path):
            try:
                os.unlink(converted_path)
                logger.info("Cleaned up converted audio file")
            except Exception as cleanup_error:
                logger.warning(f"Failed to clean up converted file: {cleanup_error}")

def analyze_with_gemma(transcription: str):
    """
    Enhanced Gemma analysis with better error handling
    """
    try:
        if not transcription or not transcription.strip():
            return {"success": False, "error": "Empty transcription provided"}
        
        prompt = f"""
        Analyze this sales call transcript between a sales representative and a customer:

        TRANSCRIPT:
        {transcription}

        Please provide a structured analysis with:
        1. Overall call quality score (1-10)
        2. Key conversation highlights (3-5 bullet points)
        3. Sales effectiveness assessment
        4. Customer engagement level
        5. Areas for improvement
        6. Recommended next steps
        7. Sales outcome prediction: [Sold | Follow-up Required | Not Interested | Bad Lead]

        Keep the analysis concise and actionable.
        """
        
        payload = {
            'model': OLLAMA_MODEL,
            'prompt': prompt,
            'stream': False,
            'options': {
                'temperature': 0.3,
                'top_p': 0.9,
                'num_predict': 1000  # Limit response length
            }
        }
        
        logger.info("Sending transcription to Gemma for analysis...")
        response = requests.post(
            f"{OLLAMA_URL}/api/generate", 
            json=payload, 
            timeout=120
        )
        
        if response.status_code == 200:
            result = response.json()
            analysis_text = result.get('response', '').strip()
            
            if analysis_text:
                return {
                    "success": True,
                    "analysis": analysis_text,
                    "model_used": OLLAMA_MODEL,
                    "analysis_length": len(analysis_text)
                }
            else:
                return {
                    "success": False,
                    "error": "Gemma returned empty analysis"
                }
        else:
            logger.error(f"Gemma analysis failed: HTTP {response.status_code}")
            return {
                "success": False,
                "error": f"Gemma request failed: HTTP {response.status_code}"
            }
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Gemma connection error: {e}")
        return {
            "success": False,
            "error": "Could not connect to Gemma analysis service"
        }
    except Exception as e:
        logger.error(f"Gemma analysis error: {e}")
        return {
            "success": False,
            "error": f"Analysis failed: {str(e)}"
        }

def process_audio_background(job_id: str, audio_path: str, filename: str):
    """
    Enhanced background processing with comprehensive error handling
    """
    try:
        logger.info(f"Starting background processing for job {job_id}: {filename}")
        
        # Update job status
        jobs[job_id]["status"] = "validating"
        jobs[job_id]["progress"] = "Validating audio file..."
        
        # Step 1: Transcription
        jobs[job_id]["status"] = "transcribing"
        jobs[job_id]["progress"] = "Running transcription..."
        
        success, transcription_result = safe_whisper_transcribe(audio_path)
        
        if not success:
            raise Exception(f"Transcription failed: {transcription_result}")
        
        transcription_data = transcription_result['result']
        audio_info = transcription_result['audio_info']
        method_used = transcription_result['method']
        
        # Step 2: Analysis
        jobs[job_id]["status"] = "analyzing"
        jobs[job_id]["progress"] = "Running Gemma analysis..."
        
        analysis_result = analyze_with_gemma(transcription_data['text'])
        
        # Step 3: Build final result
        final_result = {
            'success': True,
            'transcription': transcription_data['text'],
            'language': transcription_data.get('language', 'en'),
            'audio_info': audio_info,
            'transcription_method': method_used,
            'analysis': analysis_result,
            'segments': transcription_data.get('segments', []),
            'processing_info': {
                'filename': filename,
                'job_id': job_id,
                'processed_at': time.time(),
                'model_used': loaded_model_name
            }
        }
        
        # Update job with success
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = "Processing complete!"
        jobs[job_id]["result"] = final_result
        jobs[job_id]["completed_at"] = time.time()
        
        logger.info(f"Job {job_id} completed successfully")
        
    except Exception as e:
        logger.error(f"Job {job_id} failed: {e}")
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        jobs[job_id]["completed_at"] = time.time()
    
    finally:
        # Clean up audio file
        if os.path.exists(audio_path):
            try:
                os.unlink(audio_path)
                logger.info(f"Cleaned up audio file for job {job_id}")
            except Exception as cleanup_error:
                logger.warning(f"Failed to clean up audio file: {cleanup_error}")

@app.post("/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    """
    Upload audio file for transcription and analysis
    """
    try:
        # Validate upload
        if not audio.filename:
            raise HTTPException(status_code=400, detail="No file selected")
        
        # Log content type but don't strictly enforce (some valid audio has wrong MIME)
        if audio.content_type and not audio.content_type.startswith('audio/'):
            logger.warning(f"Unexpected content type: {audio.content_type}, proceeding anyway")
        
        # Generate job ID
        job_id = str(uuid.uuid4())
        
        # Determine file extension
        file_extension = os.path.splitext(audio.filename)[1].lower()
        if not file_extension:
            file_extension = '.mp3'  # Default to mp3
        
        # Create temporary file path
        temp_path = f"/tmp/audio_{job_id}{file_extension}"
        
        # Read and validate file content
        content = await audio.read()
        
        if len(content) < 10000:  # 10KB minimum
            raise HTTPException(status_code=400, detail="File too small (minimum 10KB)")
        
        if len(content) > 500 * 1024 * 1024:  # 500MB maximum
            raise HTTPException(status_code=400, detail="File too large (maximum 500MB)")
        
        # Save uploaded file
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Create job record
        jobs[job_id] = {
            "id": job_id,
            "filename": audio.filename,
            "status": "queued",
            "progress": "Audio file received and queued for processing...",
            "created_at": time.time(),
            "file_size": len(content),
            "completed_at": None,
            "result": None,
            "error": None
        }
        
        # Start background processing
        thread = threading.Thread(
            target=process_audio_background,
            args=(job_id, temp_path, audio.filename)
        )
        thread.daemon = True
        thread.start()
        
        logger.info(f"Started job {job_id} for {audio.filename} ({len(content)} bytes)")
        
        return JSONResponse(content={
            "success": True,
            "job_id": job_id,
            "status": "queued",
            "message": "Audio file uploaded successfully and queued for processing",
            "file_info": {
                "filename": audio.filename,
                "size_bytes": len(content),
                "estimated_processing_time": "2-5 minutes"
            }
        })
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to start transcription job: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process upload: {str(e)}")

@app.get("/status/{job_id}")
async def get_job_status(job_id: str):
    """
    Get the status of a transcription job
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    elapsed_time = time.time() - job["created_at"]
    
    response = {
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "elapsed_seconds": round(elapsed_time, 1),
        "file_info": {
            "filename": job["filename"],
            "size_bytes": job.get("file_size", 0)
        }
    }
    
    if job["status"] == "completed":
        response["result"] = job["result"]
    elif job["status"] == "failed":
        response["error"] = job["error"]
        response["debug_help"] = "Check that audio file is valid and at least 2 seconds long"
    
    return JSONResponse(content=response)

@app.get("/jobs")
async def list_jobs():
    """
    List all jobs (for debugging and monitoring)
    """
    job_list = []
    for job_id, job in jobs.items():
        job_summary = {
            "job_id": job_id,
            "filename": job["filename"],
            "status": job["status"],
            "created_at": job["created_at"],
            "elapsed_seconds": round(time.time() - job["created_at"], 1)
        }
        
        if job.get("completed_at"):
            job_summary["completed_at"] = job["completed_at"]
            job_summary["total_processing_time"] = round(job["completed_at"] - job["created_at"], 1)
        
        job_list.append(job_summary)
    
    # Sort by creation time (newest first)
    job_list.sort(key=lambda x: x["created_at"], reverse=True)
    
    return JSONResponse(content={
        "total_jobs": len(jobs),
        "jobs": job_list[:20]  # Return last 20 jobs
    })

@app.get("/health")
async def health_check():
    """
    Comprehensive health check
    """
    active_jobs = len([j for j in jobs.values() if j["status"] in ["queued", "validating", "transcribing", "analyzing"]])
    completed_jobs = len([j for j in jobs.values() if j["status"] == "completed"])
    failed_jobs = len([j for j in jobs.values() if j["status"] == "failed"])
    
    return {
        'status': 'healthy',
        'whisper_model': loaded_model_name,
        'features': [
            'audio_validation',
            'format_conversion', 
            'chunked_transcription',
            'gemma_analysis',
            'robust_error_handling',
            'model_fallback_system'
        ],
        'job_stats': {
            'active': active_jobs,
            'completed': completed_jobs,
            'failed': failed_jobs,
            'total': len(jobs)
        },
        'version': '1.0.0'
    }

@app.get("/")
async def root():
    """
    API information and usage guide
    """
    return {
        'message': 'Bulletproof Whisper API - Production Ready',
        'version': '1.0.0',
        'description': 'Robust audio transcription with validation, chunking, and analysis',
        'whisper_model_loaded': loaded_model_name,
        'usage': {
            'upload': 'POST /transcribe (with audio file)',
            'check_status': 'GET /status/{job_id}',
            'list_jobs': 'GET /jobs',
            'health': 'GET /health'
        },
        'features': [
            'Comprehensive audio validation',
            'Automatic format conversion',
            'Chunked processing for long files',
            'Multiple transcription fallbacks',
            'Integrated Gemma analysis',
            'Robust error handling and recovery',
            'Automatic model fallback system'
        ],
        'supported_formats': ['mp3', 'wav', 'm4a', 'flac', 'ogg'],
        'limits': {
            'min_duration': '2 seconds',
            'max_duration': '2 hours',
            'min_file_size': '10KB',
            'max_file_size': '500MB'
        }
    }

if __name__ == '__main__':
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=5000,
        reload=True,
        log_level="info"
    )