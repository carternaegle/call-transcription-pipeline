# AI-Powered Sales Call Analysis Pipeline

**Automated call transcription and analysis system using locally-hosted AI models for complete data privacy.**

Built to save sales managers hours of manual call review while improving call quality and disposition accuracy.

## Overview

This system automatically processes sales calls from DialPad, transcribes them using Whisper AI, and analyzes them with a local LLM to provide actionable insights and automatic call disposition.

**Architecture Flow:**
```
DialPad sends webhook with recording URL → n8n receives it → Downloads audio file → 
Sends to FastAPI API via Cloudflare Tunnel → Whisper transcribes → Gemma analyzes → 
Structured results returned
```

## Key Features

### Privacy-First Design
- **100% Local Processing** - All AI models run locally, no external API calls
- **Self-Hosted Models** - Whisper (OpenAI) + Gemma3:4b (Google) via Ollama
- **Automatic Cleanup** - Temporary files deleted after processing
- **Secure Access** - Cloudflare tunnels for controlled external access

### Intelligent Processing
- **Model Fallback System** - Automatic fallback from Turbo → Base → Tiny models
- **Chunked Processing** - Handles calls up to 2 hours by splitting into segments
- **Multiple Retry Strategies** - 3 different transcription parameter sets for reliability
- **Audio Format Conversion** - Automatic conversion of any audio format to Whisper-compatible

### Production Features
- **Async Job Queue** - Non-blocking background processing
- **Real-time Status Updates** - Track processing progress via API
- **Comprehensive Error Handling** - Categorizes and recovers from various failure modes
- **Resource Management** - Automatic cleanup and memory optimization

## Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Workflow** | n8n | Receives DialPad webhooks, orchestrates pipeline |
| **API** | FastAPI + Python | High-performance async API server |
| **Transcription** | OpenAI Whisper (Turbo) | Speech-to-text with 95%+ accuracy |
| **Analysis** | Gemma3:4b via Ollama | Call scoring and disposition |
| **Audio Processing** | ffmpeg + librosa | Format conversion and validation |
| **Infrastructure** | Docker + Docker Compose | Consistent deployment |
| **External Access** | Cloudflare Tunnel | Secure webhook endpoint |

## Model Selection

### Whisper Turbo
After testing tiny, base, small, and turbo models:
- **Selected**: Turbo for optimal accuracy
- **Processing**: ~2-3 minutes for 15-minute call
- **Trade-off**: Slower but significantly better accuracy for business conversations

### Gemma3:4b
Chosen for:
- **Large context window** - Handles full transcriptions + detailed prompts
- **Multilingual support** - Processes English and Spanish calls
- **NLP capabilities** - Excellent for conversation analysis
- **Local hosting** - Complete data privacy

## Call Analysis Output

The system provides:

### Call Scoring
- Overall quality score (1-10)
- Sales effectiveness assessment
- Customer engagement level
- Key conversation highlights

### Automatic Disposition
- **Sold** - Successful conversion
- **Follow-up Required** - Interested prospect  
- **Not Interested** - No further action
- **Bad Lead** - Invalid prospect

### Actionable Insights
- Areas for improvement
- Recommended next steps
- Talk-to-listen ratio analysis

## Quick Start

### Prerequisites
```bash
# Install required tools
docker & docker-compose
ollama
cloudflared
```

### Setup

1. **Start the API server:**
```bash
docker-compose up -d
```

2. **Launch Ollama model:**
```bash
ollama run gemma3:4b
```

3. **Create Cloudflare tunnel:**
```bash
cloudflared tunnel --url http://localhost:5001
# Note: Returns public URL like https://random-words.trycloudflare.com
```

4. **Configure n8n webhook:**
- Set webhook URL to: `https://your-tunnel-url/transcribe`
- Configure DialPad to send recordings to n8n webhook

### Verify System

```bash
# Check API health
curl http://localhost:5001/health

# Test external access
curl https://your-tunnel-url/health
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/transcribe` | POST | Upload audio file, returns job_id |
| `/status/{job_id}` | GET | Check processing status and get results |
| `/jobs` | GET | List recent jobs (monitoring) |
| `/health` | GET | System health and statistics |

## Usage Example

```bash
# Upload call recording
curl -X POST "https://your-tunnel-url/transcribe" \
     -F "audio=@recording.mp3"

# Response: {"job_id": "abc-123", "status": "queued"}

# Check status
curl "https://your-tunnel-url/status/abc-123"

# When complete, response includes full transcription and analysis
```

## Performance

- **15-minute call**: ~2-3 minutes processing
- **30-minute call**: ~4-6 minutes processing  
- **Concurrent jobs**: Unlimited (queued processing)
- **Daily capacity**: 200+ calls
- **Uptime**: 95%+ with automatic error recovery

## Technical Highlights

### Robust Error Handling
- Automatic model fallback if primary model fails
- Multiple transcription parameter sets
- Audio format validation and conversion
- Categorized error handling (hardware vs recoverable)

### Scale Optimization
- Chunked processing for long files (>90 seconds)
- Progressive retry backoff (5s → 10s → 15s)
- Async background processing
- Automatic resource cleanup

### Monitoring & Debugging
```bash
# View logs
docker-compose logs -f whisper-v0

# Check system resources
docker stats

# List recent jobs
curl http://localhost:5001/jobs
```

## Business Impact

**Implemented for sales team to:**
- Automate transcription of 100+ calls per month
- Eliminate manual call review time (15+ hours/week saved)
- Improve call disposition accuracy
- Identify training opportunities
- Track sales effectiveness metrics

## Future Enhancements

- [ ] Speaker diarization (identify individual speakers)
- [ ] Real-time processing via WebSocket
- [ ] Database persistence for results
- [ ] Custom scoring criteria per team
- [ ] Sentiment analysis trends over time
- [ ] Integration with additional CRM platforms

## System Requirements

- **Memory**: 6-8GB during processing
- **Storage**: Minimal (temp files auto-deleted)
- **CPU**: 4+ cores recommended
- **GPU**: Optional (speeds up Whisper)

## Troubleshooting

```bash
# Verify Ollama is running
curl http://localhost:11434/api/tags

# Test local API
curl -F "audio=@test.mp3" http://localhost:5001/transcribe

# Restart services
docker-compose restart
```

---

**Built for sales operations efficiency and data privacy**