import os
import sys
import io
import json
import socket
import asyncio
import logging
import uvicorn
import numpy as np
import pydub
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from generate_certs import create_self_signed_cert
from inference import predict_clone

# Ensure compatibility with Python 3.13 where audioop was removed
try:
    import audioop_lts
    sys.modules['audioop'] = audioop_lts
    sys.modules['pyaudioop'] = audioop_lts
except ImportError:
    pass

logger = logging.getLogger("voice_recorder.server")

app = FastAPI()

# Mount static directory for UI assets
app.mount("/static", StaticFiles(directory="static"), name="static")

# In-memory client registry: { client_id: {"ws": WebSocket, "name": str} }
active_peers = {}

# In-memory live clone detection sessions: { session_id: DetectionSession }
detection_sessions = {}


class DetectionSession:
    """Per-session in-memory audio buffer and exponential moving average score aggregator."""
    def __init__(self, session_id: str, ema_alpha: float = 0.3, window_ms: int = 4000, target_sr: int = 16000):
        self.session_id = session_id
        self.ema_alpha = ema_alpha
        self.window_ms = window_ms
        self.target_sr = target_sr
        self.buffer = bytearray()
        self.chunks_received = 0
        self.chunks_seen = 0
        self.ema_real = None
        self.ema_ai = None


def process_audio_window(session: DetectionSession) -> tuple[float, float, int] | None:
    """
    Decodes in-memory WebM audio and runs prediction on the rolling 4-second window.
    Updates the session's exponential moving average aggregator.
    """
    try:
        if len(session.buffer) == 0:
            return None

        if session.chunks_received <= 1:
            logger.info(f"[debug] first bytes of buffer: {session.buffer[:32].hex()}")

        # Decode WebM/Opus stream directly from memory buffer
        seg = pydub.AudioSegment.from_file(io.BytesIO(session.buffer), format="webm")
        if len(seg) < session.window_ms:
            return None

        # Extract the last 4-second audio window and resample to target_sr mono
        window_seg = seg[-session.window_ms:].set_channels(1).set_frame_rate(session.target_sr)

        # Export the 4-second window to in-memory MP3 format
        mp3_buf = io.BytesIO()
        window_seg.export(mp3_buf, format="mp3")
        mp3_bytes = mp3_buf.getvalue()

        # Normalize PCM samples to [-1.0, 1.0]
        samples = np.array(window_seg.get_array_of_samples(), dtype=np.float32)
        max_amplitude = float(1 << (window_seg.sample_width * 8 - 1))
        if max_amplitude > 0:
            samples = samples / max_amplitude

        # Run inference through the classifier with MP3 bytes and samples
        p_real, p_ai = predict_clone(audio_data=samples, mp3_bytes=mp3_bytes, sample_rate=session.target_sr)

        # Update per-session Exponential Moving Average (EMA)
        if session.ema_real is None or session.ema_ai is None:
            session.ema_real = p_real
            session.ema_ai = p_ai
        else:
            session.ema_real = session.ema_alpha * p_real + (1.0 - session.ema_alpha) * session.ema_real
            session.ema_ai = session.ema_alpha * p_ai + (1.0 - session.ema_alpha) * session.ema_ai

        # Re-normalize EMA probabilities
        total = session.ema_real + session.ema_ai
        if total > 0:
            session.ema_real /= total
            session.ema_ai /= total

        session.chunks_seen += 1
        return session.ema_real, session.ema_ai, session.chunks_seen
    except Exception as e:
        logger.exception(f"[!] process_audio_window failed: {e}")
        return None


def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip


@app.get("/")
async def get_index():
    return FileResponse("static/index.html")


async def broadcast_peer_list():
    peer_list = [{"id": pid, "name": info["name"]} for pid, info in active_peers.items()]
    payload = json.dumps({"type": "peer_list", "peers": peer_list})
    for info in active_peers.values():
        try:
            await info["ws"].send_text(payload)
        except Exception:
            pass


# ------------------------------------------------------------------------------
# Existing Peer-to-Peer Signaling WebSocket (Unchanged)
# ------------------------------------------------------------------------------
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = None
    try:
        while True:
            raw_data = await websocket.receive_text()
            msg = json.loads(raw_data)
            msg_type = msg.get("type")

            if msg_type == "register":
                client_id = msg.get("id")
                active_peers[client_id] = {
                    "ws": websocket,
                    "name": msg.get("name", "Unknown Device")
                }
                await broadcast_peer_list()

            elif msg_type in ["call_request", "call_accepted", "call_rejected", "offer", "answer", "candidate", "hangup"]:
                target_id = msg.get("target")
                if target_id and target_id in active_peers:
                    # Forward signaling message to recipient
                    await active_peers[target_id]["ws"].send_text(raw_data)

    except WebSocketDisconnect:
        if client_id and client_id in active_peers:
            del active_peers[client_id]
            await broadcast_peer_list()
    except Exception as e:
        print(f"[!] WebSocket Error: {e}")
        if client_id and client_id in active_peers:
            del active_peers[client_id]
            await broadcast_peer_list()


# ------------------------------------------------------------------------------
# Dedicated Live Audio Ingestion WebSocket for Clone Detection
# ------------------------------------------------------------------------------
@app.websocket("/ws/audio/{session_id}")
async def audio_websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()
    session = DetectionSession(session_id=session_id)
    detection_sessions[session_id] = session
    try:
        while True:
            chunk = await websocket.receive_bytes()
            if not chunk:
                continue

            session.buffer.extend(chunk)
            session.chunks_received += 1

            # Process audio window and run inference off the main async loop
            result = await asyncio.to_thread(process_audio_window, session)
            if result is not None:
                real_pct, ai_pct, chunks_seen = result
                payload = {
                    "type": "clone_score",
                    "session_id": session_id,
                    "real_pct": round(real_pct * 100.0, 1),
                    "ai_pct": round(ai_pct * 100.0, 1),
                    "chunks_seen": chunks_seen
                }
                await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[!] Audio WebSocket Error for session {session_id}: {e}")
    finally:
        # Tear down per-session buffer and aggregator state on disconnect
        if session_id in detection_sessions:
            del detection_sessions[session_id]


if __name__ == "__main__":
    cert_file, key_file = create_self_signed_cert()
    local_ip = get_local_ip()
    print("\n" + "="*60)
    print(f"🚀 VOICE RECORDER LAB RUNNING")
    print(f"👉 Open on this PC: https://localhost:8000")
    print(f"👉 Open on second PC (Same Wi-Fi): https://{local_ip}:8000")
    print("="*60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, ssl_keyfile=key_file, ssl_certfile=cert_file)