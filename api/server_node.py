import logging
import asyncio
import multiprocessing
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaStreamTrack
from av import VideoFrame
import numpy as np
import uvicorn
from config.config import Config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------
# Global queues (injected via run_server_node before app starts)
# ---------------------------------------------------------------
_command_queue: multiprocessing.Queue | None = None
_telemetry_queue: multiprocessing.Queue | None = None
_frame_queue: multiprocessing.Queue | None = None
pcs: set[RTCPeerConnection] = set()


# ---------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------
class CommandModel(BaseModel):
    action: str
    altitude: float | None = None


class OfferModel(BaseModel):
    sdp: str
    type: str


# ---------------------------------------------------------------
# Custom WebRTC Video Track
# Reads frames from VisionNode via multiprocessing.Queue
# and streams them via WebRTC (aiortc 2.x compatible)
# ---------------------------------------------------------------
class VideoQueueTrack(MediaStreamTrack):
    """
    A video stream track that reads numpy frames from a multiprocessing
    Queue (produced by VisionNode) and feeds them into the WebRTC pipeline.

    Compatible with aiortc >= 2.0.0 and av >= 12.0.0 (Python 3.13 safe).
    """
    kind = "video"

    def __init__(self, frame_queue: multiprocessing.Queue):
        super().__init__()
        self._frame_queue = frame_queue
        self._timestamp = 0

    async def recv(self) -> VideoFrame:
        # Wait for a frame from the Vision process without blocking event loop
        frame_array: np.ndarray | None = None
        while frame_array is None:
            if not self._frame_queue.empty():
                frame_array = self._frame_queue.get_nowait()
            else:
                await asyncio.sleep(1.0 / Config.FPS)

        # Build an av.VideoFrame from OpenCV BGR numpy array
        video_frame = VideoFrame.from_ndarray(frame_array, format="bgr24")

        # aiortc 2.x: pts / time_base must be set manually
        self._timestamp += int(90000 / Config.FPS)  # 90kHz clock
        video_frame.pts = self._timestamp
        video_frame.time_base = "1/90000"
        return video_frame


# ---------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("API Server started")
    yield
    # Shutdown: close all peer connections gracefully
    logger.info("Closing all WebRTC peer connections...")
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()


app = FastAPI(
    title="VTOL Autonomous Backend",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------
# REST Endpoints
# ---------------------------------------------------------------
@app.get("/api/status")
async def get_status():
    return {"status": "online", "pcs_active": len(pcs)}


@app.post("/api/command")
async def send_command(cmd: CommandModel):
    if _command_queue is None:
        return JSONResponse({"status": "error", "detail": "Command queue not ready"}, status_code=503)
    if _command_queue.full():
        return JSONResponse({"status": "error", "detail": "Command queue is full"}, status_code=429)
    _command_queue.put(cmd.model_dump())  # .model_dump() replaces .dict() in pydantic v2
    return {"status": "accepted", "command": cmd.action}


# ---------------------------------------------------------------
# WebSocket Endpoint: Telemetry
# ---------------------------------------------------------------
@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    await websocket.accept()
    logger.info(f"Telemetry WebSocket connected: {websocket.client}")
    try:
        while True:
            if _telemetry_queue and not _telemetry_queue.empty():
                data = _telemetry_queue.get_nowait()
                await websocket.send_json(data)
            await asyncio.sleep(0.1)  # 10Hz broadcast
    except WebSocketDisconnect:
        logger.info(f"Telemetry WebSocket disconnected: {websocket.client}")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")


# ---------------------------------------------------------------
# WebRTC Endpoint: Video Offer/Answer
# ---------------------------------------------------------------
@app.post("/webrtc/offer")
async def webrtc_offer(offer: OfferModel):
    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info(f"WebRTC connection state: {pc.connectionState}")
        if pc.connectionState in ("failed", "closed"):
            await pc.close()
            pcs.discard(pc)

    # Attach live video track from Vision process
    if _frame_queue is not None:
        pc.addTrack(VideoQueueTrack(_frame_queue))

    remote_desc = RTCSessionDescription(sdp=offer.sdp, type=offer.type)
    await pc.setRemoteDescription(remote_desc)

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return JSONResponse({
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type
    })


# ---------------------------------------------------------------
# Process Entry Point
# ---------------------------------------------------------------
def run_server_node(
    command_queue: multiprocessing.Queue,
    telemetry_queue: multiprocessing.Queue,
    frame_queue: multiprocessing.Queue
):
    global _command_queue, _telemetry_queue, _frame_queue
    _command_queue = command_queue
    _telemetry_queue = telemetry_queue
    _frame_queue = frame_queue

    logger.info(f"Starting API Server on {Config.API_HOST}:{Config.API_PORT}")
    uvicorn.run(
        app,
        host=Config.API_HOST,
        port=Config.API_PORT,
        log_level="info",
        # Required for multiprocessing: uvicorn must not reload itself
        reload=False,
    )
