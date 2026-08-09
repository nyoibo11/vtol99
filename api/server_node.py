import json
import logging
import asyncio
import multiprocessing
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame
import uvicorn
from config.config import Config

logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global queues (injected in run_server_node)
_command_queue = None
_telemetry_queue = None
_frame_queue = None
pcs = set()

class CommandModel(BaseModel):
    action: str
    altitude: float = None

class OfferModel(BaseModel):
    sdp: str
    type: str

class VideoQueueTrack(VideoStreamTrack):
    """
    A video stream track that reads frames from a multiprocessing queue
    and feeds them to WebRTC.
    """
    def __init__(self, frame_queue):
        super().__init__()
        self.frame_queue = frame_queue

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        
        # Read from queue without blocking the asyncio event loop
        # We loop until a frame is available, yielding to loop
        frame = None
        while frame is None:
            if not self.frame_queue.empty():
                frame = self.frame_queue.get_nowait()
            else:
                await asyncio.sleep(0.01)

        # Convert numpy array (BGR from OpenCV) to av.VideoFrame
        video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame

@app.post("/api/command")
async def send_command(cmd: CommandModel):
    if _command_queue:
        _command_queue.put(cmd.dict())
        return {"status": "Command accepted"}
    return {"status": "Error: Command queue not initialized"}

@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            # Poll the queue for new telemetry
            if _telemetry_queue and not _telemetry_queue.empty():
                data = _telemetry_queue.get_nowait()
                await websocket.send_json(data)
            await asyncio.sleep(0.1) # Send at 10Hz
    except WebSocketDisconnect:
        logger.info("Client disconnected from telemetry websocket")

@app.post("/webrtc/offer")
async def webrtc_offer(offer: OfferModel):
    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("iceconnectionstatechange")
    async def on_iceconnectionstatechange():
        logger.info(f"ICE connection state is {pc.iceConnectionState}")
        if pc.iceConnectionState == "failed" or pc.iceConnectionState == "closed":
            pcs.discard(pc)

    # Add the video track reading from the Vision process queue
    pc.addTrack(VideoQueueTrack(_frame_queue))

    obj = RTCSessionDescription(sdp=offer.sdp, type=offer.type)
    await pc.setRemoteDescription(obj)

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return JSONResponse({
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type
    })

def run_server_node(command_queue, telemetry_queue, frame_queue):
    global _command_queue, _telemetry_queue, _frame_queue
    _command_queue = command_queue
    _telemetry_queue = telemetry_queue
    _frame_queue = frame_queue
    
    logger.info(f"Starting API Server on {Config.API_HOST}:{Config.API_PORT}")
    uvicorn.run(app, host=Config.API_HOST, port=Config.API_PORT, log_level="info")
