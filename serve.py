import ipaddress
import platform
import queue
import re
import sys
import threading
import tomllib
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

here = Path(__file__).parent
settings = tomllib.loads((here / "settings.toml").read_text())
apple = platform.system() == "Darwin" and platform.machine() == "arm64"
if apple:
    import mlx_backend as backend
else:
    import torch
    if not torch.cuda.is_available():
        sys.exit("hikari-voice needs an apple silicon mac or an nvidia/amd gpu")
    import torch_backend as backend
model_name = settings.get("model", "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit" if apple else "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
temperature = settings.get("temperature", 0.7)
steps = settings.get("steps", 20)
is_omnivoice = "omnivoice" in model_name.lower()
lock = threading.Lock()
tailscale_net = ipaddress.ip_network("100.64.0.0/10")
app = FastAPI()


def keep_warm():
    while not threading.Event().wait(120):
        if lock.acquire(blocking=False):
            try:
                list(backend.speak(voice, "Hi.", None, temperature, None))
            finally:
                lock.release()


def prepare(text):
    text = re.sub(r"^\s*nya+\b[,~]?", "N'yah!", text, flags=re.IGNORECASE)
    text = re.sub(r"\bnya+\b", "N'yah", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(y)us\b", r"\1ess", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(h)yah+\b", r"\1i-yah", text, flags=re.IGNORECASE)
    if is_omnivoice:
        stutter = r"\b(?=[a-z]-(?:wait|hey|don['’]t|stop|but)\b)([a-z])-\1"
        return re.sub(stutter, r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(w)-wait\b", r"\1a-wait", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(h)-hey\b", r"\1e-hey", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(d)-don['’]t\b", r"\1uh, don't", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(s)-stop\b", r"\1ss-stop", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(b)-but\b", r"\1uh, but", text, flags=re.IGNORECASE)
    if text.rstrip().endswith("?"):
        return text + " ^."
    return text


class SpeechRequest(BaseModel):
    input: str
    seed: int | None = None
    emotion: str | None = None


def synthesize(text: str, seed: int | None, emotion: str | None, chunks: queue.Queue, stop: threading.Event):
    try:
        with lock:
            for audio in backend.speak(voice, text, seed, temperature, emotion):
                if stop.is_set():
                    break
                chunks.put((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    finally:
        chunks.put(None)


async def stream(chunks: queue.Queue, stop: threading.Event):
    try:
        while (chunk := await run_in_threadpool(chunks.get)) is not None:
            yield chunk
    finally:
        stop.set()


@app.post("/v1/audio/speech")
async def speech(request: SpeechRequest, raw: Request):
    host = raw.client.host if raw.client else ""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        raise HTTPException(403, "local network only")
    if raw.headers.get("cf-connecting-ip") or not (addr.is_loopback or addr.is_private or addr in tailscale_net):
        raise HTTPException(403, "local network only")
    if request.emotion is not None and request.emotion not in backend.emotions:
        raise HTTPException(400, f"emotion {request.emotion!r} isn't one of {backend.emotions}")
    chunks = queue.Queue()
    stop = threading.Event()
    threading.Thread(target=synthesize, args=(prepare(request.input), request.seed, request.emotion, chunks, stop), daemon=True).start()
    return StreamingResponse(stream(chunks, stop), media_type="audio/pcm")


if __name__ == "__main__":
    if apple:
        voice = backend.load(model_name, here / settings["voice"], settings["transcript"], temperature, steps)
    else:
        voice = backend.load(model_name, here / settings["voice"], settings["transcript"], temperature)
    threading.Thread(target=keep_warm, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=8001)
