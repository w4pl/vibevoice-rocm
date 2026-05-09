#!/usr/bin/env python3
"""
vibevoice HTTP server — wraps the C API via ctypes.
Models are loaded once at startup and kept warm for all requests.

POST /tts   {"text":"...", "voice":"carter|emma", "steps":20, "cfg":1.3,
             "max_frames":200, "seed":0}  → audio/wav
POST /asr   multipart: audio=<wav file>  → application/json
GET  /health                             → {"status":"ok","version":"..."}
"""

import ctypes, json, logging, os, tempfile, threading
from flask import Flask, Response, request, jsonify

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── C library ─────────────────────────────────────────────────────────────────

lib = ctypes.CDLL("/usr/local/lib/libvibevoice.so")

lib.vv_capi_load.argtypes    = [ctypes.c_char_p, ctypes.c_char_p,
                                 ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
lib.vv_capi_load.restype     = ctypes.c_int

lib.vv_capi_tts.argtypes     = [ctypes.c_char_p, ctypes.c_char_p,
                                 ctypes.POINTER(ctypes.c_char_p), ctypes.c_int,
                                 ctypes.c_char_p,
                                 ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_uint32]
lib.vv_capi_tts.restype      = ctypes.c_int

lib.vv_capi_asr.argtypes     = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
lib.vv_capi_asr.restype      = ctypes.c_int

lib.vv_capi_version.argtypes = []
lib.vv_capi_version.restype  = ctypes.c_char_p

# ── Model config ──────────────────────────────────────────────────────────────

MODELS = os.environ.get("MODELS_DIR", "/data/models")
VOICES = {
    "carter": os.path.join(MODELS, "voice-en-Carter_man.gguf"),
    "emma":   os.path.join(MODELS, "voice-en-Emma.gguf"),
}

def _enc(s): return s.encode() if s else None

log.info("Loading models from %s …", MODELS)
rc = lib.vv_capi_load(
    _enc(os.path.join(MODELS, "vibevoice-realtime-0.5B-q8_0.gguf")),
    _enc(os.path.join(MODELS, "vibevoice-asr-q8_0.gguf")),
    _enc(os.path.join(MODELS, "tokenizer.gguf")),
    _enc(VOICES["carter"]),
    0,
)
if rc != 0:
    raise RuntimeError(f"vv_capi_load failed with code {rc}")
log.info("Models loaded — %s", lib.vv_capi_version().decode())

# The C API uses a single global engine; serialize concurrent calls.
_lock = threading.Lock()

# ── Flask app ─────────────────────────────────────────────────────────────────

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "version": lib.vv_capi_version().decode()})


@app.post("/tts")
def tts():
    body       = request.get_json(force=True, silent=True) or {}
    text       = body.get("text", "").strip()
    voice_name = body.get("voice", "carter").lower()
    steps      = int(body.get("steps", 20))
    cfg        = float(body.get("cfg", 1.3))
    max_frames = int(body.get("max_frames", 200))
    seed       = int(body.get("seed", 0))

    if not text:
        return jsonify({"error": "text is required"}), 400

    voice_path = VOICES.get(voice_name)
    if not voice_path:
        return jsonify({"error": f"unknown voice '{voice_name}', choose: {list(VOICES)}"}), 400

    fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        with _lock:
            rc = lib.vv_capi_tts(
                text.encode(), _enc(voice_path),
                None, 0,
                out_path.encode(),
                steps, cfg, max_frames, seed,
            )
        if rc != 0:
            return jsonify({"error": f"tts failed: {rc}"}), 500
        with open(out_path, "rb") as f:
            wav = f.read()
        return Response(wav, mimetype="audio/wav",
                        headers={"Content-Disposition": 'attachment; filename="speech.wav"'})
    finally:
        os.unlink(out_path)


@app.post("/asr")
def asr():
    if "audio" not in request.files:
        return jsonify({"error": "multipart field 'audio' is required"}), 400

    fd, in_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        request.files["audio"].save(in_path)
        max_tokens = int(request.form.get("max_tokens", 256))
        buf = ctypes.create_string_buffer(131072)  # 128 KB — plenty for long audio
        with _lock:
            rc = lib.vv_capi_asr(in_path.encode(), buf, len(buf), max_tokens)
        if rc < 0:
            return jsonify({"error": f"asr failed: {rc}"}), 500
        return Response(buf.value.decode(), mimetype="application/json")
    finally:
        os.unlink(in_path)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    log.info("Listening on :%d", port)
    app.run(host="0.0.0.0", port=port, threaded=True)
