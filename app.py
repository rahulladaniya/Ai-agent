from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from llama_cpp import Llama
import uvicorn
import json
import time

# ==========================================
# LOAD MODEL
# ==========================================

MODEL_PATH = "/models/qwen.gguf"

print("Loading model...")

llm = Llama(
    model_path=MODEL_PATH,

    # GPU offloading
    n_gpu_layers=-1,

    # Context
    n_ctx=2048,

    # Performance
    n_batch=512,

    verbose=False
)

print("Model loaded!")

# ==========================================
# FASTAPI
# ==========================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# MEMORY
# ==========================================

chat_sessions = {}

SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are Qwen2.5-Coder, a fast and helpful AI coding assistant."
    )
}

# ==========================================
# WEBSOCKET
# ==========================================

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):

    await websocket.accept()

    print(f"Client connected: {session_id}")

    # Create memory for session
    if session_id not in chat_sessions:
        chat_sessions[session_id] = [SYSTEM_PROMPT]

    try:

        while True:

            # Receive user message
            user_input = await websocket.receive_text()

            messages = chat_sessions[session_id]

            messages.append({
                "role": "user",
                "content": user_input
            })

            start = time.time()

            # Stream generation
            stream = llm.create_chat_completion(
                messages=messages,

                stream=True,

                temperature=0.1,
                top_p=0.8,
                repeat_penalty=1.1,

                max_tokens=512
            )

            full_response = ""
            tokens = 0

            for chunk in stream:

                delta = chunk["choices"][0]["delta"]

                if "content" in delta:

                    text = delta["content"]

                    full_response += text

                    tokens += 1

                    # Send token immediately
                    await websocket.send_text(json.dumps({
                        "type": "token",
                        "content": text
                    }))

            end = time.time()

            # Save assistant response
            messages.append({
                "role": "assistant",
                "content": full_response
            })

            # Final stats
            await websocket.send_text(json.dumps({
                "type": "done",
                "tokens": tokens,
                "time": round(end - start, 2),
                "tps": round(tokens / (end - start), 2)
            }))

    except Exception as e:

        print(f"Disconnected: {session_id}")
        print(e)

# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/")
def root():
    return {
        "status": "running",
        "model": "Qwen2.5-Coder-3B"
    }

# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )