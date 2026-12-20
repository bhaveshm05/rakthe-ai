import json
import requests
from flask import Flask, request, Response, send_from_directory

MODEL = "qwen2.5:3b"   # change to qwen2.5:1.5b if your Mac struggles
OLLAMA_URL = "http://localhost:11434/api/chat"

# This is what makes the assistant "yours": give it a name and personality
SYSTEM_PROMPT = (
    "You are Rakthe AI, a helpful, friendly assistant built by Bhavesh. "
    "Give clear, accurate, concise answers. If you are not sure about something, say so."
)

app = Flask(__name__)

@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/chat", methods=["POST"])
def chat():
    history = request.get_json().get("messages", [])
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    def stream():
        try:
            with requests.post(
                OLLAMA_URL,
                json={"model": MODEL, "messages": messages, "stream": True},
                stream=True,
                timeout=300,
            ) as r:
                for line in r.iter_lines():
                    if line:
                        piece = json.loads(line).get("message", {}).get("content", "")
                        if piece:
                            yield piece
        except requests.exceptions.ConnectionError:
            yield "Could not reach Ollama. Make sure the Ollama app is running."

    return Response(stream(), mimetype="text/plain")

if __name__ == "__main__":
    app.run(port=5001)