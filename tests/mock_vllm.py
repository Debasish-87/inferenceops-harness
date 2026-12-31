"""Tiny fake vLLM server for tests. Latency depends on --max-num-seqs; it is NOT a model."""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--host")
p.add_argument("--port", type=int)
p.add_argument("--max-num-seqs", type=int, default=64)
args, _ = p.parse_known_args()

slots = threading.Semaphore(args.max_num_seqs)
waiting, lock = [0], threading.Lock()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorised(self):
        key = os.environ.get("MOCK_API_KEY")
        if key and self.path != "/health" and self.headers.get("Authorization") != f"Bearer {key}":
            self.send(401, {"error": "unauthorised"})
            return False
        return True

    def do_GET(self):
        if not self.authorised():
            return
        if self.path == "/metrics":
            text = (f'vllm:num_requests_waiting{{model_name="m"}} {waiting[0]}\n'
                    'vllm:num_requests_running{model_name="m"} 2\n'
                    'vllm:kv_cache_usage_perc{model_name="m"} 0.5\n'
                    'vllm:num_preemptions_total{model_name="m"} 0\n')
            return self.send(200, text.encode(), "text/plain")
        self.send(200, {"ok": True})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not self.authorised():
            return
        if os.environ.get("MOCK_FAIL_ALL") and self.path.endswith("completions"):
            return self.send(500, {"error": "boom"})
        if self.path == "/reset_prefix_cache":
            return self.send(200, {})
        if self.path == "/tokenize":
            return self.send(200, {"tokens": [ord(c) for c in body["prompt"]]})
        chat = "chat" in self.path
        prompt = body.get("prompt", "")
        if body.get("model") != args.model:
            return self.send(404, {"error": "no model"})
        if chat and not body.get("messages"):
            return self.send(400, {"error": "empty"})
        if isinstance(prompt, str) and len(prompt) > 4000:
            return self.send(400, {"error": "too long"})
        if body.get("prompt_logprobs"):
            lp = [None] + [{str(t): {"logprob": -0.5, "rank": 1}} for t in prompt[1:]]
            return self.send(200, {"choices": [{"text": "x", "prompt_logprobs": lp}]})
        if not body.get("stream"):
            q = str(body.get("messages"))
            answer = "42" if "17 + 25" in q else "Tokyo" if "Japan" in q else "Mars"
            return self.send(200, {"choices": [{"message": {"content": answer}}]})
        with lock:
            waiting[0] += 1
        with slots:
            with lock:
                waiting[0] -= 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                time.sleep(0.03)
                for _ in range(5):
                    c = {"delta": {"content": "a"}} if chat else {"text": "a"}
                    self.wfile.write(f"data: {json.dumps({'choices': [c]})}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.01)
                self.wfile.write(b'data: {"choices": [], "usage": {"completion_tokens": 5, "prompt_tokens": 7}}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256


Server((args.host, args.port), H).serve_forever()
