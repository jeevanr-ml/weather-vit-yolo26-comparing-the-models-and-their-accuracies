"""Chat with the "Machine Learning with Python" book: search finds the pages, Qwen3.5-2B (llama.cpp) writes the answer.

    python rag/mlbook.py index                      # once: read the PDF and build the search index
    python rag/mlbook.py find "How do I scale a feature?"   # no LLM, no download: shows the book's own words
    python rag/mlbook.py ask "How do I split data into train and test sets?"
    python rag/mlbook.py chat                       # keep asking; empty line quits

All offline and on the CPU. Reuses the search code in build_index.py and engine.py.
"""
import atexit
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_index  # noqa: E402
import engine  # noqa: E402

BOOK = Path(os.environ.get("BOOK_PDF") or Path.home() / "Desktop" / "Machine Learning with Python.pdf")
LLAMA_URL = os.environ.get("LLAMA_URL")   # set in Docker, where the model server is its own container
INDEX = HERE / "index_mlbook"
SERVER = HERE / "llama" / "llama-server.exe"
MODEL = HERE / "models" / "qwen3.5-2b-gguf" / "model.gguf"
build_index.SOURCES = [("Machine Learning with Python", BOOK)]
build_index.INDEX_DIR = engine.INDEX_DIR = INDEX

SYSTEM = ("You are a study assistant. Answer using only the book passages given. Explain in simple words and keep "
          "code exactly as the book writes it. Cite pages like (p. 12). If the passages do not contain the answer, "
          "say that the book passages do not cover it. Keep the answer under 120 words, with at most one code example.")


class Assistant:
    """Starts llama.cpp's server on this computer only, and stops it when the program ends."""

    def __init__(self):
        if not LLAMA_URL:
            for f in (SERVER, MODEL):
                if not f.is_file():
                    raise SystemExit(f"Missing: {f}")
        print("Loading search and model...")
        self.finder = engine.PassageFinder()
        self.server = None
        if LLAMA_URL:
            self.url = LLAMA_URL
        else:
            self._start_server()
        self._wait_until_ready()

    def _start_server(self):
        with socket.socket() as sock:            # pick a free port
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.server = subprocess.Popen([str(SERVER), "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port),
                                        "-c", "4096", "--jinja"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(self.server.terminate)

    def _wait_until_ready(self):
        for _ in range(240):
            if self.server and self.server.poll() is not None:
                raise SystemExit("llama-server stopped while loading (often: not enough free memory).")
            try:
                urllib.request.urlopen(self.url + "/health", timeout=2)
                return
            except OSError:
                time.sleep(0.5)
        raise SystemExit("The model server did not become ready in 2 minutes.")

    def ask(self, question):
        passages = [p for p in self.finder.find(question, n=3) if p["match"]]
        if not passages:
            print("I could not find this in the book.")
            return
        context = "\n\n".join(f"[p. {p['page']}] {p['text']}" for p in passages)
        body = {"messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": f"Book passages:\n{context}\n\nQuestion: {question}"}],
                "max_tokens": 500, "temperature": 0, "repeat_penalty": 1.1, "stream": True,
                "chat_template_kwargs": {"enable_thinking": False}}
        request = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            for line in response:                # words arrive one by one
                if line.startswith(b"data: ") and b"[DONE]" not in line:
                    delta = json.loads(line[6:])["choices"][0]["delta"]
                    print(delta.get("content") or "", end="", flush=True)
        print("\nPages used:", ", ".join(str(p["page"]) for p in passages))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    mode = sys.argv[1] if len(sys.argv) > 1 else "chat"
    if mode == "index":
        build_index.main()
    elif mode == "find":
        for passage in engine.PassageFinder().find(" ".join(sys.argv[2:]), n=2):
            engine.show(passage)
    elif mode == "ask":
        Assistant().ask(" ".join(sys.argv[2:]))
    elif mode == "chat":
        bot = Assistant()
        while q := input("\nYou: ").strip():
            bot.ask(q)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
