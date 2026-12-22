# Chat with a book, offline

Ask questions about a PDF. Search finds the relevant pages, a small language model (Qwen3.5-2B, run by
llama.cpp) writes a short answer from them and names the pages. Everything runs on the CPU of your own computer.

The book, its search index and the models are **not** in this repo. Use your own PDF.

## Setup (Windows)
1. `pip install torch sentence-transformers scikit-learn numpy pymupdf huggingface_hub`
2. `python rag/download_models.py` (the two search models)
3. Download the Windows CPU x64 zip from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)
   and unzip it into `rag/llama/`.
4. Download `Qwen_Qwen3.5-2B-Q4_K_M.gguf` (1.4 GB) from
   [bartowski/Qwen_Qwen3.5-2B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF)
   and save it as `rag/models/qwen3.5-2b-gguf/model.gguf`.
5. Put your PDF at `Desktop/Machine Learning with Python.pdf`, or change `BOOK` at the top of `rag/mlbook.py`.

## Use
```
python rag/mlbook.py index                               # once
python rag/mlbook.py chat                                # ask questions, empty line quits
python rag/mlbook.py find "What is cross-validation?"    # no language model: the book's own words
```
A small model can be wrong. Check important answers against the cited page.

## Run it in Docker instead
Needs Docker Desktop (running). It starts llama.cpp's server in one container and the chatbot in another.
Step 4 above (the model file) and step 2 (search models) are still needed, because the containers read `rag/models/`.
```
cd rag
docker compose run --rm app python mlbook.py index    # once
docker compose run --rm app                           # chat, empty line quits
docker compose down                                   # stop the model server
```
The book is read from `Desktop/Machine Learning with Python.pdf`; set `BOOK_FILE` to use another path.
The first run downloads about 3.7 GB of images (llama.cpp server 1.25 GB, chatbot 2.45 GB).
