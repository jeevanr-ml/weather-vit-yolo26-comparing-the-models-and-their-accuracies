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
