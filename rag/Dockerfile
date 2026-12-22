# The chatbot program. The model server is a separate container (see compose.yaml).
FROM python:3.12-slim
WORKDIR /app
# CPU-only torch: the default Linux package includes several GB of GPU libraries
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir sentence-transformers scikit-learn numpy pymupdf
COPY mlbook.py engine.py build_index.py ./
CMD ["python", "mlbook.py", "chat"]
