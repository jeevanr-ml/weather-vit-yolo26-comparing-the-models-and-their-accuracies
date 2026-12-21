# VisDrone vision-language model

Ask a question about a drone photo, get a text answer ("How many cars are in the image?" -> "37").

**How it works**
- A *vision-language model* (VLM) is an image encoder glued to a small language model. We start from the pretrained
  SmolVLM-500M, which already understands images and English, and teach it VisDrone with LoRA (training ~1.7% of the weights).
- `make_qa.py` writes the training questions automatically from VisDrone's box labels (counts, yes/no, most common
  object, left/right/top/bottom counts, a one-line description). No hand labelling.
- `train_vlm.py` trains (`train`), scores per question type (`eval`) and answers one question (`ask`).
- `visdrone_vlm_colab.ipynb` runs all of it on a free Colab GPU. Push this folder to GitHub first: the notebook clones the repo.

**Known limits**: counts of tiny, crowded objects are hard; judge progress by the mean absolute count error from `eval`,
not only exact match. Raising `--longest-edge` and training on more images are the first levers.

## Desktop app (Windows)
After training: `python vlm/train_vlm.py merge --out <ckpt> --merged model` writes one self-contained model folder.
- Run from source: `pip install customtkinter` then `python vlm/app/drone_chat.py --model model`
- Build a shareable app: `powershell -ExecutionPolicy Bypass -File vlm\app\build_exe.ps1 -Model model`
  (zip `dist\DroneAsk`). It runs on the CPU, so each answer takes seconds to a minute. Expect a ~1.5 GB folder.
