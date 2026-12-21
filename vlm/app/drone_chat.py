"""Desktop chat app: load a drone image, ask questions about it. Everything runs on this computer.

    python vlm/app/drone_chat.py                      # looks for a "model" folder next to the program
    python vlm/app/drone_chat.py --model path\\to\\model
    python vlm/app/drone_chat.py --selftest img.jpg "How many cars are in the image?"   # no window, for testing
"""
import argparse
import sys
import threading
from pathlib import Path

HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # vlm/ for train_vlm when run from source

QUICK = ["How many cars are in the image?", "How many pedestrians are in the image?",
         "How many vehicles are in the image?", "What is the most common object in the image?",
         "Describe the objects in this drone image."]


def find_model(arg):
    exe_dir = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    for c in [arg, exe_dir / "model", HERE / "model", Path.cwd() / "model"]:
        if c and (Path(c) / "config.json").exists():
            return Path(c)
    return None


class Engine:
    """Loads the model once and answers questions (CPU is fine, just slower than a GPU)."""

    def __init__(self, model_dir, longest_edge):
        from PIL import Image  # noqa: F401  (fail early if missing)
        import train_vlm
        self.tv = train_vlm
        self.proc, self.model = train_vlm.load(str(model_dir), None, longest_edge)
        self.model.eval()

    def ask(self, image_path, question):
        from PIL import Image
        return self.tv.answer(self.proc, self.model, Image.open(image_path).convert("RGB"), question)


def run_gui(model_dir, longest_edge):
    import customtkinter as ctk
    from PIL import Image
    from tkinter import filedialog, messagebox

    ctk.set_appearance_mode("dark")
    app = ctk.CTk()
    app.title("Drone image assistant")
    scale = ctk.ScalingTracker.get_window_scaling(app)   # Windows display scaling (125%, 150%...)
    w = int(min(1100, app.winfo_screenwidth() * 0.85 / scale))
    h = int(min(720, app.winfo_screenheight() * 0.80 / scale))
    app.geometry(f"{w}x{h}")
    app.minsize(700, 480)
    app.grid_columnconfigure(1, weight=1)
    app.grid_rowconfigure(0, weight=1)

    state = {"engine": None, "image": None, "busy": False}

    # left: image
    left = ctk.CTkFrame(app, width=340)
    left.grid(row=0, column=0, sticky="ns", padx=10, pady=10)
    preview = ctk.CTkLabel(left, text="No image yet.\nClick \"Open image\".", width=320, height=260)
    preview.pack(padx=10, pady=10)
    status = ctk.CTkLabel(left, text="Loading model...", wraplength=310, justify="left")
    status.pack(padx=10, pady=4, anchor="w")

    # right: chat
    right = ctk.CTkFrame(app)
    right.grid(row=0, column=1, sticky="nsew", padx=(0, 10), pady=10)
    right.grid_columnconfigure(0, weight=1)
    right.grid_rowconfigure(0, weight=1)
    chat = ctk.CTkTextbox(right, wrap="word", state="disabled")
    chat.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
    row = ctk.CTkFrame(right, fg_color="transparent")
    row.grid(row=1, column=0, sticky="ew", padx=10, pady=10)
    row.grid_columnconfigure(0, weight=1)
    entry = ctk.CTkEntry(row, placeholder_text="Ask something about the image...")
    entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
    send = ctk.CTkButton(row, text="Ask", width=80, state="disabled")
    send.grid(row=0, column=1)

    def say(who, text):
        chat.configure(state="normal")
        chat.insert("end", f"{who}: {text}\n\n")
        chat.configure(state="disabled")
        chat.see("end")

    def set_ready():
        ok = state["engine"] is not None and not state["busy"]
        send.configure(state="normal" if ok else "disabled")

    def open_image():
        p = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not p:
            return
        state["image"] = p
        im = Image.open(p).convert("RGB")
        im.thumbnail((320, 260))
        ci = ctk.CTkImage(light_image=im, dark_image=im, size=im.size)
        preview.configure(image=ci, text="")
        preview.image = ci
        say("System", f"Loaded {Path(p).name}. Ask a question.")

    def ask(q=None):
        q = (q or entry.get()).strip()
        if not q or state["busy"]:
            return
        if not state["image"]:
            messagebox.showinfo("No image", "Open an image first.")
            return
        entry.delete(0, "end")
        say("You", q)
        state["busy"] = True
        set_ready()
        status.configure(text="Thinking... (on a CPU this can take a minute)")

        def work():
            try:
                a = state["engine"].ask(state["image"], q)
            except Exception as e:  # show the problem instead of dying silently
                a = f"Error: {e}"
            app.after(0, lambda: done(a))

        threading.Thread(target=work, daemon=True).start()

    def done(a):
        say("Assistant", a)
        state["busy"] = False
        status.configure(text="Ready.")
        set_ready()

    ctk.CTkButton(left, text="Open image", command=open_image).pack(padx=10, pady=10, fill="x")
    ctk.CTkLabel(left, text="Quick questions").pack(padx=10, pady=(8, 2), anchor="w")
    for q in QUICK:
        ctk.CTkButton(left, text=q, height=28, fg_color="#3b3b3b", command=lambda q=q: ask(q)).pack(padx=10, pady=2, fill="x")
    send.configure(command=ask)
    entry.bind("<Return>", lambda e: ask())

    def load_model():
        try:
            state["engine"] = Engine(model_dir, longest_edge)
            msg = "Ready."
        except Exception as e:
            msg = f"Could not load the model: {e}"
        app.after(0, lambda: (status.configure(text=msg), set_ready()))

    threading.Thread(target=load_model, daemon=True).start()
    app.mainloop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--longest-edge", type=int, default=1536)
    ap.add_argument("--selftest", nargs=2, metavar=("IMAGE", "QUESTION"))
    a = ap.parse_args()
    model_dir = find_model(a.model)
    if a.selftest:
        if not model_dir:
            raise SystemExit("model folder not found")
        print(Engine(model_dir, a.longest_edge).ask(*a.selftest))
        return
    if not model_dir:
        import tkinter
        from tkinter import messagebox
        tkinter.Tk().withdraw()
        messagebox.showerror("Model missing", "Put the 'model' folder next to this program, or start it with --model <folder>.")
        raise SystemExit(1)
    run_gui(model_dir, a.longest_edge)


if __name__ == "__main__":
    main()
