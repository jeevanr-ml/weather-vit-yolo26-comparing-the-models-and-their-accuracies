"""Image processing playground: pick an operation, move the slider, compare before and after.

    python imaging_lab/app.py
"""
from tkinter import filedialog

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

from ops import OPERATIONS

MAX_SIDE = 900   # larger photos are shrunk so the sliders stay responsive


def sample_image():
    """A generated picture with shapes, a gradient and text, so the app works without any file."""
    img = np.tile(np.linspace(40, 200, 640, dtype=np.uint8), (480, 1))
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    cv2.circle(img, (170, 180), 90, (220, 60, 60), -1)
    cv2.rectangle(img, (330, 90), (560, 260), (60, 160, 70), -1)
    cv2.fillPoly(img, [np.array([[320, 420], [430, 290], [540, 420]])], (50, 90, 220))
    cv2.putText(img, "Image Lab", (60, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    return img


def histogram_image(img, width=300, height=110):
    hist = np.bincount(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).ravel(), minlength=256).astype(float)
    top = np.percentile(hist, 99) or hist.max()   # one huge bar must not flatten all the others
    bars = np.minimum(hist / top, 1) * (height - 4)
    canvas = np.full((height, 256, 3), 35, np.uint8)
    for x, h in enumerate(bars):
        canvas[height - int(h):, x] = (120, 180, 255)
    return Image.fromarray(canvas).resize((width, height), Image.NEAREST)


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("Image processing playground")
        scale = ctk.ScalingTracker.get_window_scaling(self)
        self.geometry(f"{int(min(1200, self.winfo_screenwidth() * .9 / scale))}x"
                      f"{int(min(720, self.winfo_screenheight() * .8 / scale))}")
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.image = sample_image()
        self.result = self.image
        self.name = "Original"

        side = ctk.CTkScrollableFrame(self, width=220)
        side.grid(row=0, column=0, sticky="ns", padx=8, pady=8)
        ctk.CTkButton(side, text="Open image", command=self.open).pack(fill="x", pady=2)
        ctk.CTkButton(side, text="Save result", command=self.save).pack(fill="x", pady=(2, 10))
        for name in OPERATIONS:
            ctk.CTkButton(side, text=name, height=28, fg_color="#3b3b3b",
                          command=lambda n=name: self.choose(n)).pack(fill="x", pady=1)

        main = ctk.CTkFrame(self)
        main.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=8)
        main.grid_columnconfigure((0, 1), weight=1, uniform="half")
        main.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(main, text="Before").grid(row=0, column=0)
        self.after_title = ctk.CTkLabel(main, text="After")
        self.after_title.grid(row=0, column=1)
        self.views = [ctk.CTkLabel(main, text=""), ctk.CTkLabel(main, text="")]
        for i, view in enumerate(self.views):
            view.grid(row=1, column=i, sticky="nsew", padx=4)
        self.hists = [ctk.CTkLabel(main, text=""), ctk.CTkLabel(main, text="")]
        for i, h in enumerate(self.hists):
            h.grid(row=2, column=i, pady=4)
        self.value_label = ctk.CTkLabel(main, text="")
        self.value_label.grid(row=3, column=0, columnspan=2)
        self.slider = ctk.CTkSlider(main, command=lambda v: self.update_result())
        self.slider.grid(row=4, column=0, columnspan=2, sticky="ew", padx=20)
        self.explain = ctk.CTkLabel(main, text="", wraplength=700, justify="left")
        self.explain.grid(row=5, column=0, columnspan=2, padx=10, pady=8)
        self.bind("<Configure>", self.on_resize)
        self.pending = None
        self.after(200, lambda: self.choose("Original"))

    def choose(self, name):
        self.name = name
        _, rng, text = OPERATIONS[name]
        self.explain.configure(text=text)
        self.after_title.configure(text=f"After: {name}")
        if rng:
            self.slider.configure(state="normal", from_=rng[0], to=rng[1])
            self.slider.set(rng[2])
        else:
            self.slider.configure(state="disabled")
        self.update_result()

    def update_result(self):
        func, rng, _ = OPERATIONS[self.name]
        v = self.slider.get() if rng else 0
        self.value_label.configure(text=f"Strength: {v:.2f}" if rng else "No setting for this operation")
        self.result = func(self.image, v)
        self.redraw()

    def redraw(self):
        for view, hist, img in zip(self.views, self.hists, (self.image, self.result)):
            box = (max(200, view.winfo_width() - 8), max(150, view.winfo_height() - 8))
            scale = ctk.ScalingTracker.get_window_scaling(self)
            pil = Image.fromarray(img)
            k = min(box[0] / pil.width, box[1] / pil.height) / scale
            pic = ctk.CTkImage(pil, size=(max(1, int(pil.width * k)), max(1, int(pil.height * k))))
            view.configure(image=pic)
            h = ctk.CTkImage(histogram_image(img), size=(260, 80))
            hist.configure(image=h)

    def on_resize(self, event):
        if event.widget is self:   # redraw once, after the resizing stops
            if self.pending:
                self.after_cancel(self.pending)
            self.pending = self.after(200, self.redraw)

    def open(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")])
        if not path:
            return
        img = Image.open(path).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        self.image = np.array(img)
        self.update_result()

    def save(self):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            Image.fromarray(self.result).save(path)


if __name__ == "__main__":
    App().mainloop()
