"""Classic image processing operations. Each takes an RGB uint8 image and one strength value, returns a new image."""
import cv2
import numpy as np


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _rgb(gray):
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _odd(v):
    return max(1, int(round(v))) | 1


def original(img, v):
    return img.copy()


def grayscale(img, v):
    return _rgb(_gray(img))


def negative(img, v):
    return 255 - img


def brightness(img, v):
    return np.clip(img.astype(np.int16) + int(v), 0, 255).astype(np.uint8)


def contrast(img, v):
    return np.clip((img.astype(np.float32) - 128) * v + 128, 0, 255).astype(np.uint8)


def gamma(img, v):
    table = (255 * (np.arange(256) / 255.0) ** v).astype(np.uint8)
    return table[img]


def equalize(img, v):
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    ycc[:, :, 0] = cv2.equalizeHist(ycc[:, :, 0])   # brightness only, so colours are kept
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def salt_pepper(img, v):
    r = np.random.default_rng(0).random(img.shape[:2])
    out = img.copy()
    out[r < v / 200] = 0
    out[r > 1 - v / 200] = 255
    return out


def mean_blur(img, v):
    return cv2.blur(img, (_odd(v), _odd(v)))


def gaussian_blur(img, v):
    return cv2.GaussianBlur(img, (_odd(v), _odd(v)), 0)


def median_blur(img, v):
    return cv2.medianBlur(img, _odd(v))


def sharpen(img, v):
    blur = cv2.GaussianBlur(img, (0, 0), 2)
    return cv2.addWeighted(img, 1 + v, blur, -v, 0)


def sobel(img, v):
    g = _gray(img)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return _rgb(np.clip(mag * v, 0, 255).astype(np.uint8))


def canny(img, v):
    return _rgb(cv2.Canny(_gray(img), v, v * 2))


def threshold(img, v):
    return _rgb(cv2.threshold(_gray(img), v, 255, cv2.THRESH_BINARY)[1])


def otsu(img, v):
    return _rgb(cv2.threshold(_gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])


def _morph(img, v, kind):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(v), _odd(v)))
    return _rgb(cv2.morphologyEx(_gray(otsu(img, 0)), kind, k))


def erode(img, v):
    return _morph(img, v, cv2.MORPH_ERODE)


def dilate(img, v):
    return _morph(img, v, cv2.MORPH_DILATE)


def spectrum(img, v):
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(_gray(img)))))
    return _rgb((255 * mag / max(mag.max(), 1e-9)).astype(np.uint8))


def low_pass(img, v):
    g = _gray(img)
    f = np.fft.fftshift(np.fft.fft2(g))
    h, w = g.shape
    y, x = np.ogrid[:h, :w]
    radius = v / 100 * min(h, w) / 2
    f *= np.exp(-((y - h // 2) ** 2 + (x - w // 2) ** 2) / (2 * radius ** 2))
    return _rgb(np.clip(np.real(np.fft.ifft2(np.fft.ifftshift(f))), 0, 255).astype(np.uint8))


# name: (function, slider (min, max, default) or None, plain-words explanation)
OPERATIONS = {
    "Original": (original, None, "The unchanged picture. A digital image is a grid of pixels, each with red, green and blue values from 0 to 255."),
    "Grayscale": (grayscale, None, "Mixes red, green and blue into one brightness value per pixel (green counts most, as our eyes are most sensitive to it)."),
    "Negative": (negative, None, "Each value becomes 255 minus itself. Useful for seeing detail in dark areas, as in X-ray films."),
    "Brightness": (brightness, (-150, 150, 40), "Adds the same number to every pixel. Values above 255 or below 0 are cut off, so detail can be lost."),
    "Contrast": (contrast, (0.2, 3.0, 1.5), "Stretches values away from middle gray (above 1) or squeezes them toward it (below 1)."),
    "Gamma": (gamma, (0.2, 3.0, 0.5), "A curved brightness change. Below 1 lifts the shadows; above 1 darkens the mid tones."),
    "Histogram equalization": (equalize, None, "Spreads the brightness values over the whole range. Watch the histogram flatten out. Good for foggy, low-contrast photos."),
    "Salt and pepper noise": (salt_pepper, (1, 40, 8), "Damages random pixels to black or white. Slider = percent of pixels. Compare the blur filters on noisy images."),
    "Mean blur": (mean_blur, (1, 31, 7), "Each pixel becomes the average of its neighbours. Slider = neighbourhood size."),
    "Gaussian blur": (gaussian_blur, (1, 31, 7), "An average where near neighbours count more than far ones. Smoother than mean blur."),
    "Median blur": (median_blur, (1, 15, 5), "Each pixel becomes the middle value of its neighbours. Very good at removing salt and pepper noise."),
    "Sharpen": (sharpen, (0.0, 4.0, 1.5), "Unsharp masking: subtract a blurred copy to find the detail, then add that detail back."),
    "Sobel edges": (sobel, (0.1, 2.0, 0.5), "Measures how fast brightness changes left-right and up-down. Big changes are edges. Slider = gain."),
    "Canny edges": (canny, (10, 200, 60), "Smarter edge detector: thins edges and keeps weak ones only if they connect to strong ones. Slider = lower threshold."),
    "Threshold": (threshold, (0, 255, 128), "Pixels brighter than the slider value turn white, the rest black. The simplest way to separate objects."),
    "Otsu threshold": (otsu, None, "Picks the threshold automatically, so the two groups of pixels are as different as possible."),
    "Erosion": (erode, (1, 15, 3), "Shrinks white regions of a black and white image. Removes small specks."),
    "Dilation": (dilate, (1, 15, 3), "Grows white regions of a black and white image. Fills small gaps."),
    "Fourier spectrum": (spectrum, None, "Shows the picture as frequencies. Centre = slow changes (shapes), edges = fast changes (detail and noise)."),
    "Low-pass filter (Fourier)": (low_pass, (2, 100, 20), "Keeps only the centre of the spectrum, so detail disappears and the picture blurs. Slider = how much is kept."),
}
