// Runs the YOLO26 weather classifier entirely in the browser (ONNX Runtime Web, WebAssembly).
// The photo never leaves the device.
import * as ort from "onnxruntime-web/wasm";

const SIZE = 224;
const asset = (path) => new URL(path, document.baseURI).href;

// GitHub Pages cannot send the headers multi-threaded WebAssembly needs, so use one thread.
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = asset("ort/");

let loading = null;
export function loadModel() {
  loading ??= (async () => {
    const [session, labels] = await Promise.all([
      ort.InferenceSession.create(asset("model/weather_yolo26n.onnx"), { executionProviders: ["wasm"] }),
      fetch(asset("model/labels.json")).then((r) => r.json()),
    ]);
    return { session, labels };
  })().catch((e) => {
    loading = null; // allow a retry
    throw e;
  });
  return loading;
}

// Same steps as training: shorter side to 224, centre crop, RGB, 0..1, channels first.
async function toTensor(file) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = SIZE / Math.min(bitmap.width, bitmap.height);
  const w = Math.max(SIZE, Math.round(bitmap.width * scale));
  const h = Math.max(SIZE, Math.round(bitmap.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, Math.round((SIZE - w) / 2), Math.round((SIZE - h) / 2), w, h);
  bitmap.close();
  const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const plane = SIZE * SIZE;
  const data = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    data[i] = rgba[i * 4] / 255;
    data[plane + i] = rgba[i * 4 + 1] / 255;
    data[2 * plane + i] = rgba[i * 4 + 2] / 255;
  }
  return new ort.Tensor("float32", data, [1, 3, SIZE, SIZE]);
}

function softmax(values) {
  const max = Math.max(...values);
  const exps = Array.from(values, (v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export async function classify(file) {
  const { session, labels } = await loadModel();
  const input = await toTensor(file);
  const start = performance.now();
  const output = (await session.run({ [session.inputNames[0]]: input }))[session.outputNames[0]].data;
  const ms = performance.now() - start;
  const sum = output.reduce((a, b) => a + b, 0);
  const probs = Math.abs(sum - 1) < 1e-3 ? Array.from(output) : softmax(output);
  const top = probs
    .map((prob, i) => ({ label: labels[i], prob }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, 3);
  return { top, ms, labels };
}
