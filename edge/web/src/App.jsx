import { useEffect, useRef, useState } from "react";
import Camera, { cameraSupported } from "./components/Camera.jsx";
import Feedback from "./components/Feedback.jsx";
import Results from "./components/Results.jsx";
import { classify as runModel, loadModel } from "./lib/classifier.js";
import { BACKEND_ENABLED } from "./lib/config.js";
import { logPrediction } from "./lib/telemetry.js";

export default function App() {
  const [server, setServer] = useState("loading"); // loading | online | offline
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("idle"); // idle | busy | error
  const [error, setError] = useState("");
  const [cameraOn, setCameraOn] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [file, setFile] = useState(null);
  const [shareStats, setShareStats] = useState(() => localStorage.getItem("shareStats") === "1"); // off by default
  const runId = useRef(0);

  useEffect(() => {
    loadModel()
      .then(() => setServer("online"))
      .catch(() => setServer("offline"));
  }, []);

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  async function classify(file) {
    if (!file?.type?.startsWith("image/") && file?.type !== "") {
      setError("Please choose an image file.");
      setStatus("error");
      return;
    }
    const myRun = ++runId.current; // a newer photo replaces an unfinished one
    setCameraOn(false);
    setFile(file);
    setPreview(URL.createObjectURL(file));
    setResult(null);
    setError("");
    setStatus("busy");
    const started = performance.now();
    try {
      const data = await runModel(file);
      if (myRun !== runId.current) return;
      setResult({ top: data.top, labels: data.labels, modelMs: data.ms, totalMs: performance.now() - started });
      setStatus("idle");
      if (shareStats) logPrediction({ predicted: data.top[0].label, confidence: data.top[0].prob, latencyMs: data.ms });
    } catch (e) {
      if (myRun !== runId.current) return;
      setError(e.message || "That file could not be read as an image.");
      setStatus("error");
    }
  }

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    classify(e.dataTransfer.files[0]);
  };

  return (
    <main>
      <header>
        <h1>Weather classifier</h1>
        <span className={`pill ${server}`}>{server === "online" ? "model ready" : server === "loading" ? "loading model…" : "model failed to load"}</span>
      </header>

      <section
        className={`card drop ${dragging ? "over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <div className="actions">
          <label className="button">
            Take / choose a photo
            <input type="file" accept="image/*" hidden onChange={(e) => { classify(e.target.files[0]); e.target.value = ""; }} />
          </label>
          {cameraSupported() && !cameraOn && (
            <button className="alt" onClick={() => setCameraOn(true)}>Use webcam</button>
          )}
        </div>
        <p className="small">or drop an image here. Your photo stays on your device unless you choose to share it as feedback.</p>

        {cameraOn && <Camera onCapture={classify} onClose={() => setCameraOn(false)} />}
        {preview && <img src={preview} alt="Selected" />}
        {status === "busy" && <p>Analyzing…</p>}
        {status === "error" && <p className="warn" role="alert">Error: {error}</p>}
        {result && <Results result={result} />}
        {result && BACKEND_ENABLED && <Feedback key={preview} file={file} top={result.top} labels={result.labels} />}
      </section>

      {BACKEND_ENABLED && (
        <section className="card">
          <label className="check">
            <input
              type="checkbox"
              checked={shareStats}
              onChange={(e) => { setShareStats(e.target.checked); localStorage.setItem("shareStats", e.target.checked ? "1" : "0"); }}
            />
            Share anonymous usage stats: only the predicted class, its confidence and the model version are sent,
            never the photo. Off by default.
          </label>
          <p className="small">
            Your photo is only ever uploaded if you tick "share this photo" when answering "Is this right?".
          </p>
        </section>
      )}

      <p className="small">
        Classes: dew, fogsmog, frost, glaze, hail, lightning, rain, rainbow, rime, sandstorm, snow. Trained on one
        photo dataset, so expect more mistakes on frost, rime, glaze and snow, which look alike.
      </p>
    </main>
  );
}
