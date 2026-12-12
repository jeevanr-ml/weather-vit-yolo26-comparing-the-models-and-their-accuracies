import { useEffect, useRef, useState } from "react";
import Camera, { cameraSupported } from "./components/Camera.jsx";
import Results from "./components/Results.jsx";
import { getHealth, predict } from "./lib/api.js";
import { downscale } from "./lib/image.js";

export default function App() {
  const [server, setServer] = useState("checking"); // checking | online | offline
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("idle"); // idle | busy | error
  const [error, setError] = useState("");
  const [cameraOn, setCameraOn] = useState(false);
  const [dragging, setDragging] = useState(false);
  const inFlight = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    getHealth(controller.signal)
      .then(() => setServer("online"))
      .catch((e) => e.name !== "AbortError" && setServer("offline"));
    return () => controller.abort();
  }, []);

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  async function classify(file) {
    if (!file?.type?.startsWith("image/") && file?.type !== "") {
      setError("Please choose an image file.");
      setStatus("error");
      return;
    }
    inFlight.current?.abort(); // a newer photo replaces an unfinished request
    const controller = new AbortController();
    inFlight.current = controller;
    setCameraOn(false);
    setPreview(URL.createObjectURL(file));
    setResult(null);
    setError("");
    setStatus("busy");
    const started = performance.now();
    try {
      const data = await predict(await downscale(file), controller.signal);
      setResult({ top: data.top, serverMs: data.ms, totalMs: performance.now() - started });
      setStatus("idle");
    } catch (e) {
      if (e.name === "AbortError") return;
      setError(e.message);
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
        <span className={`pill ${server}`}>{server === "online" ? "model ready" : server}</span>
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
        <p className="small">or drop an image here</p>

        {cameraOn && <Camera onCapture={classify} onClose={() => setCameraOn(false)} />}
        {preview && <img src={preview} alt="Selected" />}
        {status === "busy" && <p>Analyzing…</p>}
        {status === "error" && <p className="warn" role="alert">Error: {error}</p>}
        {result && <Results result={result} />}
      </section>

      <p className="small">
        Classes: dew, fogsmog, frost, glaze, hail, lightning, rain, rainbow, rime, sandstorm, snow. Trained on one
        photo dataset, so expect more mistakes on frost, rime, glaze and snow, which look alike.
      </p>
    </main>
  );
}
