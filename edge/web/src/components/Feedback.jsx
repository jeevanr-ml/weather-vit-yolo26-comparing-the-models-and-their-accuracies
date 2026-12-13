import { useState } from "react";
import { preparePhoto, sendFeedback } from "../lib/telemetry.js";

// "Was this right?" with an optional photo share. Nothing is sent before the user clicks.
export default function Feedback({ file, top, labels }) {
  const [stage, setStage] = useState("ask"); // ask | pick | sending | thanks | error
  const [sharePhoto, setSharePhoto] = useState(false);
  const [actual, setActual] = useState("");
  const [message, setMessage] = useState("");
  const predicted = top[0];

  async function submit(verdict, userLabel) {
    setStage("sending");
    try {
      const photo = sharePhoto ? await preparePhoto(file) : null;
      await sendFeedback({ verdict, predicted: predicted.label, confidence: predicted.prob, userLabel, photo });
      setStage("thanks");
    } catch (e) {
      setMessage(e.message);
      setStage("error");
    }
  }

  if (stage === "thanks") return <p className="small">Thank you, your answer was saved.</p>;
  if (stage === "sending") return <p className="small">Sending…</p>;

  return (
    <div className="feedback">
      <p><strong>Is this right?</strong></p>
      {stage === "error" && <p className="warn" role="alert">{message}. Please try again.</p>}
      {stage === "pick" ? (
        <div className="actions">
          <select value={actual} onChange={(e) => setActual(e.target.value)} aria-label="What is it actually?">
            <option value="">What is it actually?</option>
            {labels.filter((l) => l !== predicted.label).map((l) => <option key={l}>{l}</option>)}
          </select>
          <button disabled={!actual} onClick={() => submit("wrong", actual)}>Send</button>
          <button className="alt" onClick={() => setStage("ask")}>Back</button>
        </div>
      ) : (
        <div className="actions">
          <button onClick={() => submit("correct", null)}>Yes, correct</button>
          <button className="alt" onClick={() => setStage("pick")}>No, wrong</button>
        </div>
      )}
      <label className="check">
        <input type="checkbox" checked={sharePhoto} onChange={(e) => setSharePhoto(e.target.checked)} />
        Also share this photo to help improve the model (shrunk, location data removed, checked by a person before use)
      </label>
    </div>
  );
}
