import { useEffect, useRef, useState } from "react";

// Live camera with the MediaDevices API. Only offered where the browser allows it
// (localhost or HTTPS); on a phone over plain http the photo picker is used instead.
export const cameraSupported = () => Boolean(navigator.mediaDevices?.getUserMedia);

export default function Camera({ onCapture, onClose }) {
  const video = useRef(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let stream;
    let cancelled = false;
    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: "environment" } })
      .then((s) => {
        if (cancelled) return s.getTracks().forEach((t) => t.stop());
        stream = s;
        video.current.srcObject = s;
      })
      .catch((e) => setError(`Camera not available: ${e.message}`));
    return () => {
      cancelled = true;
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  function capture() {
    const v = video.current;
    const canvas = document.createElement("canvas");
    canvas.width = v.videoWidth;
    canvas.height = v.videoHeight;
    canvas.getContext("2d").drawImage(v, 0, 0);
    canvas.toBlob((blob) => blob && onCapture(blob), "image/jpeg", 0.92);
  }

  if (error) return <p className="warn">{error}</p>;
  return (
    <div>
      <video ref={video} autoPlay playsInline muted />
      <div className="actions">
        <button onClick={capture}>Capture</button>
        <button className="alt" onClick={onClose}>Close camera</button>
      </div>
    </div>
  );
}
