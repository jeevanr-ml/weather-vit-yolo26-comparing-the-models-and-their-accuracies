// Anonymous usage stats and user feedback, sent to the Supabase REST API with plain fetch.
// The key used here is the public "anon/publishable" key: database rules only let it ADD rows.
import { BACKEND_ENABLED, MAX_PHOTO_SIDE, MODEL_VERSION, SUPABASE_KEY, SUPABASE_URL } from "./config.js";

const headers = (extra = {}) => ({
  apikey: SUPABASE_KEY,
  ...(SUPABASE_KEY.startsWith("eyJ") ? { Authorization: `Bearer ${SUPABASE_KEY}` } : {}),
  ...extra,
});

async function insert(table, row) {
  const response = await fetch(`${SUPABASE_URL}/rest/v1/${table}`, {
    method: "POST",
    headers: headers({ "Content-Type": "application/json", Prefer: "return=minimal" }),
    body: JSON.stringify(row),
  });
  if (!response.ok) throw new Error(`Could not save (${response.status})`);
}

// Only called when the user switched on "share anonymous usage stats". Never throws.
export async function logPrediction({ predicted, confidence, latencyMs }) {
  if (!BACKEND_ENABLED) return;
  try {
    await insert("predictions", {
      model_version: MODEL_VERSION,
      predicted,
      confidence: Number(confidence.toFixed(4)),
      latency_ms: Number(latencyMs.toFixed(1)),
    });
  } catch {
    /* monitoring must never get in the user's way */
  }
}

// Shrink and re-encode as JPEG. Re-encoding through a canvas drops EXIF data such as GPS location.
export async function preparePhoto(file) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = Math.min(1, MAX_PHOTO_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("Could not prepare the photo"))), "image/jpeg", 0.85)
  );
}

// verdict: "correct" | "wrong". photo: optional Blob (only when the user ticked the box).
export async function sendFeedback({ verdict, predicted, confidence, userLabel, photo }) {
  let photoPath = null;
  if (photo) {
    photoPath = `${crypto.randomUUID()}.jpg`;
    const upload = await fetch(`${SUPABASE_URL}/storage/v1/object/feedback-photos/${photoPath}`, {
      method: "POST",
      headers: headers({ "Content-Type": "image/jpeg" }),
      body: photo,
    });
    if (!upload.ok) throw new Error(`Could not upload the photo (${upload.status})`);
  }
  await insert("feedback", {
    model_version: MODEL_VERSION,
    predicted,
    confidence: Number(confidence.toFixed(4)),
    verdict,
    user_label: verdict === "wrong" ? userLabel : null,
    photo_path: photoPath,
  });
}
