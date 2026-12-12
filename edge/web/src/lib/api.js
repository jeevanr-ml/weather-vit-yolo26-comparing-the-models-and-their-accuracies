// Thin wrapper around the FastAPI endpoints, using the standard fetch API.
async function parse(response) {
  if (response.ok) return response.json();
  let detail = response.statusText;
  try {
    detail = (await response.json()).detail || detail;
  } catch {
    /* body was not JSON */
  }
  throw new Error(detail);
}

export const getHealth = (signal) => fetch("/api/health", { signal }).then(parse);

export function predict(blob, signal) {
  const form = new FormData();
  form.append("file", blob, "photo.jpg");
  return fetch("/api/predict", { method: "POST", body: form, signal }).then(parse);
}
