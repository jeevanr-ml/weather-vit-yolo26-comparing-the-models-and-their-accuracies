// Backend settings come from build-time variables (see mlops/README.md). Without them the page works
// exactly as before: no feedback buttons, nothing is logged.
export const SUPABASE_URL = (import.meta.env.VITE_SUPABASE_URL || "").replace(/\/$/, "");
export const SUPABASE_KEY = import.meta.env.VITE_SUPABASE_KEY || "";
export const BACKEND_ENABLED = Boolean(SUPABASE_URL && SUPABASE_KEY);

// Change this whenever the model files in public/model are replaced: it is stored with every record.
export const MODEL_VERSION = import.meta.env.VITE_MODEL_VERSION || "yolo26n-cls-12class-v1";

export const MAX_PHOTO_SIDE = 512; // shared photos are shrunk to this size
