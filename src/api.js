const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers ?? {})
    },
    ...options
  });

  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error ?? "Python ML API request failed.");
  }
  return payload;
}

export function loadModel() {
  return request("/api/model");
}

export function predictPatient(measurements) {
  return request("/api/predict", {
    method: "POST",
    body: JSON.stringify({ measurements })
  });
}

export function predictBatch(rows) {
  return request("/api/batch", {
    method: "POST",
    body: JSON.stringify({ rows })
  });
}
