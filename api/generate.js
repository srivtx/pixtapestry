const MODAL_BASE =
  process.env.PIXTAPESTRY_MODAL_URL ||
  "https://crypticcc101--pixtapestry-api-pixtapestryengine-web.us-east.modal.run";

export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ error: "Method not allowed" });
  }

  try {
    const body = typeof req.body === "string" ? req.body : JSON.stringify(req.body || {});
    const upstream = await fetch(`${MODAL_BASE}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      signal: AbortSignal.timeout(58000),
    });
    const text = await upstream.text();
    res.status(upstream.status).setHeader("Content-Type", "application/json").send(text);
  } catch (err) {
    res.status(504).json({
      error: "GPU generation timed out or is still warming up. Retry in a few seconds.",
      detail: String(err?.message || err),
    });
  }
}
