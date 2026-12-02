const MODAL_BASE =
  process.env.PIXTAPESTRY_MODAL_URL ||
  "https://crypticcc101--pixtapestry-api-pixtapestryengine-web.us-east.modal.run";

export default async function handler(req, res) {
  res.setHeader("Cache-Control", "no-store");
  try {
    const upstream = await fetch(`${MODAL_BASE}/health`, {
      method: "GET",
      signal: AbortSignal.timeout(55000),
    });
    const text = await upstream.text();
    res.status(upstream.status).setHeader("Content-Type", "application/json").send(text);
  } catch (err) {
    res.status(502).json({ status: "waking_or_unreachable", detail: String(err?.message || err) });
  }
}
