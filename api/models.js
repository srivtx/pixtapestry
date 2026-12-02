const MODAL_BASE =
  process.env.PIXTAPESTRY_MODAL_URL ||
  "https://crypticcc101--pixtapestry-api-pixtapestryengine-web.us-east.modal.run";

export default async function handler(req, res) {
  res.setHeader("Cache-Control", "s-maxage=60, stale-while-revalidate=300");
  try {
    const upstream = await fetch(`${MODAL_BASE}/models`, {
      method: "GET",
      signal: AbortSignal.timeout(25000),
    });
    const text = await upstream.text();
    res.status(upstream.status).setHeader("Content-Type", "application/json").send(text);
  } catch (err) {
    res.status(502).json({ error: "Could not reach Modal models endpoint", detail: String(err?.message || err) });
  }
}
