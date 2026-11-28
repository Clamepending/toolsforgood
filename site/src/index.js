// checklist.vibe-research.net
//   /            static landing page (./public)
//   /api/agent   relay for the Checklist Mac app's agent calls -> OpenRouter.
//                The OpenRouter key lives only here (secret), never in the app.
//                Spend is capped per IP per day and for the whole site per day.
//   /api/health  relay status
import { DurableObject } from "cloudflare:workers";

const MAX_BODY = 2_000_000; // bytes; a turn carries at most a few small JPEGs

const json = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const fail = (status, message) => json({ error: { message } }, status);

export class Budget extends DurableObject {
  // One instance per UTC day; single-threaded, so check-and-increment is atomic.
  async take(ip, perIp, total) {
    const used = (await this.ctx.storage.get("total")) || 0;
    const mine = (await this.ctx.storage.get("ip:" + ip)) || 0;
    if (used >= total) return { ok: false, why: "The demo has reached today's limit. Please try again tomorrow." };
    if (mine >= perIp) return { ok: false, why: "You've reached today's limit for the demo. Please try again tomorrow." };
    await this.ctx.storage.put({ total: used + 1, ["ip:" + ip]: mine + 1 });
    return { ok: true, used: used + 1, mine: mine + 1 };
  }
}

async function agent(request, env) {
  if (request.method !== "POST") return fail(405, "POST only");
  if (!env.OPENROUTER_API_KEY) return fail(503, "Relay is not configured");
  const ip = request.headers.get("cf-connecting-ip") || "unknown";

  const burst = await env.BURST.limit({ key: ip });
  if (!burst.success) return fail(429, "Too many requests. Try again in a minute.");

  const len = Number(request.headers.get("content-length") || 0);
  if (len > MAX_BODY) return fail(413, "Request too large");
  let body;
  try {
    const text = await request.text();
    if (text.length > MAX_BODY) return fail(413, "Request too large");
    body = JSON.parse(text);
  } catch {
    return fail(400, "Invalid JSON");
  }
  if (!Array.isArray(body.messages) || body.messages.length === 0 || body.messages.length > 200) {
    return fail(400, "messages must be a non-empty array");
  }

  const day = new Date().toISOString().slice(0, 10);
  const stub = env.BUDGET.get(env.BUDGET.idFromName(day));
  const quota = await stub.take(ip, Number(env.PER_IP_DAILY), Number(env.TOTAL_DAILY));
  if (!quota.ok) return fail(429, quota.why);

  // Only forward what the app needs; the model and output size are fixed here.
  const upstream = {
    model: env.AGENT_MODEL,
    messages: body.messages,
    tools: Array.isArray(body.tools) ? body.tools.slice(0, 4) : undefined,
    tool_choice: body.tool_choice,
    temperature: typeof body.temperature === "number" ? body.temperature : 0.3,
    max_tokens: 1200,
  };
  const r = await fetch("https://openrouter.ai/api/v1/chat/completions", {
    method: "POST",
    headers: {
      authorization: "Bearer " + env.OPENROUTER_API_KEY,
      "content-type": "application/json",
      "http-referer": "https://checklist.vibe-research.net",
      "x-title": "Checklist",
    },
    body: JSON.stringify(upstream),
  });
  return new Response(r.body, { status: r.status, headers: { "content-type": "application/json" } });
}

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    if (pathname === "/api/agent") return agent(request, env);
    if (pathname === "/api/health") return json({ ok: true, model: env.AGENT_MODEL, configured: !!env.OPENROUTER_API_KEY });
    if (pathname.startsWith("/api/")) return fail(404, "Not found");
    return env.ASSETS.fetch(request);
  },
};
