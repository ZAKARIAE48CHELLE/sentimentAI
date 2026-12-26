// Starts the application container on the first request and forwards HTTP and WebSocket traffic to it.
import { DurableObject } from "cloudflare:workers";

const PORT = 8501; // Streamlit; the API stays private inside the container
const SLEEP_AFTER_MS = 30 * 60 * 1000; // the container (and its cost) stops after 30 minutes without traffic
const START_TIMEOUT_MS = 180 * 1000;
const REQUIRED = ["JWT_SECRET", "ADMIN_PASSWORD", "ANALYST_PASSWORD"];

export class SentimentApp extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    if (ctx.container.running) ctx.blockConcurrencyWhile(() => ctx.container.setInactivityTimeout(SLEEP_AFTER_MS));
  }

  async fetch(request) {
    const missing = REQUIRED.filter((name) => !this.env[name]);
    if (missing.length) return new Response(`Secrets Cloudflare manquants : ${missing.join(", ")}`, { status: 500 });

    const url = new URL(request.url);
    this.starting ??= this.start(url.origin).finally(() => (this.starting = undefined));
    try {
      await this.starting;
    } catch (error) {
      console.error(error);
      return new Response("L'application démarre. Rechargez la page dans une minute.", { status: 503 });
    }
    url.protocol = "http:";
    url.host = "container";
    return this.ctx.container.getTcpPort(PORT).fetch(new Request(url, request)); // returned as is for WebSockets
  }

  async start(publicOrigin) {
    const container = this.ctx.container;
    if (!container.running) {
      const env = { PUBLIC_ORIGIN: publicOrigin, SEED_DEMO: this.env.SEED_DEMO ?? "" };
      for (const name of [...REQUIRED, "DATABASE_URL"]) if (this.env[name]) env[name] = this.env[name];
      container.start({
        image: container.images.base,
        instance: "standard-1",
        enableInternet: Boolean(env.DATABASE_URL), // only needed to reach an external PostgreSQL
        env,
      });
    }
    await container.setInactivityTimeout(SLEEP_AFTER_MS);
    const deadline = Date.now() + START_TIMEOUT_MS;
    while (Date.now() < deadline) {
      try {
        const res = await container.getTcpPort(PORT).fetch("http://container/_stcore/health", { signal: AbortSignal.timeout(2000) });
        await res.body?.cancel();
        if (res.ok) return;
      } catch {
        // not listening yet
      }
      await scheduler.wait(500);
    }
    throw new Error("The container did not become ready in time");
  }
}

export default {
  fetch: (request, env) => env.APP.getByName("main").fetch(request), // one instance: one database, one set of sessions
};
