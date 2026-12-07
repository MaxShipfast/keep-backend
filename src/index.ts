/**
 * Keep scan backend — Cloudflare Worker.
 *
 * POST /scan  { imageBase64: string, mediaType?: 'image/jpeg' | 'image/png', note?: string }
 *   -> { food, proteinG, calories, carbsG, portion, confidence, noteApplied? }
 *   `note` is the person's correction ("it was a double portion", "no rice"); the model re-reads the
 *   photo with it, and the response says `noteApplied: true` so the app knows the note was used.
 *
 * Env vars:
 *   OPENAI_API_KEY  — required (set with `npx wrangler secret put OPENAI_API_KEY`)
 *   APP_TOKEN       — optional shared secret; when set, requests must send
 *                     Authorization: Bearer <APP_TOKEN>
 *   MODEL           — optional, defaults to gpt-5-mini
 *   REASONING_EFFORT — optional (GPT-5 / o-series only): minimal | low | medium | high.
 *                      Defaults to low; higher values are noticeably slower per scan.
 *
 * GET /health -> { ok, model, configured }  (cheap liveness/config probe)
 */

export interface Env {
  OPENAI_API_KEY: string;
  APP_TOKEN?: string;
  MODEL?: string;
  REASONING_EFFORT?: string;
}

const DEFAULT_MODEL = 'gpt-5-mini';
const DEFAULT_REASONING_EFFORT = 'low';
/**
 * Hard stop for the upstream vision call so the app gets a clean error instead of a hung request.
 * Must stay below the app's own 45 s scan timeout, or the app gives up first and shows a generic
 * message while this worker keeps paying for a response nobody reads.
 */
const OPENAI_TIMEOUT_MS = 40_000;

const CORS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'POST, OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type, Authorization',
};

const MEAL_SCHEMA = {
  name: 'meal_estimate',
  strict: true,
  schema: {
    type: 'object',
    properties: {
      food: { type: 'string', description: 'Short dish name, 2 to 5 words, no brackets or notes, e.g. "Grilled chicken salad"' },
      proteinG: { type: 'integer', description: 'Estimated grams of protein in the visible portion' },
      calories: { type: 'integer', description: 'Estimated total calories' },
      carbsG: { type: 'integer', description: 'Estimated grams of carbohydrates' },
      portion: { type: 'string', description: 'Short portion estimate, at most 6 words, e.g. "1.5 cups" or "1 bowl, about 400 g"' },
      confidence: { type: 'string', enum: ['high', 'medium', 'low'] },
    },
    required: ['food', 'proteinG', 'calories', 'carbsG', 'portion', 'confidence'],
    additionalProperties: false,
  },
} as const;

const SYSTEM = `You estimate nutrition from a single food photo for a protein-tracking app whose users are on GLP-1 medications (small portions are common — do not assume standard serving sizes; estimate what is actually visible).
Rules:
- Estimate the VISIBLE portion only.
- Protein accuracy matters most; calories and carbs are secondary.
- Keep food a plain dish name the person would recognise ("Salmon poke bowl"), never a list of ingredients or a note about the portion.
- If the image is not food, set food to "Not food detected", all numbers to 0, confidence "low".`;

/**
 * Per-IP rate limit. In-memory per isolate — not airtight (isolates recycle,
 * multiple POPs), but it blunts token-extraction abuse and costs nothing.
 * Belt-and-suspenders: also set a monthly spend limit in the OpenAI dashboard.
 * If real abuse appears, upgrade to Cloudflare WAF rate rules or Durable Objects.
 */
const RATE_LIMIT = 20; // scans per IP per 10 minutes
const WINDOW_MS = 10 * 60 * 1000;
const hits = new Map<string, { count: number; windowStart: number }>();

function rateLimited(ip: string): boolean {
  const now = Date.now();
  const entry = hits.get(ip);
  if (!entry || now - entry.windowStart > WINDOW_MS) {
    hits.set(ip, { count: 1, windowStart: now });
    if (hits.size > 10_000) hits.clear(); // bound memory
    return false;
  }
  entry.count++;
  return entry.count > RATE_LIMIT;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === 'OPTIONS') return new Response(null, { headers: CORS });

    const url = new URL(request.url);

    if (request.method === 'GET' && url.pathname === '/health') {
      return json({ ok: true, model: env.MODEL ?? DEFAULT_MODEL, configured: Boolean(env.OPENAI_API_KEY) }, 200);
    }

    const PAGES: Record<string, string> = { '/privacy': PRIVACY_HTML, '/terms': TERMS_HTML, '/support': SUPPORT_HTML };
    if (request.method === 'GET' && PAGES[url.pathname]) {
      return new Response(PAGES[url.pathname], {
        headers: { 'Content-Type': 'text/html; charset=utf-8', ...CORS },
      });
    }

    if (url.pathname !== '/scan' || request.method !== 'POST') {
      return json({ error: 'Not found' }, 404);
    }

    if (env.APP_TOKEN) {
      const auth = request.headers.get('Authorization') ?? '';
      if (auth !== `Bearer ${env.APP_TOKEN}`) return json({ error: 'Unauthorized' }, 401);
    }

    const ip = request.headers.get('CF-Connecting-IP') ?? 'unknown';
    if (rateLimited(ip)) return json({ error: 'Too many scans — try again in a few minutes' }, 429);

    if (!env.OPENAI_API_KEY) return json({ error: 'Server not configured' }, 500);

    let body: { imageBase64?: string; mediaType?: string; note?: string };
    try {
      body = await request.json();
    } catch {
      return json({ error: 'Invalid JSON body' }, 400);
    }
    const imageBase64 = body.imageBase64 ?? '';
    if (!imageBase64 || imageBase64.length > 8_000_000) {
      return json({ error: 'imageBase64 missing or too large (max ~6MB image)' }, 400);
    }
    const mediaType = body.mediaType === 'image/png' ? 'image/png' : 'image/jpeg';
    // A short plain-text correction from the person; anything else is ignored.
    const note = typeof body.note === 'string' ? body.note.replace(/\s+/g, ' ').trim().slice(0, 200) : '';

    const model = env.MODEL ?? DEFAULT_MODEL;
    // Reasoning models (GPT-5 family, o-series) "think" before answering. At the default effort a
    // single food photo took 20+ s end to end; "low" brings that to a few seconds while keeping the
    // structured estimate. Non-reasoning models reject the parameter, so only send it when relevant.
    const isReasoningModel = /^(gpt-5|o\d)/.test(model);
    const startedAt = Date.now();

    let openaiRes: Response;
    try {
      openaiRes = await fetch('https://api.openai.com/v1/chat/completions', {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          authorization: `Bearer ${env.OPENAI_API_KEY}`,
        },
        body: JSON.stringify({
          model,
          max_completion_tokens: 3000,
          ...(isReasoningModel ? { reasoning_effort: env.REASONING_EFFORT ?? DEFAULT_REASONING_EFFORT } : {}),
          response_format: { type: 'json_schema', json_schema: MEAL_SCHEMA },
          messages: [
            { role: 'system', content: SYSTEM },
            {
              role: 'user',
              content: [
                { type: 'image_url', image_url: { url: `data:${mediaType};base64,${imageBase64}` } },
                {
                  type: 'text',
                  text: note
                    ? `Estimate this meal. The person who ate it adds: "${note}". Where their note and the photo disagree, trust the note.`
                    : 'Estimate this meal.',
                },
              ],
            },
          ],
        }),
        signal: AbortSignal.timeout(OPENAI_TIMEOUT_MS),
      });
    } catch (e) {
      console.log(`scan: upstream request failed after ${Date.now() - startedAt}ms: ${String(e)}`);
      return json({ error: 'Vision model timed out — try again' }, 504);
    }

    if (!openaiRes.ok) {
      const detail = await openaiRes.text();
      console.log(`scan: upstream HTTP ${openaiRes.status} after ${Date.now() - startedAt}ms: ${detail.slice(0, 300)}`);
      return json({ error: 'Vision model error', detail: detail.slice(0, 300) }, 502);
    }

    const data = (await openaiRes.json()) as {
      choices: Array<{ finish_reason?: string; message: { content: string | null; refusal?: string | null } }>;
    };
    const choice = data.choices?.[0];
    console.log(`scan: model=${model} finish=${choice?.finish_reason ?? '?'} ${Date.now() - startedAt}ms`);

    if (choice?.message?.refusal) {
      return json({ error: 'Model declined to analyse this image', detail: choice.message.refusal.slice(0, 200) }, 422);
    }
    if (choice?.finish_reason === 'length') {
      // Reasoning consumed the whole token budget before any JSON was written.
      return json({ error: 'Model ran out of tokens before answering — try again' }, 502);
    }
    const content = choice?.message?.content;
    if (!content) return json({ error: 'No structured result from model' }, 502);

    try {
      const parsed = JSON.parse(content);
      return json(note ? { ...parsed, noteApplied: true } : parsed, 200);
    } catch {
      return json({ error: 'Model returned invalid JSON' }, 502);
    }
  },
};

const PAGE_STYLE = `<style>
  body{font-family:-apple-system,system-ui,sans-serif;background:#0A0E15;color:#F2F5FA;max-width:680px;margin:0 auto;padding:48px 24px;line-height:1.65}
  h1{font-size:26px;letter-spacing:-.02em}h2{font-size:17px;margin-top:28px}
  p,li{color:#95A0B4;font-size:15px}a{color:#3D7BFF}
</style>`;

const PRIVACY_HTML = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Keep — Privacy Policy</title>${PAGE_STYLE}</head><body>
<h1>Keep — Privacy Policy</h1>
<p>Effective: December 2026</p>
<h2>The short version</h2>
<p>Keep needs an account. Your plan and logs are kept on your phone and backed up to your account, so you can restore them on a new phone. You can delete the account and its backup at any time in the app.</p>
<h2>Data stored on your device</h2>
<p>Your quiz answers (medication, injection day or pill time, sex, age range, height, weight, goal weight, training habits and what you find hardest), logged meals, saved foods, water, workouts, weigh-ins, muscle checks (chair stands, push-ups and waist), medication log (doses, injection sites and side effects), questions you note for your prescriber, maintenance settings and scores are stored on your device and backed up to your account, as described below.</p>
<p>The doctor visit report is made on your phone from this data. Nothing leaves your phone until you choose to share the PDF, and then only with the app or person you pick.</p>
<h2>Accounts</h2>
<p>You create an account with Sign in with Apple, Sign in with Google, or your email address and a password. We then store your email address (or the private relay address Apple provides), your first name if Apple or Google shares it, and a backup of your plan, meals, saved foods, workouts, weigh-ins, muscle checks and medication log, so they can be restored on another phone. We also record your country from your phone's settings, how you signed up, when you first saw the Keep Pro offer, and whether you subscribe. If you use a password, it is stored only in a one-way encrypted (hashed) form that nobody, including us, can read. This data is stored with Supabase, our database provider, and is only accessible to your account and to us.</p>
<p>To delete your account, open Settings in the app and tap Delete account. This immediately and permanently deletes your account and backup from our servers, and the data on your phone.</p>
<h2>Email</h2>
<p>We don't send marketing or promotional email. If you have an account, we only email you when the account itself needs it, for example to confirm your email address or reset your password. We never sell your data or share it for advertising.</p>
<h2>Meal photos</h2>
<p>Keep asks your permission before it sends any meal photo for analysis. When you scan a meal, or pick one photo from your library, that photo is sent over an encrypted connection to our server, which forwards it to OpenAI's API to estimate nutrition. If you add a note to correct a scan, the note is sent with the photo. Keep does not store the photo or the note. OpenAI does not use API data to train its models, and may retain it for up to 30 days for abuse monitoring before deleting it. You can log any meal by typing instead, and no photo is sent.</p>
<h2>Purchases</h2>
<p>Subscriptions are processed by Apple. We never see your payment details. Purchase state is managed by RevenueCat, our subscription infrastructure provider, using an anonymous identifier, or your account ID and email address if you have an account.</p>
<h2>App updates</h2>
<p>Expo delivers app updates. It receives your device's IP address and app version, not your health data.</p>
<h2>Analytics</h2>
<p>Keep asks once where you heard about it. The question is optional. If you answer, your answer is saved with your account and added to your RevenueCat record, so we can see which channels bring people to Keep.</p>
<p>If you installed Keep from an ad in the App Store, Apple tells RevenueCat, our subscription provider, which Apple Ads campaign led to the install. We use this only to measure our own ads.</p>
<p>Keep does not use analytics or advertising SDKs, and does not track you across other companies' apps or websites.</p>
<h2>Not medical advice</h2>
<p>Keep provides general nutrition tracking. It is not medical advice. Always follow your prescriber's instructions.</p>
<h2>Contact</h2>
<p>Questions: <a href="mailto:info@shipfast.agency">info@shipfast.agency</a></p>
</body></html>`;

const TERMS_HTML = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Keep — Terms of Use</title>${PAGE_STYLE}</head><body>
<h1>Keep — Terms of Use</h1>
<p>Effective: December 2026</p>
<h2>Service</h2>
<p>Keep is a nutrition-tracking app for people on GLP-1 medications. Nutrition estimates are AI-generated approximations and may be inaccurate. Keep is not a medical device and provides no medical advice; consult your prescriber for medical decisions.</p>
<h2>Subscriptions</h2>
<p>Keep Pro is an auto-renewing subscription billed through your Apple ID (yearly with a free trial, monthly, or weekly). It renews unless cancelled at least 24 hours before the period ends. Manage or cancel anytime in your device Settings. Apple's standard <a href="https://www.apple.com/legal/internet-services/itunes/dev/stdeula/">EULA</a> applies.</p>
<h2>Acceptable use</h2>
<p>Don't abuse, reverse-engineer, or resell the service or its scanning API.</p>
<h2>Liability</h2>
<p>The service is provided "as is" without warranties. To the maximum extent permitted by law, our liability is limited to the amount you paid in the last 12 months.</p>
<h2>Contact</h2>
<p><a href="mailto:info@shipfast.agency">info@shipfast.agency</a></p>
</body></html>`;

const SUPPORT_HTML = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Keep — Support</title>${PAGE_STYLE}</head><body>
<h1>Keep — Support</h1>
<p>Questions, feedback, or a problem with the app? Email <a href="mailto:info@shipfast.agency">info@shipfast.agency</a> — we reply within two business days.</p>
<h2>How do I cancel my subscription?</h2>
<p>On your iPhone open <strong>Settings → your name → Subscriptions → Keep</strong> and tap Cancel Subscription. You can also get there from inside Keep: <strong>Settings → Manage or cancel subscription</strong>. Cancel at least 24 hours before your trial or billing period ends to avoid the next charge.</p>
<h2>Can I get a refund?</h2>
<p>Apple handles all billing for Keep, so refunds are requested through Apple at <a href="https://reportaproblem.apple.com">reportaproblem.apple.com</a>.</p>
<h2>I have a new phone. How do I get Keep Pro back?</h2>
<p>Sign in with the same Apple ID, open Keep, complete the short setup, then tap <strong>Restore purchase</strong> on the Keep Pro screen.</p>
<h2>How accurate is the meal scan?</h2>
<p>The scan is an AI estimate of the portion visible in the photo. It works best with the whole plate in frame and good light. If an estimate looks off, log the meal by hand with "Type it instead".</p>
<h2>Where is my data stored?</h2>
<p>Your plan, meals, and weigh-ins are stored on your phone. Meal photos are sent securely for analysis and are not stored by Keep. See the <a href="/privacy">Privacy Policy</a>.</p>
<h2>Is Keep medical advice?</h2>
<p>No. Keep provides general nutrition tracking and is not medical advice. Always follow your prescriber's instructions for your medication and diet.</p>
<p><a href="/privacy">Privacy Policy</a> · <a href="/terms">Terms of Use</a></p>
</body></html>`;

function json(payload: unknown, status: number): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'Content-Type': 'application/json', ...CORS },
  });
}
