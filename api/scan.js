// Vercel serverless function: reads a restaurant receipt photo with Google Gemini.
// The key lives only in Vercel's environment variables (GEMINI_API_KEY), never in the page.
// The photo is sent to Gemini to be read and is not stored anywhere by us.
// Speed: "thinking" is switched off (falls back if a model doesn't accept that), each Gemini call has a time limit,
// and the second "re-check" read only happens when there is time left.
// Self-check: if the lines don't add up to the printed subtotal, Gemini is asked once more to re-read.

const MAX_IMAGE_CHARS = 4_000_000;   // ~3 MB of base64, under Vercel's 4.5 MB body limit
const CALL_LIMIT_MS = 18_000;        // one Gemini call; if a model hangs we move on to the next
const TOTAL_LIMIT_MS = 50_000;       // everything, under Vercel's 60 s
const RECHECK_IF_UNDER_MS = 15_000;  // only re-read if the first read was quick
const SHAPE = `{"items":[{"receipt_name":string,"name":string|null,"qty":number,"unit_price":number,"line_total":number}],
 "subtotal":number|null,"tax_percent":number|null,"tax_amount":number|null,"service_percent":number|null,"service_amount":number|null,"delivery":number|null,"total":number|null}`;

function prompt(names) {
  return `You read restaurant and delivery receipts, usually from Egypt, in Arabic or English.
Return ONLY a JSON object in exactly this shape:
${SHAPE}

Rules:
- Read EVERY food and drink line from top to bottom. Do not skip any line, including water (مياه), salads (سلطة), bread (عيش) and drinks.
- One entry per line. qty is the quantity on that line (default 1). line_total is the money printed on that line.
  unit_price = line_total / qty.
- "name" must be copied EXACTLY from this list of what the friends ordered, when the receipt line is the same dish
  (match across Arabic/English, spelling differences such as ة/ه and ا/ى, and abbreviations). If nothing in the list matches, use null.
  List: ${JSON.stringify(names)}
- subtotal: the food subtotal printed before service/tax (الإجمالي الفرعي / Subtotal), or null.
- Tax (VAT / ضريبة): if a percent is printed, put it in tax_percent. If only a money amount is printed, put it in tax_amount and leave tax_percent null.
- Service (خدمة / رسوم خدمة / service charge): same rule, service_percent or service_amount.
- delivery: delivery fee amount (توصيل / ديليفري), or null.
- total: the final total printed on the receipt, or null.
- Write numbers as plain numbers (convert Arabic digits). Careful: the Arabic-Indic ZERO "٠" is a small dot that sits at mid height, like a period. It is a digit, never a decimal point: "٣٨٠" = 380, "١٠٠٠" = 1000, "٢٤٠" = 240. The Arabic decimal separator is "٫" (or a comma), so "١٥٦٫٨٠" = 156.80. Egyptian menu prices are almost always whole pounds in the tens or hundreds, so a dish read as 38 or 29 is probably 380 or 290. Check that the items add up to the printed subtotal and fix any dropped zeros. Ignore anything that is not food, drink or one of these fees.
- If the photo is not a receipt or cannot be read, return {"items":[]}.`;
}

function n(v) {
  const x = typeof v === 'number' ? v : parseFloat(String(v ?? '').replace(/[٠-٩]/g, d => '٠١٢٣٤٥٦٧٨٩'.indexOf(d)).replace(/[^\d.]/g, ''));
  return isFinite(x) && x >= 0 ? Math.round(x * 100) / 100 : null;
}

async function post(key, model, payload, ms = CALL_LIMIT_MS) {
  const ctl = new AbortController(); const timer = setTimeout(() => ctl.abort(), Math.max(1000, ms));
  try {
    return await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`, {
      method: 'POST', headers: { 'content-type': 'application/json', 'x-goog-api-key': key }, body: JSON.stringify(payload), signal: ctl.signal
    });
  } finally { clearTimeout(timer); }
}

/* Which Gemini models can this key use? Model names change over time, so ask Google instead of guessing.
   Prefers fast "flash" models; remembers the one that worked. */
let MODELS = null, GOOD = null; const BUSY = new Map();
async function availableModels(key) {
  if (MODELS) return MODELS;
  try {
    const r = await fetch('https://generativelanguage.googleapis.com/v1beta/models?pageSize=200', { headers: { 'x-goog-api-key': key } });
    const j = await r.json();
    const names = (j.models || [])
      .filter(m => (m.supportedGenerationMethods || []).includes('generateContent'))
      .map(m => String(m.name || '').replace(/^models\//, ''))
      .filter(n => n && /gemini/i.test(n) && !/(tts|image|embed|audio|live|veo|imagen|aqa|learnlm|robotics|computer)/i.test(n));
    const score = n => (/flash/i.test(n) ? 0 : 2) + (/lite/i.test(n) ? 0.5 : 0) + (/(preview|exp)/i.test(n) ? 0.3 : 0);
    MODELS = names.sort((a, b) => score(a) - score(b));
  } catch (e) { console.error('list models failed', e && e.message); MODELS = []; }
  return MODELS;
}

async function callGemini(key, parts, deadline = Date.now() + TOTAL_LIMIT_MS) {
  const listed = await availableModels(key);
  const flash = listed.filter(n => /flash/i.test(n));
  // fast models first; "lite" ones answer in about a second and are rarely overloaded. Skip models that just said "busy".
  const busy = m => BUSY.has(m) && Date.now() - BUSY.get(m) < 120000;
  const lite = listed.filter(n => /flash-lite/i.test(n) && !/preview/i.test(n));
  const models = [...new Set([GOOD, process.env.GEMINI_MODEL, 'gemini-flash-lite-latest', 'gemini-3.5-flash-lite', ...lite, 'gemini-flash-latest', ...flash].filter(Boolean))]
    .filter(m => m !== 'gemini-2.5-flash' && !busy(m)).slice(0, 8);
  const gen = { responseMimeType: 'application/json', temperature: 0 };
  const variants = [{ ...gen, thinkingConfig: { thinkingBudget: 0 } }, { ...gen, thinkingConfig: { thinkingLevel: 'low' } }, gen]; // fastest first
  let r = null, status = 0;
  for (const model of models) {
    const left = () => deadline - Date.now();
    if (left() < 3000) { status = 504; r = null; break; }
    try {
      for (const g of variants) { r = await post(key, model, { contents: [{ parts }], generationConfig: g }, Math.min(CALL_LIMIT_MS, left())); if (r.status !== 400) break; }
    } catch (e) {
      status = e && e.name === 'AbortError' ? 504 : 503; r = null; console.error('gemini fetch failed', model, status);
      BUSY.set(model, Date.now()); if (GOOD === model) GOOD = null;
      if (left() > 8000) continue; // hung or failed: try the next model with the time that's left
      break;
    }
    status = r.status;
    if ([404, 429, 500, 503].includes(r.status)) { console.error('model unavailable', model, r.status); if (r.status !== 404) BUSY.set(model, Date.now()); if (GOOD === model) GOOD = null; continue; } // not available or overloaded: try the next one
    if (r.ok) GOOD = model;
    break;
  }
  if (!r || !r.ok) {
    if (r) console.error('gemini error', status, (await r.text().catch(() => '')).slice(0, 500));
    return { status: status || 503 };
  }
  try {
    const j = await r.json();
    const text = ((j.candidates && j.candidates[0] && j.candidates[0].content && j.candidates[0].content.parts) || [])
      .filter(p => !p.thought).map(p => p.text || '').join('').replace(/^```(json)?|```$/g, '').trim();
    return { status: 200, out: JSON.parse(text) };
  } catch (e) { console.error('gemini parse failed', e && e.message); return { status: 502 }; }
}

function clean(out, known) {
  const items = (Array.isArray(out && out.items) ? out.items : []).slice(0, 150).map(x => {
    const qty = Math.max(1, Math.round(n(x && x.qty) || 1));
    let unit = n(x && x.unit_price); const line = n(x && x.line_total);
    if (line && (!unit || Math.abs(unit * qty - line) > 0.05)) unit = Math.round((line / qty) * 100) / 100;
    return { receipt_name: String((x && x.receipt_name) || '').slice(0, 80), name: x && known.has(x.name) ? x.name : null, qty, unit_price: unit };
  }).filter(x => x.unit_price);
  return {
    items,
    subtotal: n(out && out.subtotal),
    tax_percent: n(out && out.tax_percent), tax_amount: n(out && out.tax_amount),
    service_percent: n(out && out.service_percent), service_amount: n(out && out.service_amount),
    delivery: n(out && out.delivery),
    total: n(out && out.total)
  };
}
const sumOf = r => Math.round(r.items.reduce((a, x) => a + x.unit_price * x.qty, 0) * 100) / 100;
function expectedFood(r) {
  if (r.subtotal) return r.subtotal;
  if (r.total) {
    const fixed = (r.delivery || 0) + (r.tax_percent ? 0 : r.tax_amount || 0) + (r.service_percent ? 0 : r.service_amount || 0);
    return Math.round(((r.total - fixed) / (1 + ((r.tax_percent || 0) + (r.service_percent || 0)) / 100)) * 100) / 100;
  }
  return null;
}
const gap = r => { const e = expectedFood(r); return e == null ? 0 : Math.abs(sumOf(r) - e); };

module.exports = async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  const key = process.env.GEMINI_API_KEY;
  if (req.method === 'GET' && /[?&]models=1/.test(req.url || '')) {
    // shows which Gemini model names this key can use (names only, nothing secret)
    if (!key) return res.status(200).json({ key: false });
    return res.status(200).json({ key: true, models: await availableModels(key), using: GOOD });
  }
  if (req.method === 'GET' && /[?&]test=1/.test(req.url || '')) {
    // tries a tiny text question on a few models at once: status, seconds, and Google's error text (no secrets)
    const list = ['gemini-flash-latest', 'gemini-3.8-flash', 'gemini-3.5-flash', 'gemini-2.5-flash', 'gemini-flash-lite-latest'];
    const one = async model => {
      const t = Date.now(); let st = 0, msg = '';
      for (const g of [{ thinkingConfig: { thinkingBudget: 0 } }, { thinkingConfig: { thinkingLevel: 'low' } }, {}]) {
        try {
          const r = await post(key, model, { contents: [{ parts: [{ text: 'Reply with the single word OK' }] }], generationConfig: g }, 20000);
          st = r.status; const txt = await r.text(); msg = r.ok ? 'ok' : (txt.match(/"message":\s*"([^"]{0,160})/) || [, txt.slice(0, 160)])[1];
          if (st !== 400) break;
        } catch (e) { st = e && e.name === 'AbortError' ? 'timeout' : 'fail'; msg = String(e && e.message || '').slice(0, 120); break; }
      }
      return { model, status: st, seconds: Math.round((Date.now() - t) / 100) / 10, msg };
    };
    return res.status(200).json(await Promise.all(list.map(one)));
  }
  if (req.method !== 'POST') return res.status(405).json({ error: 'POST only' });

  if (!key) return res.status(500).json({ error: 'قراءة الفاتورة مش متفعّلة دلوقتي، ضيف الأصناف بإيدك', code: 'nokey' });

  let body = req.body;
  if (typeof body === 'string') { try { body = JSON.parse(body || '{}'); } catch { body = {}; } }
  const { image, mime = 'image/jpeg' } = body || {};
  const names = Array.isArray(body && body.names)
    ? [...new Set(body.names.filter(s => typeof s === 'string').map(s => s.slice(0, 80)))].slice(0, 200)
    : [];

  if (typeof image !== 'string' || !image || image.length > MAX_IMAGE_CHARS || !/^[A-Za-z0-9+/=]+$/.test(image.slice(0, 200)))
    return res.status(400).json({ error: 'الصورة مش واضحة أو كبيرة أوي، جرّب تاني', code: 'image' });
  if (!/^image\/(jpeg|png|webp|heic|heif)$/.test(mime))
    return res.status(400).json({ error: 'نوع الصورة مش مدعوم', code: 'mime' });

  const known = new Set(names);
  const img = { inline_data: { mime_type: mime, data: image } };

  const t0 = Date.now(); const deadline = t0 + TOTAL_LIMIT_MS;
  const first = await callGemini(key, [{ text: prompt(names) }, img], deadline);
  if (first.status !== 200) {
    if (first.status === 503) return res.status(503).json({ error: 'Gemini عليه ضغط دلوقتي، جرّب كمان دقيقة أو ضيف الأصناف بإيدك', code: 'busy' });
    if (first.status === 429) return res.status(429).json({ error: 'الخدمة مشغولة دلوقتي، جرّب كمان دقيقة أو ضيف الأصناف بإيدك', code: 'busy' });
    if (first.status === 504) return res.status(504).json({ error: 'القراية أخدت وقت طويل. جرّب تاني، أو صوّر الفاتورة أقرب', code: 'slow-' + (GOOD || 'none') });
    if (first.status === 400 || first.status === 403) return res.status(502).json({ error: 'فيه مشكلة في مفتاح Gemini. اتأكد منه في إعدادات Vercel', code: 'key' + first.status });
    return res.status(502).json({ error: 'معرفناش نقرا الفاتورة دلوقتي، جرّب تاني أو ضيف الأصناف بإيدك', code: 'g' + first.status });
  }
  let best = clean(first.out, known); let rechecked = false;

  // Self-check: lines must add up to the printed subtotal. If not, and there's time, ask once more with the numbers.
  if (best.items.length && gap(best) > 1 && Date.now() - t0 < RECHECK_IF_UNDER_MS) {
    rechecked = true;
    const note = `You read this receipt before and got these lines: ${JSON.stringify(best.items.map(x => [x.receipt_name, x.qty, x.unit_price]))}.
They add up to ${sumOf(best)}, but the food subtotal on the receipt is ${expectedFood(best)}.
So a line is missing, duplicated, or has a wrong number. Re-read the WHOLE receipt line by line and return the corrected full JSON.

${prompt(names)}`;
    const second = await callGemini(key, [{ text: note }, img], deadline);
    if (second.status === 200) { const c = clean(second.out, known); if (c.items.length && gap(c) < gap(best)) best = c; }
  }

  return res.status(200).json({ ...best, sum: sumOf(best), expected: expectedFood(best), rechecked, ms: Date.now() - t0 });
};
