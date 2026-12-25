// Vercel serverless function: reads a restaurant receipt photo with Google Gemini.
// The key lives only in Vercel's environment variables (GEMINI_API_KEY), never in the page.
// The photo is sent to Gemini to be read and is not stored anywhere by us.
// Self-check: if the lines don't add up to the printed subtotal, Gemini is asked once more to re-read.

const MAX_IMAGE_CHARS = 4_000_000; // ~3 MB of base64, under Vercel's 4.5 MB body limit
const SHAPE = `{"items":[{"receipt_name":string,"name":string|null,"qty":number,"unit_price":number,"line_total":number}],
 "subtotal":number|null,"tax_percent":number|null,"service_percent":number|null,"delivery":number|null,"total":number|null}`;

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
- tax_percent: VAT / ضريبة as a percent of the food subtotal. If only an amount is printed, compute the percent.
- service_percent: service charge / خدمة as a percent of the food subtotal, computed the same way.
- delivery: delivery fee amount (توصيل / ديليفري), or null.
- total: the final total printed on the receipt, or null.
- Write numbers as plain numbers (convert Arabic digits). Ignore anything that is not food, drink or one of these fees.
- If the photo is not a receipt or cannot be read, return {"items":[],"subtotal":null,"tax_percent":null,"service_percent":null,"delivery":null,"total":null}.`;
}

function n(v) {
  const x = typeof v === 'number' ? v : parseFloat(String(v ?? '').replace(/[٠-٩]/g, d => '٠١٢٣٤٥٦٧٨٩'.indexOf(d)).replace(/[^\d.]/g, ''));
  return isFinite(x) && x >= 0 ? Math.round(x * 100) / 100 : null;
}

async function callGemini(key, parts) {
  const models = [process.env.GEMINI_MODEL, 'gemini-flash-latest', 'gemini-2.5-flash'].filter(Boolean);
  const payload = { contents: [{ parts }], generationConfig: { responseMimeType: 'application/json', temperature: 0 } };
  let r, status = 0;
  for (const model of models) {
    try {
      r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`, {
        method: 'POST', headers: { 'content-type': 'application/json', 'x-goog-api-key': key }, body: JSON.stringify(payload)
      });
    } catch { status = 503; r = null; continue; }
    status = r.status;
    if (r.status === 404) continue; // model name not available, try the next one
    break;
  }
  if (!r || !r.ok) {
    if (r) console.error('gemini error', status, (await r.text().catch(() => '')).slice(0, 500));
    return { status: status || 503 };
  }
  try {
    const j = await r.json();
    const text = ((j.candidates && j.candidates[0] && j.candidates[0].content && j.candidates[0].content.parts) || [])
      .map(p => p.text || '').join('').replace(/^```(json)?|```$/g, '').trim();
    return { status: 200, out: JSON.parse(text) };
  } catch { return { status: 502 }; }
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
    tax_percent: n(out && out.tax_percent),
    service_percent: n(out && out.service_percent),
    delivery: n(out && out.delivery),
    total: n(out && out.total)
  };
}
const sumOf = r => Math.round(r.items.reduce((a, x) => a + x.unit_price * x.qty, 0) * 100) / 100;
function expectedFood(r) {
  if (r.subtotal) return r.subtotal;
  if (r.total) return Math.round(((r.total - (r.delivery || 0)) / (1 + ((r.tax_percent || 0) + (r.service_percent || 0)) / 100)) * 100) / 100;
  return null;
}
const gap = r => { const e = expectedFood(r); return e == null ? 0 : Math.abs(sumOf(r) - e); };

module.exports = async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  if (req.method !== 'POST') return res.status(405).json({ error: 'POST only' });

  const key = process.env.GEMINI_API_KEY;
  if (!key) return res.status(500).json({ error: 'قراءة الفاتورة مش متفعّلة دلوقتي، ضيف الأصناف بإيدك' });

  let body = req.body;
  if (typeof body === 'string') { try { body = JSON.parse(body || '{}'); } catch { body = {}; } }
  const { image, mime = 'image/jpeg' } = body || {};
  const names = Array.isArray(body && body.names)
    ? [...new Set(body.names.filter(s => typeof s === 'string').map(s => s.slice(0, 80)))].slice(0, 200)
    : [];

  if (typeof image !== 'string' || !image || image.length > MAX_IMAGE_CHARS || !/^[A-Za-z0-9+/=]+$/.test(image.slice(0, 200)))
    return res.status(400).json({ error: 'الصورة مش واضحة أو كبيرة أوي، جرّب تاني' });
  if (!/^image\/(jpeg|png|webp|heic|heif)$/.test(mime))
    return res.status(400).json({ error: 'نوع الصورة مش مدعوم' });

  const known = new Set(names);
  const img = { inline_data: { mime_type: mime, data: image } };

  const t0 = Date.now();
  const first = await callGemini(key, [{ text: prompt(names) }, img]);
  if (first.status !== 200) {
    if (first.status === 429) return res.status(429).json({ error: 'الخدمة مشغولة دلوقتي، جرّب كمان دقيقة أو ضيف الأصناف بإيدك' });
    return res.status(502).json({ error: 'معرفناش نقرا الفاتورة دلوقتي، جرّب صورة أوضح أو ضيف الأصناف بإيدك' });
  }
  let best = clean(first.out, known); let rechecked = false;

  // Self-check: lines must add up to the printed subtotal. If not, ask once more with the numbers.
  if (best.items.length && gap(best) > 1 && Date.now() - t0 < 25000) {
    rechecked = true;
    const note = `You read this receipt before and got these lines: ${JSON.stringify(best.items.map(x => [x.receipt_name, x.qty, x.unit_price]))}.
They add up to ${sumOf(best)}, but the food subtotal on the receipt is ${expectedFood(best)}.
So a line is missing, duplicated, or has a wrong number. Re-read the WHOLE receipt line by line and return the corrected full JSON.

${prompt(names)}`;
    const second = await callGemini(key, [{ text: note }, img]);
    if (second.status === 200) { const c = clean(second.out, known); if (c.items.length && gap(c) < gap(best)) best = c; }
  }

  return res.status(200).json({ ...best, sum: sumOf(best), expected: expectedFood(best), rechecked });
};
