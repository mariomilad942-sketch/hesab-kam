// Vercel serverless function: reads a restaurant receipt photo with Google Gemini.
// The key lives only in Vercel's environment variables (GEMINI_API_KEY), never in the page.
// The photo is sent to Gemini to be read and is not stored anywhere by us.

const MAX_IMAGE_CHARS = 4_000_000; // ~3 MB of base64, under Vercel's 4.5 MB body limit

function prompt(names) {
  return `You read restaurant and delivery receipts, usually from Egypt, in Arabic or English.
Return ONLY a JSON object in exactly this shape:
{"items":[{"receipt_name":string,"name":string|null,"qty":number,"unit_price":number}],
 "tax_percent":number|null,"service_percent":number|null,"delivery":number|null,"total":number|null}

Rules:
- One entry per food or drink line on the receipt.
- unit_price is the price of ONE unit. If a line shows quantity and line total, divide.
- "name" must be copied EXACTLY from this list of what the friends ordered, when the receipt line is the same dish
  (match across Arabic/English, spelling differences and abbreviations). If nothing in the list matches, use null.
  List: ${JSON.stringify(names)}
- tax_percent: VAT / ضريبة as a percent of the food subtotal. If only an amount is printed, compute the percent.
- service_percent: service charge / خدمة as a percent of the food subtotal, computed the same way.
- delivery: delivery fee amount (توصيل / ديليفري), or null.
- total: the final total printed on the receipt, or null.
- Write numbers as plain numbers (convert Arabic digits). Ignore anything that is not food, drink or one of these fees.
- If the photo is not a receipt or cannot be read, return {"items":[],"tax_percent":null,"service_percent":null,"delivery":null,"total":null}.`;
}

function n(v) {
  const x = typeof v === 'number' ? v : parseFloat(String(v ?? '').replace(/[٠-٩]/g, d => '٠١٢٣٤٥٦٧٨٩'.indexOf(d)).replace(/[^\d.]/g, ''));
  return isFinite(x) && x >= 0 ? Math.round(x * 100) / 100 : null;
}

module.exports = async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  if (req.method !== 'POST') return res.status(405).json({ error: 'POST only' });

  const key = process.env.GEMINI_API_KEY;
  if (!key) return res.status(500).json({ error: 'قراءة الفاتورة مش متفعّلة دلوقتي، اكتب الأسعار بإيدك' });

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

  const models = [process.env.GEMINI_MODEL, 'gemini-flash-latest', 'gemini-2.5-flash'].filter(Boolean);
  const payload = {
    contents: [{ parts: [{ text: prompt(names) }, { inline_data: { mime_type: mime, data: image } }] }],
    generationConfig: { responseMimeType: 'application/json', temperature: 0 }
  };

  let r, lastStatus = 0;
  for (const model of models) {
    try {
      r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-goog-api-key': key },
        body: JSON.stringify(payload)
      });
    } catch { lastStatus = 503; r = null; continue; }
    lastStatus = r.status;
    if (r.status === 404) continue; // model name not available, try the next one
    break;
  }

  if (!r || !r.ok) {
    if (lastStatus === 429) return res.status(429).json({ error: 'الخدمة مشغولة دلوقتي، جرّب كمان دقيقة أو اكتب الأسعار بإيدك' });
    console.error('gemini error', lastStatus, r && (await r.text().catch(() => '')).slice(0, 500));
    return res.status(502).json({ error: 'معرفناش نقرا الفاتورة دلوقتي، اكتب الأسعار بإيدك' });
  }

  let out = {};
  try {
    const j = await r.json();
    const text = ((j.candidates && j.candidates[0] && j.candidates[0].content && j.candidates[0].content.parts) || [])
      .map(p => p.text || '').join('').replace(/^```(json)?|```$/g, '').trim();
    out = JSON.parse(text);
  } catch {
    return res.status(502).json({ error: 'معرفناش نقرا الفاتورة، جرّب صورة أوضح' });
  }

  const known = new Set(names);
  const items = (Array.isArray(out.items) ? out.items : []).slice(0, 100).map(x => ({
    receipt_name: String((x && x.receipt_name) || '').slice(0, 80),
    name: x && known.has(x.name) ? x.name : null,
    qty: n(x && x.qty) || 1,
    unit_price: n(x && x.unit_price)
  })).filter(x => x.unit_price);

  return res.status(200).json({
    items,
    tax_percent: n(out.tax_percent),
    service_percent: n(out.service_percent),
    delivery: n(out.delivery),
    total: n(out.total)
  });
};
