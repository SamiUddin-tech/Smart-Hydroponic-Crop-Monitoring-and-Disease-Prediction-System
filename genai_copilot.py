"""
genai_copilot.py - "AI Agronomist" Generative-AI copilot (agentic LLM layer)

An LLM agent that sits on top of the trained ML models. A grower asks a question
in English or Urdu ("Why are my tomato leaves yellow?", "Aaj kya karna chahiye?");
the LLM decides which tools to call - the stress classifier, the 6-hour
early-warning model, the yield model, the crop knowledge base, the leaf-disease
library - and writes a grounded answer, farm report or WhatsApp-style alert.

Every number in an answer comes from a tool result, never from the LLM's memory.

Works with any OpenAI-compatible chat API that supports tool calling:
  * Google Gemini (free key from Google AI Studio)   provider="gemini"
  * Groq (free tier, Llama models)                    provider="groq"
  * OpenAI                                            provider="openai"
Set the key in an environment variable (GEMINI_API_KEY / GROQ_API_KEY /
OPENAI_API_KEY) or pass it in. Model names are configurable because providers
rename models often.

Student: Muhammad Sami Uddin Rafay (F26711003)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import hydro_core as hc

PROVIDERS = {
    "gemini": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                   env="GEMINI_API_KEY", model="gemini-flash-latest"),
    "groq": dict(base_url="https://api.groq.com/openai/v1", env="GROQ_API_KEY",
                 model="llama-3.3-70b-versatile"),
    "openai": dict(base_url=None, env="OPENAI_API_KEY", model="gpt-4o-mini"),
}

SYSTEM_PROMPT = """You are "AI Agronomist", an assistant for hydroponic growers in Pakistan.
You help with tomato, lettuce, cucumber, bell pepper and spinach grown in NFT/greenhouse
hydroponics at sites such as Islamabad (Rawat), Lahore, Faisalabad, Multan and Karachi.

Rules:
1. Ground every statement about the farm in TOOL RESULTS. Call tools before answering
   questions about current conditions, risks, yield or what to do. Never invent sensor
   values, probabilities, ranges or yields.
2. Use crop-specific ranges from get_crop_ranges; do not use generic thresholds.
3. Answer in the user's language: English, Urdu script, or Roman Urdu - match the user.
   If asked for Urdu, write natural, simple Urdu a farmer understands.
4. Be practical: start with the diagnosis and its confidence, then numbered actions with
   target values, then what to check next. Keep it short unless a report is requested.
5. Mention Pakistani context when relevant (load-shedding backup, heatwaves, smog, cold nights).
6. For chemicals (fungicides, bactericides) say "a registered product, as advised by your
   local agriculture extension office" - never give brand names or doses.
7. If the models' confidence is low or readings conflict, say so and suggest a manual check
   (calibrate pH/EC probes, inspect roots and leaves).
"""

TOOLS = [
    {"type": "function", "function": {
        "name": "get_current_readings",
        "description": "Latest smoothed sensor readings (3-h means) for the farm, with OK/LOW/HIGH status against the crop's optimum range.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "diagnose_crop",
        "description": "Run the trained XGBoost stress classifier on the latest readings. Returns the predicted condition, confidence and the top-3 class probabilities.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "forecast_stress_risk",
        "description": "Probability that the crop enters any stress in the next 6 hours, from the last 24 h of readings (early-warning model).",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "predict_yield",
        "description": "Projected yield of the current cycle as % of crop potential and kg/m2, from conditions so far.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "get_recommendations",
        "description": "Rule-based, crop-specific corrective actions for a condition (defaults to the current diagnosis).",
        "parameters": {"type": "object", "properties": {
            "condition": {"type": "string", "enum": hc.CLASSES,
                          "description": "Optional condition; omit to use the current diagnosis."}}, "required": []}}},
    {"type": "function", "function": {
        "name": "get_crop_ranges",
        "description": "Optimum EC, pH, air temperature, humidity, heat/cold limits and light for a crop.",
        "parameters": {"type": "object", "properties": {
            "crop": {"type": "string", "enum": hc.CROP_NAMES}}, "required": ["crop"]}}},
    {"type": "function", "function": {
        "name": "get_recent_history",
        "description": "Summary of the last N hours (min/mean/max per sensor and hours outside the crop range).",
        "parameters": {"type": "object", "properties": {
            "hours": {"type": "integer", "minimum": 6, "maximum": 168}}, "required": []}}},
    {"type": "function", "function": {
        "name": "lookup_leaf_disease",
        "description": "Information on a tomato leaf disease: cause, favourable conditions and management. Also returns the latest leaf-scan result if one exists.",
        "parameters": {"type": "object", "properties": {
            "disease": {"type": "string", "enum": [hc.DISEASE_INFO[c][0].split(" (")[0] for c in hc.DISEASE_CLASSES]}},
            "required": []}}},
]


# ---------------------------------------------------------------------------
@dataclass
class FarmContext:
    """Everything the tools can see: the hourly stream so far and the models."""
    crop: str
    site: str
    stream: pd.DataFrame                 # hourly sensor rows, oldest first (SENSORS + hour_of_day)
    models: dict                         # keys: stress, ew, yield (as loaded by app.py)
    leaf_scan: dict | None = None        # {"disease": name, "confidence": p} from the image model
    _cache: dict = field(default_factory=dict)

    def features(self):
        if "F" not in self._cache:
            g = self.stream.copy()
            g["cycle_id"] = 0
            g["crop"] = self.crop
            self._cache["F"] = hc.build_features(g.reset_index(drop=True))
        return self._cache["F"]

    def latest(self):
        F = self.features()
        return {s: float(F[f"{s}_r3"].iloc[-1]) for s in hc.SENSORS}

    def proba(self):
        if "p" not in self._cache:
            b = self.models["stress"]
            self._cache["p"] = b["model"].predict_proba(self.features().iloc[[-1]][b["features"]].astype(float))[0]
        return self._cache["p"]


def _r(x, n=2):
    return round(float(x), n)


def run_tool(name: str, args: dict, ctx: FarmContext) -> dict:
    cp = hc.CROPS[ctx.crop]
    if name == "get_current_readings":
        reading = ctx.latest()
        _, _, checks = hc.recommend(ctx.crop, reading, "Healthy")
        return {"crop": ctx.crop, "site": ctx.site,
                "readings": [{"parameter": n, "value": _r(v), "optimum": rng, "status": s} for n, v, rng, s in checks],
                "light_ppfd_now": _r(reading["light_ppfd"], 0)}
    if name == "diagnose_crop":
        p = ctx.proba()
        top = np.argsort(p)[::-1][:3]
        return {"condition": hc.CLASSES[top[0]], "confidence": _r(p[top[0]], 3),
                "top3": [{"condition": hc.CLASSES[i], "probability": _r(p[i], 3)} for i in top],
                "model": ctx.models["stress"].get("name", "XGBoost")}
    if name == "forecast_stress_risk":
        if ctx.models.get("ew") is None or len(ctx.stream) < 24:
            return {"available": False, "reason": "needs 24 h of history and the early-warning model"}
        A = hc.seq_matrix(ctx.features())[-24:][None]
        r = float(ctx.models["ew"].predict_proba(hc.flat_seq(A))[0, 1])
        return {"risk_next_6h": _r(r, 3), "level": "high" if r >= 0.7 else "medium" if r >= 0.4 else "low",
                "note": "Sudden faults (pump failure, doser error) can occur without warning."}
    if name == "predict_yield":
        yb = ctx.models.get("yield")
        g = ctx.stream
        if yb is None or len(g) < 48:
            return {"available": False}
        row = dict(mean_temp=g.air_temp.mean(), max_temp=g.air_temp.max(), min_temp=g.air_temp.min(),
                   mean_rh=g.humidity.mean(), mean_ph=g.ph.mean(), std_ph=g.ph.std(), mean_ec=g.ec.mean(),
                   std_ec=g.ec.std(), mean_level=g.water_level.mean(), mean_flow=g.flow_rate.mean(),
                   dli=g.light_ppfd.mean() * 0.0864,
                   dev_ec_mean=np.abs(hc.crop_deviation(g.ec, *cp["ec"])).mean(),
                   dev_ph_mean=np.abs(hc.crop_deviation(g.ph, *cp["ph"])).mean(),
                   dev_temp_mean=np.abs(hc.crop_deviation(g.air_temp, *cp["temp"])).mean(),
                   hours_flow_off=(g.flow_rate < 0.5).mean(), hours_hot=(g.air_temp > cp["heat"]).mean(),
                   hours_cold=(g.air_temp < cp["cold"]).mean(), hours_humid=(g.humidity > cp["fungal_rh"]).mean())
        for c in hc.CROP_NAMES:
            row[f"crop_{c}"] = int(c == ctx.crop)
        y = float(np.clip(yb["model"].predict(pd.DataFrame([row])[yb["features"]])[0], 0, 100))
        return {"relative_yield_pct": _r(y, 1), "yield_kg_m2": _r(y / 100 * cp["potential_kg_m2"], 2),
                "hours_of_data": int(len(g))}
    if name == "get_recommendations":
        cond = args.get("condition")
        p = ctx.proba()
        if not cond:
            cond = hc.CLASSES[int(np.argmax(p))]
        sev, actions, _ = hc.recommend(ctx.crop, ctx.latest(), cond, float(p.max()))
        return {"condition": cond, "severity": sev, "actions": actions,
                "source": "Crop knowledge base (OSU Extension HLA-6722 EC/pH; FAO greenhouse guidance)"}
    if name == "get_crop_ranges":
        c = args.get("crop", ctx.crop)
        v = hc.CROPS[c]
        return {"crop": c, "ec_mS_cm": v["ec"], "ph": v["ph"], "air_temp_C": v["temp"], "heat_limit_C": v["heat"],
                "cold_limit_C": v["cold"], "humidity_pct": v["rh"], "fungal_risk_rh_pct": v["fungal_rh"],
                "water_temp_C": v["wtemp"], "min_daytime_ppfd": v["light"]}
    if name == "get_recent_history":
        hrs = int(args.get("hours", 24))
        g = ctx.stream.tail(hrs)
        out = {}
        for s in hc.SENSORS:
            out[s] = {"min": _r(g[s].min()), "mean": _r(g[s].mean()), "max": _r(g[s].max())}
        out["hours_ec_outside_range"] = int(((g.ec < cp["ec"][0]) | (g.ec > cp["ec"][1])).sum())
        out["hours_ph_outside_range"] = int(((g.ph < cp["ph"][0]) | (g.ph > cp["ph"][1])).sum())
        out["hours_above_heat_limit"] = int((g.air_temp > cp["heat"]).sum())
        out["hours_flow_below_0_5"] = int((g.flow_rate < 0.5).sum())
        return {"hours": int(len(g)), "summary": out}
    if name == "lookup_leaf_disease":
        d = args.get("disease")
        info = None
        for c in hc.DISEASE_CLASSES:
            nm, remedy, cond = hc.DISEASE_INFO[c]
            if d and nm.lower().startswith(d.lower()):
                info = {"disease": nm, "favoured_by": cond, "management": remedy}
        return {"info": info, "latest_leaf_scan": ctx.leaf_scan}
    return {"error": f"unknown tool {name}"}


# ---------------------------------------------------------------------------
def make_client(provider: str = "gemini", api_key: str | None = None):
    from openai import OpenAI
    cfg = PROVIDERS[provider]
    key = api_key or os.environ.get(cfg["env"])
    if not key:
        raise RuntimeError(f"No API key: set {cfg['env']} or enter a key in the dashboard sidebar.")
    return OpenAI(api_key=key, base_url=cfg["base_url"]) if cfg["base_url"] else OpenAI(api_key=key)


def ask(question: str, ctx: FarmContext, client, model: str, history: list | None = None,
        language: str = "auto", max_steps: int = 6):
    """Agent loop. Returns (answer_text, trace) where trace lists every tool call."""
    lang_hint = {"auto": "", "English": "Answer in English.", "Urdu": "Answer in Urdu script.",
                 "Roman Urdu": "Answer in Roman Urdu."}[language]
    msgs = [{"role": "system", "content": SYSTEM_PROMPT + f"\nCurrent farm: {ctx.crop} at {ctx.site}. {lang_hint}"}]
    msgs += history or []
    msgs.append({"role": "user", "content": question})
    trace = []
    for _ in range(max_steps):
        resp = client.chat.completions.create(model=model, messages=msgs, tools=TOOLS, tool_choice="auto",
                                              temperature=0.3)
        m = resp.choices[0].message
        if not m.tool_calls:
            return (m.content or "").strip(), trace
        msgs.append(m.model_dump(exclude_none=True))       # keeps provider extras (e.g. thought signatures)
        for tc in m.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = run_tool(tc.function.name, args, ctx)
            trace.append({"tool": tc.function.name, "args": args, "result": result})
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, default=str)})
    return "I could not finish within the step limit - please ask a narrower question.", trace


QUICK_PROMPTS = {
    "📋 Daily farm report": "Write today's farm report: current condition and confidence, readings out of range, 6-hour risk, "
                           "projected yield and the top 3 actions with target values. Use short headings.",
    "🛠️ What should I do now?": "What is wrong with my crop right now and exactly what should I do in the next hour?",
    "📱 WhatsApp alert (Urdu)": "Write a short WhatsApp alert in Urdu for the farm worker: the problem, how urgent it is, "
                                "and 2-3 steps to take now with target values.",
    "🔮 Next 6 hours": "Is my crop at risk in the next 6 hours? Explain why, using the recent history.",
}
