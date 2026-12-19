"""
app.py - Smart Hydroponic Crop Monitoring Dashboard (Streamlit prototype)

Project : ML-Based Smart Hydroponic Crop Monitoring and Disease Prediction
          System for Pakistan
Student : Muhammad Sami Uddin Rafay (F26711003) - Machine Learning for Engineers

Run (after `python hydroponic_ml_project.py` has produced ./outputs):
    streamlit run app.py
"""
import json
import os

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import hydro_core as hc
import genai_copilot as gc

OUT = "outputs"
st.set_page_config(page_title="Smart Hydroponic Monitor - Pakistan", page_icon="🌱", layout="wide")

STATUS_COLOUR = {"OK": "#2d6a4f", "LOW": "#e76f51", "HIGH": "#bc4749"}
SEV_COLOUR = {"None": "#2d6a4f", "Low": "#e9c46a", "Medium": "#f4a261", "High": "#bc4749"}


# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    m = {"stress": joblib.load(f"{OUT}/models/stress_classifier.joblib")}
    for k, f in [("ew", "early_warning_rf.joblib"), ("yield", "yield_model.joblib")]:
        p = f"{OUT}/models/{f}"
        m[k] = joblib.load(p) if os.path.exists(p) else None
    m["leaf"] = None
    p = f"{OUT}/models/leaf_disease_mobilenetv2.keras"
    if os.path.exists(p):
        try:
            import tensorflow as tf
            m["leaf"] = tf.keras.models.load_model(p)
        except Exception as e:  # TensorFlow optional for the sensor dashboard
            m["leaf_err"] = str(e)
    m["metrics"] = json.load(open(f"{OUT}/metrics.json")) if os.path.exists(f"{OUT}/metrics.json") else {}
    return m


@st.cache_data
def load_streams():
    return pd.read_csv(f"{OUT}/data/dashboard_demo_streams.csv")


def predict_stream(g: pd.DataFrame, models):
    """g: hourly sensor history of one crop (oldest first). Returns latest
    engineered features, class probabilities and 6-h risk."""
    g = g.copy()
    g["cycle_id"] = 0
    F = hc.build_features(g.reset_index(drop=True))
    b = models["stress"]
    last = F.iloc[[-1]][b["features"]].astype(float)
    proba = b["model"].predict_proba(last)[0]
    risk = None
    if models["ew"] is not None and len(F) >= 24:
        A = hc.seq_matrix(F)[-24:][None]
        risk = float(models["ew"].predict_proba(hc.flat_seq(A))[0, 1])
    return F, proba, risk


def projected_yield(g: pd.DataFrame, crop, models):
    if models["yield"] is None or len(g) < 48:
        return None
    cp = hc.CROPS[crop]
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
        row[f"crop_{c}"] = int(c == crop)
    yb = models["yield"]
    return float(np.clip(yb["model"].predict(pd.DataFrame([row])[yb["features"]])[0], 0, 100))


def trend_chart(g, col, lo, hi, title):
    d = g[["t", col]].rename(columns={col: "value"})
    band = alt.Chart(pd.DataFrame({"lo": [lo], "hi": [hi]})).mark_rect(opacity=0.18, color="#90be6d").encode(
        y="lo:Q", y2="hi:Q")
    line = alt.Chart(d).mark_line(color="#264653", strokeWidth=1.6).encode(
        x=alt.X("t:Q", title="hours"), y=alt.Y("value:Q", title=title, scale=alt.Scale(zero=False)))
    return (band + line).properties(height=150)


# ---------------------------------------------------------------------------
models = load_models()
st.markdown("""
<style>
.block-container{padding-top:1.4rem}
.kpi{border-radius:10px;padding:14px 16px;background:#f6f8f5;border:1px solid #dfe7dc}
.kpi .lab{font-size:.78rem;color:#5b6b5e;text-transform:uppercase;letter-spacing:.04em}
.kpi .val{font-size:1.45rem;font-weight:700;margin-top:2px}
.chip{display:inline-block;padding:2px 9px;border-radius:10px;color:#fff;font-size:.75rem;font-weight:600}
</style>""", unsafe_allow_html=True)

st.title("🌱 Smart Hydroponic Monitor")
st.caption("Crop monitoring & disease prediction for Pakistani hydroponic farms · Machine Learning for Engineers · Muhammad Sami Uddin Rafay (F26711003) · "
           "educational prototype")

with st.sidebar:
    st.header("Farm setup")
    mode = st.radio("Data source", ["Replay farm sensor stream", "Manual sensor entry"])
    if mode == "Replay farm sensor stream":
        streams = load_streams()
        opts = streams.groupby("cycle_id").agg(crop=("crop", "first"), site=("site", "first"),
                                               m=("start_month", "first")).reset_index()
        lab = [f"{r.crop} · {r.site} · month {r.m}" for r in opts.itertuples()]
        i = st.selectbox("Farm stream", range(len(opts)), format_func=lambda k: lab[k])
        cid = opts.cycle_id[i]
        crop = opts.crop[i]
        site = opts.site[i]
        g_all = streams[streams.cycle_id == cid].reset_index(drop=True)
        # default: a moment inside the first sustained (>= 8 h) stress episode, for demonstration
        bad = (g_all.label != "Healthy").astype(int).to_numpy()
        run = np.convolve(bad, np.ones(8, dtype=int), "valid")
        starts = np.where((run == 8) & (np.arange(len(run)) > 24 * 4))[0]
        default_t = int(starts[0]) + 6 if len(starts) else 24 * 12
        t = st.slider("Monitoring hour", 24, len(g_all) - 1, min(len(g_all) - 1, default_t), step=1)
        g = g_all.iloc[:t + 1].copy()
        st.caption(f"Day {t // 24 + 1}, {t % 24:02d}:00 · injected event: **{g.fault.iloc[-1]}**")
    else:
        crop = st.selectbox("Crop", hc.CROP_NAMES)
        site = st.selectbox("Site", hc.SITE_NAMES)
        cp = hc.CROPS[crop]
        vals = dict(
            air_temp=st.slider("Air temperature (°C)", 0.0, 48.0, float(np.mean(cp["temp"]))),
            humidity=st.slider("Relative humidity (%)", 20.0, 100.0, float(np.mean(cp["rh"]))),
            water_temp=st.slider("Water temperature (°C)", 5.0, 38.0, float(np.mean(cp["wtemp"]))),
            ph=st.slider("pH", 3.5, 9.0, float(np.mean(cp["ph"])), 0.05),
            ec=st.slider("EC (mS/cm)", 0.0, 7.0, float(np.mean(cp["ec"])), 0.05),
            water_level=st.slider("Reservoir level (%)", 0.0, 100.0, 85.0),
            flow_rate=st.slider("Flow rate (L/min)", 0.0, 2.5, 1.5, 0.05),
            light_ppfd=st.slider("Daytime light PPFD (µmol/m²/s)", 0.0, 1200.0, float(cp["light"] * 1.4)))
        hod = np.arange(48) % 24
        sun = np.clip(np.sin(np.pi * (hod - 6) / 12), 0, None)
        g = pd.DataFrame({k: np.full(48, v, dtype=float) for k, v in vals.items()})
        g["light_ppfd"] = vals["light_ppfd"] * sun * 1.57
        g["hour_of_day"] = hod
        g["crop"], g["site"] = crop, site
        st.caption("Values are held for 48 h so duration-based features see a steady condition.")

with st.sidebar:
    st.divider()
    st.header("AI Agronomist (GenAI)")
    provider = st.selectbox("LLM provider", list(gc.PROVIDERS), help="Gemini and Groq offer free API keys.")
    env_key = os.environ.get(gc.PROVIDERS[provider]["env"], "")
    api_key = st.text_input("API key", type="password", value="", placeholder="uses env variable if empty") or env_key
    llm_model = st.text_input("Model", value=gc.PROVIDERS[provider]["model"])

F, proba, risk = predict_stream(g, models)
cp = hc.CROPS[crop]
pred_i = int(np.argmax(proba))
pred = hc.CLASSES[pred_i]
latest = {s: float(F[f"{s}_r3"].iloc[-1]) for s in hc.SENSORS}
sev, actions, checks = hc.recommend(crop, latest, pred, float(proba.max()))
yld = projected_yield(g, crop, models)

c1, c2, c3, c4 = st.columns(4)
col = "#2d6a4f" if pred == "Healthy" else SEV_COLOUR[sev]
c1.markdown(f"<div class='kpi'><div class='lab'>Crop health</div><div class='val' style='color:{col}'>{pred}</div>"
            f"<div>confidence {proba.max() * 100:.0f}%</div></div>", unsafe_allow_html=True)
c2.markdown(f"<div class='kpi'><div class='lab'>Severity</div><div class='val' style='color:{SEV_COLOUR[sev]}'>{sev}</div>"
            f"<div>{crop} · {site}</div></div>", unsafe_allow_html=True)
rtxt = "n/a" if risk is None else f"{risk * 100:.0f}%"
rcol = "#2d6a4f" if (risk or 0) < 0.4 else "#f4a261" if risk < 0.7 else "#bc4749"
c3.markdown(f"<div class='kpi'><div class='lab'>Stress risk next 6 h</div><div class='val' style='color:{rcol}'>{rtxt}</div>"
            f"<div>early-warning model</div></div>", unsafe_allow_html=True)
c4.markdown(f"<div class='kpi'><div class='lab'>Projected yield</div><div class='val'>"
            f"{'n/a' if yld is None else f'{yld:.0f}% of potential'}</div>"
            f"<div>{'' if yld is None else f'≈ {yld / 100 * cp['potential_kg_m2']:.1f} kg/m²'}</div></div>",
            unsafe_allow_html=True)

tab0, tab1, tab2, tab3, tab4 = st.tabs(["🤖 AI Agronomist (GenAI)", "📊 Monitoring", "🛠️ Recommendations",
                                        "🍃 Leaf disease scan", "📈 Model performance"])

with tab1:
    left, right = st.columns([1.05, 1])
    with left:
        st.subheader("Current conditions vs crop optimum")
        rows = []
        for name, val, rng_, stt in checks:
            rows.append(f"<tr><td>{name}</td><td><b>{val:.2f}</b></td><td>{rng_}</td>"
                        f"<td><span class='chip' style='background:{STATUS_COLOUR[stt]}'>{stt}</span></td></tr>")
        st.markdown("<table style='width:100%'><tr><th>Parameter</th><th>Reading</th><th>Optimum</th><th>Status</th></tr>"
                    + "".join(rows) + "</table>", unsafe_allow_html=True)
        st.subheader("Predicted problem probabilities")
        short = {"High humidity / fungal risk": "High humidity", "Nutrient deficiency (low EC)": "Low EC (deficiency)",
                 "Nutrient excess (high EC)": "High EC (excess)"}
        names = [short.get(c, c) for c in hc.CLASSES]
        pdf = pd.DataFrame({"class": names, "p": proba, "top": [c == pred for c in hc.CLASSES]})
        st.altair_chart(alt.Chart(pdf).mark_bar().encode(
            x=alt.X("p:Q", title="probability", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("class:N", sort=names, title=None, axis=alt.Axis(labelLimit=200)),
            color=alt.condition(alt.datum.top, alt.value("#2d6a4f"), alt.value("#b7c9b3"))
        ).properties(height=300), use_container_width=True)
    with right:
        st.subheader("Last 72 hours")
        h = g.tail(72).copy()
        h["t"] = np.arange(-len(h) + 1, 1)
        st.altair_chart(trend_chart(h, "air_temp", *cp["temp"], "Air temp °C"), use_container_width=True)
        st.altair_chart(trend_chart(h, "humidity", *cp["rh"], "RH %"), use_container_width=True)
        st.altair_chart(trend_chart(h, "ec", *cp["ec"], "EC mS/cm"), use_container_width=True)
        st.altair_chart(trend_chart(h, "ph", *cp["ph"], "pH"), use_container_width=True)

with tab2:
    st.subheader(f"Recommended actions - {pred}")
    st.markdown(f"<span class='chip' style='background:{SEV_COLOUR[sev]}'>Severity: {sev}</span>", unsafe_allow_html=True)
    for i, a in enumerate(actions, 1):
        st.markdown(f"**{i}.** {a}")
    off = [c for c in checks if c[3] != "OK"]
    if off and pred == "Healthy":
        st.info("Some readings are outside the optimum band but not yet long enough to stress the crop. "
                "Watch: " + ", ".join(f"{c[0]} ({c[3]})" for c in off))
    st.caption("Targets come from the crop knowledge base (OSU Extension HLA-6722 for EC/pH; FAO / extension "
               "guidance for climate). Validate with a local agriculture extension officer before acting.")

with tab3:
    st.subheader("Leaf image disease detection (tomato)")
    if models["leaf"] is None:
        st.warning("Leaf model not found - run the pipeline with images to enable this tab.")
    else:
        up = st.file_uploader("Upload a leaf photo (JPG/PNG)", type=["jpg", "jpeg", "png"])
        sample_dir = "sample_leaves"
        samples = sorted(os.listdir(sample_dir)) if os.path.isdir(sample_dir) else []
        choice = st.selectbox("...or choose a sample image", ["-"] + samples) if samples else "-"
        img = None
        if up is not None:
            from PIL import Image
            img = np.array(Image.open(up).convert("RGB"))
        elif choice != "-":
            from PIL import Image
            img = np.array(Image.open(os.path.join(sample_dir, choice)).convert("RGB"))
        if img is not None:
            import cv2
            x = cv2.resize(img, (160, 160))[None].astype("float32")
            pr = models["leaf"].predict(x, verbose=0)[0]
            k = int(pr.argmax())
            name, remedy, cond = hc.DISEASE_INFO[hc.DISEASE_CLASSES[k]]
            a, b = st.columns([1, 1.6])
            a.image(img, caption="input", use_container_width=True)
            b.markdown(f"### {name}\nconfidence **{pr[k] * 100:.1f}%**")
            st.session_state["leaf_scan"] = {"disease": name, "confidence": round(float(pr[k]), 3)}
            b.markdown(f"**Favoured by:** {cond}")
            b.markdown(f"**Management:** {remedy}")
            if "Leaf_Mold" in hc.DISEASE_CLASSES[k] or "Late_blight" in hc.DISEASE_CLASSES[k]:
                b.warning(f"Sensor link: current humidity is {latest['humidity']:.0f}% "
                          f"(fungal-risk limit for {crop}: {cp['fungal_rh']:.0f}%).")
            top = pd.DataFrame({"disease": [hc.DISEASE_INFO[c][0].split(' (')[0] for c in hc.DISEASE_CLASSES], "p": pr})
            b.altair_chart(alt.Chart(top).mark_bar(color="#457b9d").encode(
                x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("disease:N", sort="-x", title=None)
            ).properties(height=200), use_container_width=True)

with tab0:
    st.subheader("🤖 AI Agronomist - ask about your farm in English or Urdu")
    st.caption("A Generative-AI agent: the LLM calls the trained ML models (diagnosis, 6-h risk, yield) and the crop "
               "knowledge base as tools, then writes a grounded answer. Numbers always come from the tools.")
    lang = st.radio("Answer language", ["auto", "English", "Urdu", "Roman Urdu"], horizontal=True)
    cols = st.columns(len(gc.QUICK_PROMPTS))
    quick = None
    for c_, (lab_, q_) in zip(cols, gc.QUICK_PROMPTS.items()):
        if c_.button(lab_, use_container_width=True):
            quick = q_
    hist = st.session_state.setdefault("chat", [])
    for m in hist:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("e.g. Meri lettuce ke patte peele kyun ho rahe hain? / Why is my EC dropping?") or quick
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        if not api_key:
            with st.chat_message("assistant"):
                st.warning(f"Add an API key in the sidebar (or set {gc.PROVIDERS[provider]['env']}) to use the AI Agronomist. "
                           "A free Gemini key is available from Google AI Studio.")
        else:
            ctx = gc.FarmContext(crop=crop, site=site, stream=g, models=models,
                                 leaf_scan=st.session_state.get("leaf_scan"))
            with st.chat_message("assistant"):
                with st.spinner("Thinking - calling farm models..."):
                    try:
                        client = gc.make_client(provider, api_key)
                        ans, trace = gc.ask(q, ctx, client, llm_model, history=hist[-6:], language=lang)
                    except Exception as e:  # show API errors (bad key, model name) to the user
                        ans, trace = f"LLM request failed: `{e}`", []
                st.markdown(ans)
                if trace:
                    with st.expander(f"🔧 Agent used {len(trace)} tool call(s)"):
                        for t_ in trace:
                            st.markdown(f"**{t_['tool']}** `{json.dumps(t_['args'])}`")
                            st.json(t_["result"], expanded=False)
            hist += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]

with tab4:
    mt = models["metrics"]
    if mt:
        st.subheader("Crop-stress classifiers (unseen growing cycles)")
        st.dataframe(pd.DataFrame(mt["classification"])[["model", "accuracy", "precision_macro", "recall_macro",
                                                          "f1_macro"]].round(3), use_container_width=True)
        a, b = st.columns(2)
        a.subheader("Yield prediction")
        a.dataframe(pd.DataFrame(mt["yield"])[["model", "rmse", "mae", "r2"]].round(3), use_container_width=True)
        b.subheader("6-hour early warning")
        b.dataframe(pd.DataFrame(mt["early_warning"])[["model", "auc", "f1", "recall"]].round(3), use_container_width=True)
        if "disease" in mt:
            st.subheader("Leaf disease")
            st.dataframe(pd.DataFrame(mt["disease"]).round(3), use_container_width=True)
