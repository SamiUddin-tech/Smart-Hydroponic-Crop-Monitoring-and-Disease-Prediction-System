# Smart Hydroponic Crop Monitoring and Disease Prediction System for Pakistan

Machine Learning for Engineers (MS Artificial Intelligence Engineering (MSAIE), NUTECH) - Project 3
Student: Muhammad Sami Uddin Rafay (F26711003) - Instructor: Dr. Ehsan Ullah

## Files
| File | What it is |
|---|---|
| `hydro_core.py` | Crop knowledge base, Pakistani site climates, greenhouse simulator, stress labelling, features, remedy recommender |
| `hydroponic_ml_project.py` | Full training and evaluation pipeline (needs `hydro_core.py` in the same folder) |
| `app.py` | Streamlit dashboard prototype (includes the AI Agronomist chat tab) |
| `genai_copilot.py` | Generative-AI agent: LLM (Gemini / Groq / OpenAI, OpenAI-compatible tool calling) that calls the ML models as tools and answers in Urdu or English |
| `test_copilot.py` | Offline test of the agent loop with a scripted mock LLM |
| `Hydroponic_ML_Project_Colab.ipynb` | The same pipeline as a Google Colab notebook, already run with outputs |
| `outputs/data/` | Sensor dataset (230,400 hourly rows, .csv.gz), 2,000-row sample, yield dataset, crop ranges, dashboard demo streams |
| `outputs/models/` | Trained models: XGBoost and RF stress classifiers, early-warning RF and LSTM, yield model, MobileNetV2 leaf model |
| `outputs/figures/` | All result figures |
| `outputs/metrics.json` | Every reported metric |
| `sample_leaves/` | Seven test leaf images for the dashboard demo |

## Run
```
pip install -r requirements.txt
python hydroponic_ml_project.py      # about 10 min on CPU; add --skip-images to skip the leaf model
streamlit run app.py                 # dashboard at http://localhost:8501
# AI Agronomist tab: paste a free Gemini key (Google AI Studio) or Groq key in the sidebar,
# or set GEMINI_API_KEY / GROQ_API_KEY before starting
```
The leaf-image step expects PlantVillage tomato folders in `data_ext/pv/raw/color`. The notebook downloads
them automatically (sparse git checkout, ~45 MB). In Colab use Runtime > Run all.

## Note on data
No public, time-stamped, labelled Pakistani hydroponic sensor logs exist, so the sensor data is simulated from
published crop ranges (OSU Extension HLA-6722, FAO) and approximate Pakistani climate normals, with realistic
faults (load-shedding, pump failure, heatwaves, pH/EC drift, winter smog, cold snaps). The models and code work
unchanged on real farm logs with the same columns. Leaf images are from the public PlantVillage dataset.
