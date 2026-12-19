"""Offline test of the agent loop: a scripted mock LLM requests every tool, then answers."""
import json, joblib, pandas as pd
from openai.types.chat import ChatCompletion
import genai_copilot as gc, hydro_core as hc

class MockClient:
    def __init__(self):
        self.calls = 0
        self.chat = self; self.completions = self
    def create(self, model, messages, tools, tool_choice, temperature):
        self.calls += 1
        if self.calls == 1:
            tcs = [{"id": f"c{i}", "type": "function", "function": {"name": t["function"]["name"], "arguments": json.dumps(a)}}
                   for i, (t, a) in enumerate(zip(tools, [{}, {}, {}, {}, {}, {"crop": "Lettuce"}, {"hours": 24}, {"disease": "Leaf mould"}]))]
            msg = {"role": "assistant", "content": None, "tool_calls": tcs}
        else:
            tool_msgs = [m for m in messages if m["role"] == "tool"]
            msg = {"role": "assistant", "content": f"MOCK ANSWER using {len(tool_msgs)} tool results"}
        return ChatCompletion.model_validate({"id": "x", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": msg}]})

models = {"stress": joblib.load("outputs/models/stress_classifier.joblib"),
          "ew": joblib.load("outputs/models/early_warning_rf.joblib"),
          "yield": joblib.load("outputs/models/yield_model.joblib")}
s = pd.read_csv("outputs/data/dashboard_demo_streams.csv")
cid = s.cycle_id.unique()[1]
g = s[s.cycle_id == cid].reset_index(drop=True).iloc[:300]
ctx = gc.FarmContext(crop=g.crop.iloc[0], site=g.site.iloc[0], stream=g, models=models)
ans, trace = gc.ask("What should I do now?", ctx, MockClient(), model="mock")
print(ans)
for t in trace:
    print("-", t["tool"], json.dumps(t["result"], default=str)[:150])
print("true label at last hour:", g.label.iloc[-1], "| crop:", ctx.crop)
