"""Ollama client (qwen2.5-coder:3b default) + honest labelled fallbacks."""
from __future__ import annotations
import json, re, urllib.request, urllib.error

MODALITIES=["vision","olfaction","mechanosensory","gustatory","thermosensory","hygrosensory"]
KEYWORDS={
 "vision":["see","light","shadow","predator","bird","dark","bright","looming","visual"],
 "olfaction":["smell","odor","odour","scent","vinegar","banana","pheromone","rotting"],
 "mechanosensory":["touch","wind","vibration","airflow","bump","pressure","gust"],
 "gustatory":["taste","sugar","sweet","bitter","salt","food"],
 "thermosensory":["hot","heat","cold","warm","temperature"],
 "hygrosensory":["humid","dry","moisture","wet"],
}

class OllamaClient:
    provider = "ollama"
    def __init__(self, host="http://localhost:11434", model="qwen2.5-coder:3b", timeout=60):
        self.host=host.rstrip("/"); self.model=model; self.timeout=timeout
    def generate(self, prompt: str) -> str:
        body=json.dumps({"model":self.model,"prompt":prompt,"stream":False,
                         "options":{"temperature":0.2,"seed":42}}).encode()
        req=urllib.request.Request(self.host+"/api/generate", data=body,
                                   headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["response"]
    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.host+"/api/tags", timeout=3) as r:
                return r.status==200
        except Exception:
            return False

def parse_modalities(text: str) -> dict[str,float] | None:
    m=re.search(r"\{.*\}", text, re.S)
    if not m: return None
    try: data=json.loads(m.group(0))
    except json.JSONDecodeError: return None
    if not isinstance(data, dict): return None
    out={}
    for k in MODALITIES:
        try: out[k]=max(0.0,min(1.0,float(data.get(k,0.0))))
        except (TypeError,ValueError): out[k]=0.0
    return out

def keyword_modalities(scenario: str) -> dict[str,float]:
    s=scenario.lower(); out={k:0.0 for k in MODALITIES}
    for mod, words in KEYWORDS.items():
        hits=sum(1 for w in words if w in s)
        if hits: out[mod]=min(1.0, 0.45+0.25*hits)
    return out

def scenario_to_modalities(scenario: str, client: OllamaClient | None):
    """Returns (modalities, provenance). Never labels fallback as LLM.
    Delegates to ScenarioTranslator (strict schema); see translator.py."""
    from .translator import ScenarioTranslator
    reading=ScenarioTranslator(client).translate(scenario)
    return reading.modalities, reading.provenance

def interpret(scenario, modalities, motor, client):
    """Delegates to ReadoutTranslator (periphery only)."""
    from .translator import ReadoutTranslator
    return ReadoutTranslator(client).translate(scenario, modalities, motor)
