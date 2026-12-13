import os

os.environ["CFI_TRACING"] = "0"   # tests never send traces
os.environ["CFI_LLM"] = "off"     # tests never call a language model: guardrails run on rules only
os.environ.setdefault("LOG_LEVEL", "WARNING")
