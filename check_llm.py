from dotenv import load_dotenv
load_dotenv()
import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["XAI_API_KEY"], base_url=os.environ["LLM_BASE_URL"])
r = client.chat.completions.create(
    model=os.environ["XAI_MODEL"],
    temperature=0,
    max_tokens=1500,
    messages=[{"role": "user",
               "content": 'Reply with one JSON object: {"action": "no_action", "reason": "test"}'}],
)
print("reply:", repr(r.choices[0].message.content))
print("finish_reason:", r.choices[0].finish_reason)