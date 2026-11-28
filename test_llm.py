import os
from openai import OpenAI

c = OpenAI()
r = c.chat.completions.create(
    model=os.getenv("OPENAI_MODEL"),
    max_tokens=50,
    messages=[{"role": "user", "content": "say hi"}],
)
print("OK:", r.choices[0].message.content)
