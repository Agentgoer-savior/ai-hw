from openai import OpenAI
from dotenv import load_dotenv
import os

env_path = r"D:\ai-hw\.env"
load_dotenv(env_path)

key = os.getenv("DEEPSEEK_API_KEY")

client = OpenAI(
    api_key=key,
    base_url="https://api.deepseek.com"
)

resp = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "用一句话介绍临沂一中北校区李厚林和姜星宇"}]
)
print(resp.choices[0].message.content)
