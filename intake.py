import os, json
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

email = """Hi team, please bill Sunrise Bakery for this month's
flour supply. Total comes to four hundred fifty dollars. Thanks, Raj"""

prompt = f"""Read this invoice email. Reply with only JSON,
with the keys customer, description and amount (a number).
Email: {email}"""

reply = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
)

text = reply.text.strip().strip("`").replace("json", "", 1).strip()
invoice = json.loads(text)
print(invoice)