import tiktoken
import os
from openai import OpenAI

# OpenAI API setup
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
model = "gpt-4o-mini"

print("\n===== TOKEN COUNTING =====")

texts = [
    "Artificial intelligence helps businesses automate tasks.",
    "Machine learning learns patterns from historical data.",
    "Natural language processing helps computers understand text.",
    "Large language models generate human-like responses."
]

encoding = tiktoken.get_encoding("cl100k_base")

for text in texts:
    words = len(text.split())
    tokens = len(encoding.encode(text))

    print("\nText:", text)
    print("Words:", words)
    print("Tokens:", tokens)
    print("Words per token:", round(words / tokens, 2))

print("\n===== MONTHLY COST =====")

chats_per_day = 300
days_per_month = 30

input_tokens = chats_per_day * days_per_month * 1200
output_tokens = chats_per_day * days_per_month * 300

# Replace with trainer-provided prices per million tokens
input_price = 0.15
output_price = 0.60

input_cost = (input_tokens / 1_000_000) * input_price
output_cost = (output_tokens / 1_000_000) * output_price

total_cost = input_cost + output_cost

print("Monthly chats:", chats_per_day * days_per_month)
print("Input tokens:", input_tokens)
print("Output tokens:", output_tokens)
print("Input cost: $", round(input_cost, 2))
print("Output cost: $", round(output_cost, 2))
print("Total monthly cost: $", round(total_cost, 2))


prompt = "Suggest a creative name for an AI company."

for temperature in [0, 1.0]:

    print("\nTemperature:", temperature)

    for run in range(1, 6):

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature
        )

        answer = response.choices[0].message.content

        print(f"Run {run}: {answer}")


print("\n===== HALLUCINATION EXPERIMENT =====")

question = "Who won the 2024 International Moon Cricket Championship?"

prompts = [
    "Answer this question: " + question,

    "Answer this question. Say I don't know if unsure: " + question
]

for i, prompt in enumerate(prompts, 1):

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    print("\nExperiment:", i)
    print("Response:", response.choices[0].message.content)

