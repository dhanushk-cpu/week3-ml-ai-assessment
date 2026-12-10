import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

faqs = [
    {
        "category": "HR",
        "question": "What are the work from home rules?",
        "answer": "Employees can work from home according to company policy and manager approval."
    },
    {
        "category": "HR",
        "question": "How many annual leave days are allowed?",
        "answer": "Employees receive annual leave according to company leave policy."
    },
    {
        "category": "HR",
        "question": "How do I apply for sick leave?",
        "answer": "Submit a sick leave request through the HR portal."
    },
    {
        "category": "HR",
        "question": "What are the office working hours?",
        "answer": "Standard office working hours are 9 AM to 6 PM."
    },
    {
        "category": "IT",
        "question": "How can I reset my login password?",
        "answer": "Use the forgot password option on the company login page."
    },
    {
        "category": "IT",
        "question": "What should I do if my laptop is not working?",
        "answer": "Contact the IT support team for troubleshooting."
    },
    {
        "category": "IT",
        "question": "How do I connect to the company VPN?",
        "answer": "Install the approved VPN application and log in with company credentials."
    },
    {
        "category": "IT",
        "question": "How can I request software installation?",
        "answer": "Raise a software installation request with the IT department."
    },
    {
        "category": "Payroll",
        "question": "When is the monthly salary credited?",
        "answer": "Monthly salary is generally credited on the last working day of the month."
    },
    {
        "category": "Payroll",
        "question": "How can I download my payslip?",
        "answer": "Log in to the employee payroll portal and download your payslip."
    },
    {
        "category": "Payroll",
        "question": "How are salary deductions calculated?",
        "answer": "Salary deductions are calculated according to applicable tax and company policies."
    },
    {
        "category": "Payroll",
        "question": "Who should I contact about a missing salary payment?",
        "answer": "Contact the payroll department for salary payment issues."
    }
]

df = pd.DataFrame(faqs)

print("Total FAQs:", len(df))


model = SentenceTransformer("all-MiniLM-L6-v2")

questions = df["question"].tolist()

embeddings = model.encode(questions)

print("\nEmbedding shape:", embeddings.shape)


def cosine_similarity(a, b):

    a = np.array(a)
    b = np.array(b)

    dot_product = np.dot(a, b)

    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def semantic_search(query, top_k=3):

    query_embedding = model.encode([query])[0]

    scores = []

    for i, faq_embedding in enumerate(embeddings):

        similarity = cosine_similarity(
            query_embedding,
            faq_embedding
        )

        scores.append((i, similarity))

    scores.sort(key=lambda x: x[1], reverse=True)

    results = []

    for index, score in scores[:top_k]:

        results.append({
            "question": df.iloc[index]["question"],
            "category": df.iloc[index]["category"],
            "answer": df.iloc[index]["answer"],
            "similarity": round(float(score), 3)
        })

    return results


def keyword_search(query):

    query_words = set(query.lower().split())

    results = []

    for i, question in enumerate(questions):

        faq_words = set(question.lower().split())

        common_words = query_words.intersection(faq_words)

        if common_words:

            results.append({
                "question": question,
                "category": df.iloc[i]["category"],
                "answer": df.iloc[i]["answer"],
                "matched_words": list(common_words),
                "match_count": len(common_words)
            })

    results.sort(
        key=lambda x: x["match_count"],
        reverse=True
    )

    return results


test_queries = [
    "I cannot log in",
    "when is salary credited",
    "work from home rules"
]

for query in test_queries:

    print("\n================================")
    print("QUERY:", query)

    print("\nKEYWORD SEARCH RESULTS")

    keyword_results = keyword_search(query)

    for result in keyword_results[:3]:
        print(result)

    print("\nSEMANTIC SEARCH RESULTS")

    semantic_results = semantic_search(query, top_k=3)

    for result in semantic_results:
        print(result)


comparison = []

for query in test_queries:

    keyword_results = keyword_search(query)

    semantic_results = semantic_search(query, top_k=1)

    comparison.append({
        "Query": query,
        "Keyword Result": (
            keyword_results[0]["question"]
            if keyword_results else "No match"
        ),
        "Semantic Result": semantic_results[0]["question"]
    })

comparison_df = pd.DataFrame(comparison)

print("\n========== COMPARISON TABLE ==========")

print(comparison_df.to_string(index=False))

comparison_df.to_csv(
    "task2_comparison.csv",
    index=False
)
