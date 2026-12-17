from typing import TypedDict
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from langgraph.graph import StateGraph, END

invoices = pd.read_csv("invoices.csv")
payments = pd.read_csv("payments.csv")
model = SentenceTransformer("all-MiniLM-L6-v2")

CONFIDENCE_LIMIT = 0.6

class State(TypedDict):
    matches: list
    risks: list
    review: list

def matching_agent(state):
    inv_text = (invoices["customer"] + " " + invoices["description"]).tolist()
    pay_text = (payments["payer"] + " " + payments["memo"]).tolist()
    scores = util.cos_sim(model.encode(pay_text), model.encode(inv_text))
    matches = []
    for i, row in payments.iterrows():
        best = scores[i].argmax().item()
        matches.append({
            "payment": row["payment_id"],
            "invoice": invoices.loc[best, "invoice_id"],
            "paid": row["amount"],
            "owed": invoices.loc[best, "amount"],
            "score": round(scores[i][best].item(), 2),
        })
    return {"matches": matches}

def risk_agent(state):
    risks = []
    for m in state["matches"]:
        if m["paid"] != m["owed"]:
            risks.append(m["payment"] + ": amount mismatch")
        if m["paid"] > 800:
            risks.append(m["payment"] + ": large amount")
    return {"risks": risks}

def guardrail(state):
    review = []
    for m in state["matches"]:
        if m["score"] < CONFIDENCE_LIMIT:
            review.append(m["payment"] + ": low confidence " + str(m["score"]))
    for r in state["risks"]:
        review.append(r)
    return {"review": review}

graph = StateGraph(State)
graph.add_node("matching", matching_agent)
graph.add_node("risk", risk_agent)
graph.add_node("guardrail", guardrail)
graph.set_entry_point("matching")
graph.add_edge("matching", "risk")
graph.add_edge("risk", "guardrail")
graph.add_edge("guardrail", END)
app = graph.compile()

result = app.invoke({"matches": [], "risks": [], "review": []})
for m in result["matches"]:
    print(m["payment"], "->", m["invoice"], "score", m["score"])
print("Needs a human to check:")
for r in result["review"]:
    print("  ", r)