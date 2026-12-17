from typing import TypedDict
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from langgraph.graph import StateGraph, END

invoices = pd.read_csv("invoices.csv")
payments = pd.read_csv("payments.csv")
model = SentenceTransformer("all-MiniLM-L6-v2")

class State(TypedDict):
    matches: list
    risks: list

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

graph = StateGraph(State)
graph.add_node("matching", matching_agent)
graph.add_node("risk", risk_agent)
graph.set_entry_point("matching")
graph.add_edge("matching", "risk")
graph.add_edge("risk", END)
app = graph.compile()

result = app.invoke({"matches": [], "risks": []})
for m in result["matches"]:
    print(m["payment"], "->", m["invoice"])
for r in result["risks"]:
    print("RISK", r)
