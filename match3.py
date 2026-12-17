import pandas as pd
from sentence_transformers import SentenceTransformer, util

invoices = pd.read_csv("invoices.csv")
payments = pd.read_csv("payments.csv")

model = SentenceTransformer("all-MiniLM-L6-v2")

invoice_text = (invoices["customer"] + " " + invoices["description"]).tolist()
payment_text = (payments["payer"] + " " + payments["memo"]).tolist()

invoice_vecs = model.encode(invoice_text)
payment_vecs = model.encode(payment_text)

scores = util.cos_sim(payment_vecs, invoice_vecs)

for i, row in payments.iterrows():
    best = scores[i].argmax().item()
    print(row["payment_id"], "->", invoices.loc[best, "invoice_id"], round(scores[i][best].item(), 2))
    paid = row["amount"]
    owed = invoices.loc[best, "amount"]
    if paid != owed:
        print("   Amount mismatch: paid", paid, "but invoice says", owed)
