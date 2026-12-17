import pandas as pd
from sentence_transformers import SentenceTransformer, util

invoices = pd.read_csv("invoices.csv")
payments = pd.read_csv("payments.csv")
model = SentenceTransformer("all-MiniLM-L6-v2")

answer_key = {
    "PAY001": "INV001",
    "PAY002": "INV002",
    "PAY003": "INV003",
    "PAY004": "INV004",
    "PAY005": "INV005",
}

inv_text = (invoices["customer"] + " " + invoices["description"]).tolist()
pay_text = (payments["payer"] + " " + payments["memo"]).tolist()
scores = util.cos_sim(model.encode(pay_text), model.encode(inv_text))

correct = 0
for i, row in payments.iterrows():
    guess = invoices.loc[scores[i].argmax().item(), "invoice_id"]
    right = answer_key[row["payment_id"]]
    if guess == right:
        correct += 1
    else:
        print(row["payment_id"], "wrong: guessed", guess, "should be", right)

print("Accuracy:", correct, "out of", len(payments))