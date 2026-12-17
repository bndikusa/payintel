import pandas as pd

payments = pd.read_csv("payments.csv")
invoices = pd.read_csv("invoices.csv")

for i, row in payments.iterrows():
    reasons = []
    if row["amount"] > 800:
        reasons.append("large amount")
    if row["amount"] not in invoices["amount"].values:
        reasons.append("amount matches no invoice")
    if reasons:
        print(row["payment_id"], "RISK:", ", ".join(reasons))
    else:
        print(row["payment_id"], "looks fine")