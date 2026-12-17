# PayIntel: Agentic AI Payment Intelligence Platform

A small demo of how AI agents can help businesses get paid faster.
It matches messy bank payments to invoices, flags risky payments,
and sends anything uncertain to a human.

## How it works

Invoice email -> Intake agent (Gemini LLM) -> clean invoice
Payments -> Matching agent (embeddings) -> Risk agent -> Guardrail -> Human review

- **Intake agent** (`intake.py`): an LLM reads a plain-English invoice email and returns structured JSON.
- **Matching agent**: turns payer names and memos into embeddings and finds the closest invoice, even with messy names like "SUNRISE BAKERY LLC".
- **Risk agent**: flags amount mismatches and large payments.
- **Guardrail**: low-confidence matches and risks go to a person. Nothing risky is auto-approved.
- **Orchestration** (`pipeline2.py`): LangGraph runs the agents in order.
- **Evaluation** (`evaluate.py`): checks matches against an answer key and reports accuracy.

## Tech
Python, pandas, sentence-transformers (all-MiniLM-L6-v2), LangGraph, Google Gemini API

## Run it
1. `python -m venv venv` and activate it
2. `pip install pandas numpy sentence-transformers langgraph google-genai`
3. Set your key: `$env:GEMINI_API_KEY = "your-key"`
4. `python pipeline2.py` or `python evaluate.py`

## What I'd add next
Real bank data, a vector database, an LLM-based risk agent, and monitoring.

All data here is fake test data.
