from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fraud_engine import analyze_fraud_network, generate_transaction_dataset

app = FastAPI(title="GraphGuard Fraud & Spectral Anomaly Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TransactionInput(BaseModel):
    tx_id: str
    source: str
    target: str
    amount: float = Field(gt=0)
    minute_offset: int = Field(default=0, ge=0)

class AccountInput(BaseModel):
    id: str
    label: str | None = None

class AnalyzeRequest(BaseModel):
    accounts: list[AccountInput]
    transactions: list[TransactionInput]

@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "engine": "Tarjan SCC + PageRank + Benford Chi-Square"}

@app.get("/simulate-network")
def simulate_and_analyze(num_accounts: int = 36, num_normal_txs: int = 160, seed: int = 42):
    if not (10 <= num_accounts <= 80):
        raise HTTPException(status_code=400, detail="num_accounts must be between 10 and 80.")
    dataset = generate_transaction_dataset(
        num_accounts=num_accounts,
        num_normal_txs=num_normal_txs,
        seed=seed,
    )
    return analyze_fraud_network(dataset["accounts"], dataset["transactions"])

@app.post("/analyze")
def analyze_custom_network(req: AnalyzeRequest):
    if len(req.transactions) < 5:
        raise HTTPException(status_code=400, detail="Provide at least 5 transactions.")
    return analyze_fraud_network(
        [a.model_dump() for a in req.accounts],
        [t.model_dump() for t in req.transactions],
    )
