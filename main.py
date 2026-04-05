from fastapi import FastAPI, Depends, HTTPException, Security
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Float, String, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
import tensorflow as tf
import numpy as np
import datetime
import uuid
import razorpay
import os
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────
DATABASE_URL      = "sqlite:///payments.db"
API_KEY           = os.getenv("API_KEY", "my-secret-key-123")
RAZORPAY_ID       = os.getenv("RAZORPAY_KEY_ID", "rzp_test_XXXXXX")
RAZORPAY_SEC      = os.getenv("RAZORPAY_KEY_SECRET", "XXXXXX")

# ── Database setup ────────────────────────────────────
engine       = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base         = declarative_base()

class Transaction(Base):
    __tablename__ = "transactions"
    id          = Column(String,   primary_key=True, default=lambda: str(uuid.uuid4()))
    amount      = Column(Float)
    currency    = Column(String,   default="INR")
    status      = Column(String)
    risk_score  = Column(Float)
    razorpay_id = Column(String,   nullable=True)
    created_at  = Column(DateTime, default=datetime.datetime.utcnow)

Base.metadata.create_all(bind=engine)

# ── App setup ─────────────────────────────────────────
app = FastAPI(
    title="Payment Gateway API",
    description="CNN-powered fraud detection + Razorpay integration",
    version="1.0.0",
)

# ── Auth — this makes the Authorize button appear ─────
api_key_header = APIKeyHeader(name="x-api-key", auto_error=True)

def verify_key(key: str = Security(api_key_header)):
    if key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return key

# ── Load CNN model once at startup ────────────────────
model     = tf.keras.models.load_model("fraud_model.h5")
rz_client = razorpay.Client(auth=(RAZORPAY_ID, RAZORPAY_SEC))

# ── DB dependency ─────────────────────────────────────
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ── Request schema ────────────────────────────────────
class Payment(BaseModel):
    amount:   float        # amount in INR
    time:     float        # time value from dataset
    features: list[float]  # exactly 28 PCA features

# ── Endpoints ─────────────────────────────────────────

@app.get("/", tags=["Health"])
def home():
    return {"message": "Payment Gateway API is running!"}


@app.post("/pay", tags=["Payments"])
def process_payment(
    payment: Payment,
    db:  Session = Depends(get_db),
    key: str     = Depends(verify_key),   # 🔒 requires API key
):
    # ── Step 1: CNN fraud check ───────────────────────
    if len(payment.features) != 28:
        raise HTTPException(status_code=400, detail="features must have exactly 28 values")

    all_features = [payment.time] + payment.features + [payment.amount]
    data         = np.array(all_features).reshape(1, 30, 1)
    risk_score   = float(model.predict(data)[0][0])

    # ── Step 2: decide ────────────────────────────────
    if risk_score > 0.7:
        txn = Transaction(
            amount=payment.amount,
            status="blocked",
            risk_score=round(risk_score, 4),
        )
        db.add(txn); db.commit(); db.refresh(txn)
        return {
            "transaction_id": txn.id,
            "status":         "blocked",
            "reason":         "high fraud risk",
            "risk_score":     round(risk_score, 3),
            "timestamp":      txn.created_at,
        }

    elif risk_score > 0.3:
        status            = "review"
        razorpay_order_id = None

    else:
        # ── Step 3: create Razorpay order ────────────
        status = "success"
        try:
            order             = rz_client.order.create({
                "amount":          int(payment.amount * 100),  # paise
                "currency":        "INR",
                "payment_capture": 1,
            })
            razorpay_order_id = order["id"]
        except Exception:
            razorpay_order_id = None   # fallback if keys not set yet

    # ── Step 4: save to database ──────────────────────
    txn = Transaction(
        amount=payment.amount,
        status=status,
        risk_score=round(risk_score, 4),
        razorpay_id=razorpay_order_id,
    )
    db.add(txn); db.commit(); db.refresh(txn)

    return {
        "transaction_id":    txn.id,
        "status":            status,
        "risk_score":        round(risk_score, 3),
        "amount":            payment.amount,
        "currency":          "INR",
        "razorpay_order_id": razorpay_order_id,
        "timestamp":         txn.created_at,
    }


@app.get("/status/{transaction_id}", tags=["Payments"])
def get_status(transaction_id: str, db: Session = Depends(get_db)):
    txn = db.query(Transaction).filter(Transaction.id == transaction_id).first()
    if not txn:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return {
        "transaction_id":    txn.id,
        "status":            txn.status,
        "amount":            txn.amount,
        "currency":          txn.currency,
        "risk_score":        txn.risk_score,
        "razorpay_order_id": txn.razorpay_id,
        "timestamp":         txn.created_at,
    }


@app.get("/transactions", tags=["Payments"])
def list_transactions(
    db:  Session = Depends(get_db),
    key: str     = Depends(verify_key),   # 🔒 requires API key
):
    txns = db.query(Transaction).order_by(Transaction.created_at.desc()).all()
    return [
        {
            "transaction_id":    t.id,
            "status":            t.status,
            "amount":            t.amount,
            "currency":          t.currency,
            "risk_score":        t.risk_score,
            "razorpay_order_id": t.razorpay_id,
            "timestamp":         t.created_at,
        }
        for t in txns
    ]
