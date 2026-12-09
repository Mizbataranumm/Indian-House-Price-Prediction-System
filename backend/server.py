"""FastAPI server for the Indian House Price Prediction System."""
from __future__ import annotations

import os
import uuid
import asyncio
import logging
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, APIRouter, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ConfigDict
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("server")

MONGO_URL = os.environ.get("MONGO_URL")
DB_NAME = os.environ.get("DB_NAME")
client = None
db = None
_memory_predictions: List[Dict[str, Any]] = []

if MONGO_URL and DB_NAME:
    try:
        client = AsyncIOMotorClient(
            MONGO_URL,
            serverSelectionTimeoutMS=3000,
            connectTimeoutMS=3000,
            socketTimeoutMS=4000,
        )
        db = client[DB_NAME]
    except Exception as exc:
        log.warning(
            "MongoDB initialization failed (%s). "
            "Prediction history will use in-memory storage.",
            exc,
        )
        client = None
        db = None
else:
    log.warning(
        "MongoDB env vars are not fully configured. "
        "Prediction history will use in-memory storage."
    )

app = FastAPI(title="Indian House Price Prediction API")
api = APIRouter(prefix="/api")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Models ----------
class PropertyInput(BaseModel):
    """Schema aligned with the real Kaggle Indian housing dataset."""
    model_config = ConfigDict(extra="allow")

    city: str = "Mumbai"
    locality: str = "Andheri West"
    bhk: int = Field(2, ge=1, le=10)
    area_sqft: float = Field(900, ge=150, le=20000)
    resale: int = Field(1, ge=0, le=1)
    tier: int = Field(1, ge=1, le=3)
    # Surfaced amenities (others default to dataset median at predict time)
    amen_gym: int = 0
    amen_pool: int = 0
    amen_garden: int = 0
    amen_security: int = 1
    amen_power_backup: int = 1
    amen_parking: int = 1
    amen_lift: int = 1
    amen_clubhouse: int = 0
    amen_kids_play: int = 0
    amen_intercom: int = 1
    amen_ac: int = 0
    amen_wifi: int = 0


class WhatIfBody(BaseModel):
    base: PropertyInput
    feature: str
    values: List[float]


class CompareBody(BaseModel):
    properties: List[PropertyInput]


class EmiBody(BaseModel):
    loan_amount: float = Field(..., gt=0)
    rate: float = Field(..., gt=0, le=30)
    tenure_years: int = Field(..., gt=0, le=40)


class RoiBody(BaseModel):
    purchase_price: float = Field(..., gt=0)
    monthly_rent: float = Field(0, ge=0)
    annual_appreciation: float = Field(6.0)
    holding_years: int = Field(5, ge=1, le=40)
    annual_expense: float = Field(0, ge=0)


class PdfBody(BaseModel):
    input: PropertyInput
    emi: Optional[EmiBody] = None


# ---------- Background warmup & lazy ML loading ----------
_ml_mod = None
_ml_import_lock = threading.Lock()
_warmup_in_progress = False
_warmup_stage = "Warming ML pipeline"
_warmup_error: Optional[str] = None


def _get_ml():
    global _ml_mod
    if _ml_mod is not None:
        return _ml_mod
    with _ml_import_lock:
        if _ml_mod is None:
            import ml_pipeline as _mod
            _ml_mod = _mod
    return _ml_mod


def _ensure_ready():
    ml = _get_ml()
    ml.pipeline.ensure_trained()
    return ml


def _warmup():
    global _warmup_in_progress, _warmup_stage, _warmup_error
    _warmup_in_progress = True
    _warmup_stage = "Loading ML libraries"
    _warmup_error = None
    try:
        log.info("Starting background ML warmup")
        ml = _get_ml()
        _warmup_stage = "Loading ML pipeline"
        ml.pipeline.ensure_trained()
        log.info("ML pipeline trained: best=%s",
                 ml.pipeline.artifacts.best_model_name)
    except Exception as e:
        _warmup_error = str(e)
        log.exception("Training failed: %s", e)
    finally:
        _warmup_in_progress = False


async def _save_prediction(rec: Dict[str, Any]) -> None:
    if db is not None:
        try:
            await db.predictions.insert_one(rec.copy())
            return
        except Exception as exc:
            log.warning("MongoDB save failed (%s); falling back to memory", exc)
    _memory_predictions.append(rec.copy())


async def _list_predictions(session_id: str, limit: int) -> List[Dict[str, Any]]:
    if db is not None:
        try:
            cur = db.predictions.find(
                {"session_id": session_id}, {"_id": 0}
            ).sort("created_at", -1).limit(limit)
            return [r async for r in cur]
        except Exception as exc:
            log.warning("MongoDB list failed (%s); falling back to memory", exc)

    items = [r for r in reversed(_memory_predictions)
             if r["session_id"] == session_id]
    return items[:limit]


async def _clear_predictions(session_id: str) -> int:
    if db is not None:
        try:
            res = await db.predictions.delete_many({"session_id": session_id})
            return int(res.deleted_count)
        except Exception as exc:
            log.warning("MongoDB clear failed (%s); falling back to memory", exc)

    before = len(_memory_predictions)
    _memory_predictions[:] = [
        r for r in _memory_predictions if r["session_id"] != session_id
    ]
    return before - len(_memory_predictions)


@app.on_event("startup")
async def on_start():
    threading.Thread(target=_warmup, daemon=True).start()


# ---------- Routes ----------
@app.get("/")
async def app_root():
    return {
        "status": "ok",
        "service": "indian-house-price-prediction",
        "docs_hint": "/api/",
    }


@app.head("/")
async def app_root_head():
    return


@api.get("/")
async def root():
    return {"status": "ok", "service": "indian-house-price-prediction"}


@api.get("/status")
async def status():
    storage = "mongodb" if db is not None else "memory"
    if _ml_mod is None:
        return {
            "trained": False,
            "training": _warmup_in_progress,
            "current_model": _warmup_stage if _warmup_in_progress else None,
            "models_done": 0,
            "models_total": 6,
            "training_started_at": None,
            "best_model": None,
            "n_rows": 0,
            "dataset": "Kaggle - Housing Prices in Metropolitan Areas of India",
            "storage": storage,
            "error": _warmup_error,
        }

    p = _ml_mod.pipeline
    fully_trained = bool(p.fitted) and bool(p.artifacts.best_model_name)
    n_rows = int(
        p.artifacts.n_rows
        or (len(p.df) if p.df is not None else (p.artifacts.train_size + p.artifacts.test_size))
    )
    return {
        "trained": fully_trained,
        "training": bool(getattr(p, "training_in_progress", False)) or _warmup_in_progress,
        "current_model": (
            getattr(p, "training_current_model", "")
            or (_warmup_stage if _warmup_in_progress and not fully_trained else None)
        ),
        "models_done": int(getattr(p, "training_models_done", 0)),
        "models_total": int(getattr(p, "training_models_total", 0)) or 6,
        "training_started_at": getattr(p, "training_started_at", 0.0) or None,
        "best_model": p.artifacts.best_model_name or None,
        "n_rows": n_rows,
        "dataset": "Kaggle - Housing Prices in Metropolitan Areas of India",
        "storage": storage,
        "error": getattr(p, "training_error", None) or _warmup_error,
    }


def _build_dataset_summary_sync() -> Dict[str, Any]:
    import dataset as ds_mod
    ml = _ensure_ready()
    p = ml.pipeline
    summary = getattr(p.artifacts, "dataset_summary", None)
    if not summary and p.df is not None:
        summary = ml._compute_dataset_summary(p.df)
    if not summary:
        raise RuntimeError("Dataset summary unavailable after training")
    return {
        "cities": summary["cities"],
        "localities_by_city": summary["localities_by_city"],
        "ui_amenities": ml.UI_AMENITIES,
        "amenity_labels": _amenity_label_map(ds_mod),
        "n_rows": summary["n_rows"],
        "price_min": summary["price_min"],
        "price_max": summary["price_max"],
        "price_mean": summary["price_mean"],
        "price_median": summary["price_median"],
        "feature_means": p.artifacts.feature_means,
        "dataset_source": ("Kaggle - Housing Prices in Metropolitan Areas of "
                           "India (Ruchi Bhatia)"),
    }


@api.get("/dataset/summary")
async def dataset_summary():
    return await asyncio.to_thread(_build_dataset_summary_sync)


def _amenity_label_map(ds_mod) -> Dict[str, str]:
    rev = {v: k for k, v in ds_mod.AMENITY_COLS_RENAME.items()}
    pretty = {
        "amen_gym": "Gym", "amen_pool": "Swimming pool",
        "amen_garden": "Garden", "amen_security": "24x7 Security",
        "amen_power_backup": "Power backup", "amen_parking": "Car parking",
        "amen_lift": "Lift", "amen_clubhouse": "Clubhouse",
        "amen_kids_play": "Kids play area", "amen_intercom": "Intercom",
        "amen_ac": "AC", "amen_wifi": "Wi-Fi",
    }
    for k, v in rev.items():
        pretty.setdefault(k, v)
    return pretty


def _analytics_sync() -> Dict[str, Any]:
    ml = _ensure_ready()
    return ml.pipeline.to_dict()


@api.get("/analytics")
async def analytics():
    return await asyncio.to_thread(_analytics_sync)


@api.post("/predict")
async def predict(body: PropertyInput, save: bool = Query(True),
                  session_id: str = Query("anonymous")):
    payload = body.model_dump()
    out = await asyncio.to_thread(lambda: _ensure_ready().pipeline.predict(payload))
    rec = {
        "id": str(uuid.uuid4()),
        "session_id": session_id,
        "input": payload,
        "output": out,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if save:
        await _save_prediction(rec)
    return rec


@api.post("/predict/shap")
async def predict_shap(body: PropertyInput):
    payload = body.model_dump()
    return await asyncio.to_thread(
        lambda: _ensure_ready().pipeline.shap_explain(payload)
    )


@api.post("/predict/whatif")
async def predict_whatif(body: WhatIfBody):
    base = body.base.model_dump()
    values = list(body.values)
    return await asyncio.to_thread(
        lambda: _ensure_ready().pipeline.whatif(base, body.feature, values)
    )


@api.post("/predict/compare")
async def predict_compare(body: CompareBody):
    if not body.properties:
        raise HTTPException(400, "Provide at least one property")
    props = [p.model_dump() for p in body.properties]

    def _run_compare():
        pipe = _ensure_ready().pipeline
        return [{"input": p, "output": pipe.predict(p)} for p in props]

    return {"results": await asyncio.to_thread(_run_compare)}


@api.get("/history")
async def history(session_id: str = "anonymous", limit: int = 50):
    return {"items": await _list_predictions(session_id, limit)}


@api.delete("/history")
async def clear_history(session_id: str = "anonymous"):
    return {"deleted": await _clear_predictions(session_id)}


@api.post("/emi")
async def emi(body: EmiBody):
    P, r, n = body.loan_amount, body.rate / 12 / 100, body.tenure_years * 12
    emi_val = P / n if r == 0 else P * r * (1 + r) ** n / ((1 + r) ** n - 1)
    total = emi_val * n
    schedule = []
    bal = P
    for m in range(1, n + 1):
        interest = bal * r
        principal = emi_val - interest
        bal = max(0, bal - principal)
        if m % 12 == 0 or m == n:
            schedule.append({
                "month": m, "principal": principal, "interest": interest,
                "balance": bal,
            })
    return {
        "loan_amount": P, "rate": body.rate, "tenure_years": body.tenure_years,
        "emi": emi_val, "total_payment": total, "total_interest": total - P,
        "schedule_yearly": schedule,
    }


@api.post("/roi")
async def roi(body: RoiBody):
    years = body.holding_years
    appreciated = body.purchase_price * (1 + body.annual_appreciation / 100) ** years
    rental = body.monthly_rent * 12 * years
    expense = body.annual_expense * years
    profit = (appreciated - body.purchase_price) + rental - expense
    cagr = ((appreciated + rental) / body.purchase_price) ** (1 / years) - 1
    return {
        "future_value": appreciated, "rental_income": rental,
        "total_expense": expense, "net_profit": profit,
        "roi_pct": profit / body.purchase_price * 100,
        "cagr_pct": cagr * 100,
    }


@api.post("/report/pdf")
async def report_pdf(body: PdfBody):
    payload = body.input.model_dump()
    emi_data = None
    if body.emi:
        e = body.emi
        P, r, n = e.loan_amount, e.rate / 12 / 100, e.tenure_years * 12
        emi_val = P / n if r == 0 else P * r * (1 + r) ** n / ((1 + r) ** n - 1)
        total = emi_val * n
        emi_data = {
            "loan_amount": P, "rate": e.rate, "tenure_years": e.tenure_years,
            "emi": emi_val, "total_payment": total, "total_interest": total - P,
        }

    def _build_pdf_sync() -> bytes:
        import pdf_report
        pipe = _ensure_ready().pipeline
        pred = pipe.predict(payload)
        shap_out = pipe.shap_explain(payload)
        return pdf_report.build_report(payload, pred, shap_out, emi_data)

    pdf_bytes = await asyncio.to_thread(_build_pdf_sync)
    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=house_price_report.pdf"},
    )


app.include_router(api)
