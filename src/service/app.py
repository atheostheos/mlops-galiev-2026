import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.config import feature_columns, load_params
from src.logging_setup import setup_logging
from src.service.middleware import RequestIDMiddleware
from src.service.model_loader import holder
from src.service.schemas import (
    BatchPrediction,
    BatchRequest,
    Customer,
    Explanation,
    HealthResponse,
    Prediction,
)

REQUESTS = Counter("prediction_requests_total", "Число запросов предсказания", ["endpoint", "status"])
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Время обработки запроса",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.3, 0.5, 1.0, 2.5),
)
PROBA = Histogram(
    "prediction_probability",
    "Распределение предсказанных вероятностей",
    buckets=[i / 10 for i in range(11)],
)
MODEL_LOADED = Gauge("model_loaded", "1 — модель загружена, 0 — нет")


log = setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Модель грузится ОДИН раз на старте. Если грузить в обработчике,
    # каждый запрос будет идти секундами.
    try:
        holder.load()
        MODEL_LOADED.set(1)
    except Exception as exc:
        log.error("не удалось загрузить модель: %s", exc)
        MODEL_LOADED.set(0)
    yield


app = FastAPI(
    title="Churn Prediction Service",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(RequestIDMiddleware)


@app.middleware("http")
async def access_log(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    log.info(
        "%s %s -> %s за %.1f мс",
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - start) * 1000,
    )
    return response


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Жив ли процесс и загружена ли модель."""
    return HealthResponse(
        status="ok" if holder.loaded else "degraded",
        model_loaded=holder.loaded,
        model_version=holder.version,
        model_loaded_at=holder.model_loaded_at,
    )


@app.post("/predict", response_model=Prediction, tags=["inference"])
def predict(customer: Customer) -> Prediction:
    start = time.perf_counter()
    try:
        params = load_params()
        threshold = params["evaluate"]["threshold"]
        if not holder.loaded:
            raise HTTPException(status_code=503, detail="Модель не загружена")

        df = pd.DataFrame([customer.model_dump()])[feature_columns(params)]
        proba = float(holder.model.predict_proba(df)[0, 1])

        PROBA.observe(proba)

        result = Prediction(
            churn_probability=round(proba, 6),
            churn=int(proba >= threshold),
            threshold=threshold,
            model_version=holder.version,
        )

        REQUESTS.labels("predict", "ok").inc()
        return result
    except Exception:
        REQUESTS.labels("predict", "error").inc()
        raise
    finally:
        LATENCY.labels("predict").observe(time.perf_counter() - start)


@app.post("/predict/batch", response_model=BatchPrediction, tags=["inference"])
def predict_batch(customers: BatchRequest) -> BatchPrediction:
    start = time.perf_counter()
    try:
        params = load_params()
        threshold = params["evaluate"]["threshold"]
        if not holder.loaded:
            raise HTTPException(status_code=503, detail="Модель не загружена")

        df = pd.DataFrame([c.model_dump() for c in customers.items])[feature_columns(params)]
        probas = holder.model.predict_proba(df)[:, 1]

        for proba in probas:
            PROBA.observe(float(proba))

        result = BatchPrediction(
            count=len(probas),
            predictions=[
                Prediction(
                    churn_probability=round(float(proba), 6),
                    churn=int(proba >= threshold),
                    threshold=threshold,
                    model_version=holder.version,
                )
                for proba in probas
            ],
        )

        REQUESTS.labels("batch_predict", "ok").inc()
        return result
    except Exception:
        REQUESTS.labels("batch_predict", "error").inc()
        raise
    finally:
        LATENCY.labels("batch_predict").observe(time.perf_counter() - start)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/explain", response_model=Explanation, tags=["inference"])
def explain(customer: Customer) -> Explanation:
    """Вклад каждого признака в предсказание.

    Для линейной модели это коэффициент, умноженный на значение признака
    после препроцессинга. Для деревьев — feature_importances_, они
    глобальные, а не для конкретного клиента, и это нужно честно писать
    в ответе, чтобы бизнес не принял одно за другое.
    """
    params = load_params()
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    df = pd.DataFrame([customer.model_dump()])[feature_columns(params)]
    explanation = holder.explain(df)
    return Explanation(
        method=explanation["method"],
        contributions=explanation["contributions"],
        model_version=holder.version,
    )


@app.post("/reload", response_model=HealthResponse, tags=["service"])
def reload_model() -> HealthResponse:
    holder.load()
    return HealthResponse(
        status="ok",
        model_loaded=holder.loaded,
        model_version=holder.version,
        model_loaded_at=holder.model_loaded_at,
    )
