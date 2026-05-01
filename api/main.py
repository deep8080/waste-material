"""FastAPI application entrypoint.

Run: uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Optional
from urllib.parse import parse_qs

from fastapi import APIRouter, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classes import CLASS_LABELS, to_public_metadata  # noqa: E402
from src.underwater_classes import (  # noqa: E402
    NUM_UNDERWATER_CLASSES,
    UNDERWATER_LABELS,
    to_public_metadata as underwater_to_public_metadata,
)
from src import contamination as waste_contamination  # noqa: E402
from api.config import API_VERSION, CORS_ORIGINS, municipal_ensemble_policy  # noqa: E402
from api.errors import WasteApiError  # noqa: E402
from api.schemas import PredictionResponse  # noqa: E402
from api.services import model_registry  # noqa: E402
from api.services.mobilenet_pipeline import (  # noqa: E402
    mobilenet_to_prediction_response,
    prepare_image_batch,
    run_mobilenet,
    run_municipal_ensemble_or_single,
)
from api.services.uploads import read_validated_image_bytes  # noqa: E402

model_registry.init_models()

ml_router = APIRouter()


def _wants_underwater_profile(
    *,
    query_profile: Optional[str],
    form_profile: Optional[str],
    header_profile: Optional[str],
) -> bool:
    for raw in (query_profile, form_profile, header_profile):
        if raw is None:
            continue
        if str(raw).strip().lower() == "underwater":
            return True
    return False


def _profile_from_query(request: Request) -> Optional[str]:
    """Resolve ``profile`` from the URL (Starlette + raw ASGI query string)."""
    q = request.query_params.get("profile")
    if q is not None and str(q).strip() != "":
        return str(q)
    raw = request.scope.get("query_string") or b""
    if not raw:
        return None
    parsed = parse_qs(raw.decode("utf-8", errors="replace"))
    vals = parsed.get("profile")
    if vals and vals[0]:
        return vals[0]
    return None


async def _predict_underwater(file: UploadFile) -> PredictionResponse:
    model_registry.ensure_underwater_loaded()
    uw = model_registry.underwater_classifier_model
    if uw is None:
        raise WasteApiError(
            "Underwater model not loaded. The API normally creates "
            "models/mobilenetv2_underwater.keras automatically when missing; if you still see this, "
            "run `python -m src.make_dummy_underwater_model`, check the server log for load errors, "
            "GET /health (underwater_model_loaded), and docs/CLASSIFIER_RUNTIME.md for TF/Python "
            "compatibility. Set WASTE_AUTO_UNDERWATER_PLACEHOLDER=0 only if you intentionally "
            "disable auto-generation.",
            status_code=503,
            code="model_unavailable",
        )
    raw = await read_validated_image_bytes(file)
    batch = prepare_image_batch(raw)
    run = run_mobilenet(
        uw,
        batch,
        class_labels=list(UNDERWATER_LABELS),
        use_municipal_contamination=False,
    )
    return mobilenet_to_prediction_response(run, profile="underwater")


@ml_router.post("/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    profile: Annotated[
        Optional[str],
        Form(
            alias="profile",
            description="Set to `underwater` for the 15-class marine debris model (multipart field; most reliable).",
        ),
    ] = None,
    file: UploadFile = File(...),
    x_waste_profile: Annotated[
        Optional[str],
        Header(
            alias="X-Waste-Profile",
            description="Optional duplicate signal: value `underwater` (some stacks drop query string on POST).",
        ),
    ] = None,
) -> PredictionResponse:
    q_profile = _profile_from_query(request)
    if _wants_underwater_profile(
        query_profile=q_profile,
        form_profile=profile,
        header_profile=x_waste_profile,
    ):
        return await _predict_underwater(file)
    model_registry.ensure_municipal_loaded()
    if model_registry.municipal_ensemble_required_but_missing():
        raise WasteApiError(
            "Municipal ensemble required (WASTE_MUNICIPAL_ENSEMBLE=on) but MobileNet and/or "
            "EfficientNet checkpoint did not load. Train both towers and place weights under "
            "./models/ (see python -m src.train --backbone all).",
            status_code=503,
            code="ensemble_unavailable",
        )
    m = model_registry.classifier_model
    if m is None:
        raise WasteApiError(
            "Model not loaded. Train the model first.",
            status_code=503,
            code="model_unavailable",
        )
    raw = await read_validated_image_bytes(file)
    batch = prepare_image_batch(raw)
    use_ens = model_registry.municipal_should_use_ensemble()
    run = run_municipal_ensemble_or_single(
        m,
        model_registry.efficient_classifier_model,
        batch=batch,
        use_ensemble=use_ens,
    )
    return mobilenet_to_prediction_response(run, ensemble=use_ens)


@ml_router.post("/predict/underwater", response_model=PredictionResponse)
async def predict_underwater(file: UploadFile = File(...)) -> PredictionResponse:
    """Alternate path; prefer ``POST /predict?profile=underwater`` if proxies strip nested paths."""
    return await _predict_underwater(file)


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        print(
            f"[wasteMaterial] API {API_VERSION} | marine routes: "
            "POST /underwater POST /api/underwater POST /predict/underwater | "
            f"project={PROJECT_ROOT}",
            file=sys.stderr,
            flush=True,
        )
        yield

    application = FastAPI(
        title="Waste Classification API",
        description="MobileNetV2 municipal classifier with optional EfficientNetV2-B0 ensemble; underwater MobileNetV2.",
        version=API_VERSION,
        lifespan=lifespan,
    )

    origins = [o.strip() for o in CORS_ORIGINS if o.strip()]
    if not origins:
        origins = ["*"]
    allow_credentials = origins != ["*"]

    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(WasteApiError)
    async def waste_api_error_handler(_request, exc: WasteApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.as_body(),
        )

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request, exc: StarletteHTTPException
    ) -> JSONResponse:
        detail = exc.detail
        message = detail if isinstance(detail, str) else str(detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": "http_error",
                    "message": message,
                }
            },
        )

    @application.exception_handler(RequestValidationError)
    async def validation_handler(
        _request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed",
                    "fields": exc.errors(),
                }
            },
        )

    @application.get("/")
    def root() -> dict:
        return {
            "message": "Waste Classification API",
            "docs": "/docs",
            "api_version": API_VERSION,
            "marine_classify_posts": [
                "/underwater",
                "/api/underwater",
                "/predict/underwater",
                "/predict?profile=underwater",
            ],
            "health": "/health",
        }

    @application.get("/health")
    def health() -> dict:
        m = model_registry.classifier_model
        uw = model_registry.underwater_classifier_model
        expected = len(CLASS_LABELS)
        actual = None
        if m is not None:
            try:
                actual = int(m.output_shape[-1])
            except Exception:
                actual = None
        uw_expected = NUM_UNDERWATER_CLASSES
        uw_actual = None
        if uw is not None:
            try:
                uw_actual = int(uw.output_shape[-1])
            except Exception:
                uw_actual = None
        uf = model_registry.efficient_classifier_model
        uf_actual = None
        if uf is not None:
            try:
                uf_actual = int(uf.output_shape[-1])
            except Exception:
                uf_actual = None
        ens = model_registry.municipal_should_use_ensemble()
        ens_req = municipal_ensemble_policy() == "on"
        ens_missing = model_registry.municipal_ensemble_required_but_missing()
        return {
            "status": "ok" if m is not None else "model_missing",
            "api_version": API_VERSION,
            "model_loaded": m is not None,
            "expected_classes": expected,
            "model_output_classes": actual,
            "classes_match": (actual == expected) if actual is not None else None,
            "efficientnet_municipal_loaded": uf is not None,
            "efficientnet_model_output_classes": uf_actual,
            "municipal_ensemble_active": ens,
            "municipal_ensemble_required": ens_req,
            "municipal_ensemble_unavailable": ens_missing,
            "underwater_model_loaded": uw is not None,
            "underwater_expected_classes": uw_expected,
            "underwater_model_output_classes": uw_actual,
            "underwater_classes_match": (uw_actual == uw_expected)
            if uw_actual is not None
            else None,
            "contamination_threshold_default": waste_contamination.DEFAULT_CONTAMINATION_THRESHOLD,
        }

    @application.get("/classes")
    def classes() -> dict:
        return {"classes": to_public_metadata()}

    @application.get("/classes/underwater")
    def classes_underwater() -> dict:
        return {"classes": underwater_to_public_metadata()}

    application.include_router(ml_router)
    application.include_router(ml_router, prefix="/api")

    # Register marine route on the app as well (not only APIRouter) so POST /underwater and
    # POST /api/underwater always exist even if router wiring differs between deployments.
    @application.post("/underwater", response_model=PredictionResponse, tags=["classify"])
    async def classify_marine_root(file: UploadFile = File(...)) -> PredictionResponse:
        return await _predict_underwater(file)

    @application.post("/api/underwater", response_model=PredictionResponse, tags=["classify"])
    async def classify_marine_api_path(file: UploadFile = File(...)) -> PredictionResponse:
        return await _predict_underwater(file)

    return application


app = create_app()
