from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from ids_unsw.train import DEFAULT_MODEL_PATH, load_bundle, predict_frame

MODEL_PATH_ENV = "IDS_MODEL_PATH"


class FlowRecord(BaseModel):
    dur: float
    proto: str
    service: str
    state: str
    spkts: int
    dpkts: int
    sbytes: int
    dbytes: int
    rate: float
    sttl: int
    dttl: int
    sload: float
    dload: float
    sloss: int
    dloss: int
    sinpkt: float
    dinpkt: float
    sjit: float
    djit: float
    swin: int
    stcpb: int
    dtcpb: int
    dwin: int
    tcprtt: float
    synack: float
    ackdat: float
    smean: int
    dmean: int
    trans_depth: int
    response_body_len: int
    ct_srv_src: int
    ct_state_ttl: int
    ct_dst_ltm: int
    ct_src_dport_ltm: int
    ct_dst_sport_ltm: int
    ct_dst_src_ltm: int
    is_ftp_login: int
    ct_ftp_cmd: int
    ct_flw_http_mthd: int
    ct_src_ltm: int
    ct_srv_dst: int
    is_sm_ips_ports: int


class Prediction(BaseModel):
    attack: bool
    attack_category: str
    probability_attack: float


def create_app(model_path: Path | None = None) -> FastAPI:
    """Build the app; the model is loaded eagerly so a missing file fails at startup."""
    path = model_path or Path(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))
    bundle = load_bundle(path)

    app = FastAPI(title="UNSW-NB15 intrusion detection", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict", response_model=Prediction)
    def predict(record: FlowRecord) -> Prediction:
        X = pd.DataFrame([record.model_dump()])
        row = predict_frame(bundle, X).iloc[0]
        return Prediction(
            attack=bool(row["attack"]),
            attack_category=str(row["attack_category"]),
            probability_attack=float(row["probability_attack"]),
        )

    return app
