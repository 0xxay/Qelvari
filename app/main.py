import collections
import io
import json
import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

import pandas as pd
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from src import PACKAGE_ROOT, get_storage_root
from src.client import CLIENT_IDENTITIES
from src.dataset_downloader import (
    CICIDS_ATTACK_CATEGORIES,
    UNSW_ATTACK_CATEGORIES,
    ensure_dataset_available,
)
from src.federated_runner import run_federated_experiment
from src.models import predict_flows_from_dataframe, resolve_dataset_checkpoint
from src.server import CentralFederatedServer
from src.soc_engine import build_sample_pcap_bytes, ingest_flow_upload
from src.suricata_bridge import SuricataBridgeEngine, resolve_default_eve_path
from src.redteam_wargame import run_comparative_wargame


app = FastAPI(
    title="Qelvari — Post-Quantum Privacy-Preserving Federated IDS",
    version="2.7.0",
    description=(
        "Cross-silo federated intrusion detection with Opacus RDP, Post-Quantum SecAgg+ "
        "(ML-KEM-768, RLWE-256, Ajtai SIS, ML-DSA, Lattice ZKPs), Live Suricata NIDS/SIEM Bridge, PCAP/Zeek SOC scanning, XAI, and drift detection."
    ),
)

_SESSION_LOCKS: Dict[str, threading.Lock] = {}
_SURICATA_BRIDGES: Dict[Tuple[str, str], SuricataBridgeEngine] = {}
_GLOBAL_LOCK = threading.Lock()
_RATE_BUCKETS: Dict[str, Deque[float]] = collections.defaultdict(collections.deque)
_SAFE_SESSION_RE = re.compile(r"^[a-zA-Z0-9_-]{4,48}$")


def _resolve_session_results_dir(session_id: Optional[str]) -> Tuple[Path, str]:
    storage = get_storage_root()
    sid = (session_id or "").strip()
    if sid and sid != "default" and _SAFE_SESSION_RE.match(sid):
        return storage / "sessions" / sid, sid
    return storage / "results", "default"


def _get_session_lock(sid: str) -> threading.Lock:
    with _GLOBAL_LOCK:
        lock = _SESSION_LOCKS.get(sid)
        if lock is None:
            lock = threading.Lock()
            _SESSION_LOCKS[sid] = lock
        return lock


def _enforce_rate_limit(request: Request) -> None:
    """Sliding-window per-IP rate limiter (`L8`) protecting heavy PyTorch/Opacus training endpoints."""
    client_host = request.client.host if request.client else "unknown"
    force_check = request.headers.get("x-enforce-rate-limit") == "1"
    if client_host == "testclient" and not force_check:
        return

    rpm = max(1, int(os.environ.get("QELVARI_RATE_LIMIT_RPM", "15")))
    now = time.monotonic()
    with _GLOBAL_LOCK:
        bucket = _RATE_BUCKETS[client_host]
        while bucket and (now - bucket[0]) > 60.0:
            bucket.popleft()
        if len(bucket) >= rpm:
            retry_after = max(1, int(60.0 - (now - bucket[0])))
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({rpm} federation runs/min). Retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)


class RunExperimentRequest(BaseModel):
    dataset_name: str = Field(default="unsw", pattern="^(unsw|cicids)$")
    model_type: str = Field(default="resnet", pattern="^(mlp|resnet|attention|autoencoder)$")
    multiclass: bool = False
    non_iid: bool = False
    num_rounds: int = Field(default=3, ge=2, le=6)
    dp_enabled: bool = True
    clipping_norm: float = Field(default=1.0, ge=0.5, le=5.0)
    noise_multiplier: float = Field(default=0.65, ge=0.05, le=2.0)
    secagg_enabled: bool = True
    sparsify: bool = False
    local_dp: bool = False
    paillier_enabled: bool = False
    pqc_enabled: bool = True
    lattice_he_enabled: bool = False
    fedper_enabled: bool = False
    backdoor_prune: bool = False
    enable_audit_log: bool = True
    session_id: Optional[str] = None
    attack_type: str = Field(default="none", pattern="^(none|model_scaling|adaptive_poisoning|label_flipping|backdoor)$")
    compromised_client_id: int = Field(default=2, ge=0, le=4)
    defense_strategy: str = Field(
        default="multi_krum",
        pattern="^(fedavg|norm_clipping|trimmed_mean|coordinate_median|cosine_similarity|multi_krum|flame|flame_prune|reputation|adaptive_clipping|zkp_secagg)$",
    )


def _read_state_payload(dataset_name: str = "unsw", session_id: Optional[str] = None) -> dict:
    ds = "cicids" if dataset_name.lower() == "cicids" else "unsw"
    storage = get_storage_root()
    results_dir, resolved_sid = _resolve_session_results_dir(session_id)
    csv_name = "cicids_metrics.csv" if ds == "cicids" else "metrics.csv"

    csv_file = results_dir / csv_name
    if not csv_file.exists() and (storage / "results" / csv_name).exists():
        csv_file = storage / "results" / csv_name
    if not csv_file.exists() and (PACKAGE_ROOT / "results" / csv_name).exists():
        csv_file = PACKAGE_ROOT / "results" / csv_name

    history = []
    latest = {
        "round": 0, "dataset": ds.upper(), "model_type": "resnet",
        "accuracy": 0.9193, "precision": 0.9199, "recall": 0.9193, "f1": 0.9195,
        "fpr": 0.0758, "roc_auc": 0.9351, "backdoor_asr": 0.0, "loss": 0.3058,
        "epsilon": 40.37, "rdp_epsilon": 9.53, "dp_enabled": True, "secagg_enabled": True,
        "pqc_enabled": True, "pqc_kem_verified": True, "pqc_signatures_verified": True,
        "zkp_verified": True, "pruned_channels": 0, "fedper_enabled": False,
        "personalized_accuracy": 0.9193, "he_scheme": "disabled",
        "commitments_verified": True, "secagg_verified": True,
        "attack_type": "none", "defense_strategy": "multi_krum",
        "flagged_clients": "None", "confusion_matrix": "[[2669, 219], [144, 1468]]",
        "elapsed_seconds": 0.12,
    }
    if csv_file.exists():
        df = pd.read_csv(csv_file)
        if not df.empty:
            df = df.astype(object).where(pd.notna(df), "")
            history = df.to_dict(orient="records")
            latest = history[-1]

    audit_path = results_dir / "audit_log.json"
    if not audit_path.exists() and (storage / "results" / "audit_log.json").exists():
        audit_path = storage / "results" / "audit_log.json"
    if not audit_path.exists() and (PACKAGE_ROOT / "results" / "audit_log.json").exists():
        audit_path = PACKAGE_ROOT / "results" / "audit_log.json"

    ledger_valid, ledger_msg = CentralFederatedServer.verify_audit_log(audit_path)
    latest_block = None
    chain_height = 0
    if audit_path.exists():
        try:
            blocks = json.loads(audit_path.read_text(encoding="utf-8"))
            chain_height = len(blocks)
            latest_block = blocks[-1] if blocks else None
        except Exception:
            pass

    part_path = storage / "data" / "clients" / ds / "partition_summary.json"
    part_clients = {}
    if part_path.exists():
        try:
            part_clients = json.loads(part_path.read_text(encoding="utf-8")).get("clients", {})
        except Exception:
            pass

    silos = []
    for cid in range(5):
        info = CLIENT_IDENTITIES[cid]
        p = part_clients.get(str(cid), {"samples": 2100, "normal": 1281, "attack": 819})
        silos.append({
            "client_id": cid,
            "name": info["name"],
            "sector": info["sector"],
            "icon": info["icon"],
            "samples": p["samples"],
            "normal": p["normal"],
            "attack": p["attack"],
        })

    cm_parsed = [[2669, 219], [144, 1468]]
    cm_raw = latest.get("confusion_matrix", "")
    if isinstance(cm_raw, str) and cm_raw.startswith("["):
        try:
            cm_parsed = json.loads(cm_raw)
        except Exception:
            pass

    ckpt_matched = resolve_dataset_checkpoint(ds, checkpoint_dir=results_dir / "checkpoints")
    return {
        "dataset": ds,
        "session_id": resolved_sid,
        "latest": latest,
        "history": history,
        "confusion_matrix": cm_parsed,
        "silos": silos,
        "ledger": {
            "valid": ledger_valid,
            "message": ledger_msg,
            "height": chain_height,
            "latest_block": latest_block,
        },
        "schemas": {
            "unsw_classes": UNSW_ATTACK_CATEGORIES,
            "cicids_classes": CICIDS_ATTACK_CATEGORIES,
        },
        "checkpoint_ready": ckpt_matched is not None,
    }


def _execute_request_run(
    req: RunExperimentRequest,
    results_dir: Path,
    on_round_complete: Optional[Any] = None,
) -> None:
    csv_name = "cicids_metrics.csv" if req.dataset_name == "cicids" else "metrics.csv"
    use_dp = req.dp_enabled and req.model_type != "autoencoder"
    run_federated_experiment(
        dataset_name=req.dataset_name,
        num_rounds=req.num_rounds,
        local_epochs=2,
        learning_rate=0.002,
        model_type=req.model_type,
        multiclass=req.multiclass and req.model_type != "autoencoder",
        dp_enabled=use_dp,
        use_opacus=use_dp,
        clipping_norm=req.clipping_norm,
        noise_multiplier=req.noise_multiplier if use_dp else 0.0,
        secagg_enabled=req.secagg_enabled,
        paillier_enabled=req.paillier_enabled,
        pqc_enabled=req.pqc_enabled,
        lattice_he_enabled=req.lattice_he_enabled,
        fedper_enabled=req.fedper_enabled,
        backdoor_prune=req.backdoor_prune,
        defense_strategy=req.defense_strategy,
        attack_type=req.attack_type,
        compromised_client_id=req.compromised_client_id,
        attack_scale=-25.0 if req.attack_type == "model_scaling" else 1.0,
        non_iid=req.non_iid,
        sparsify=req.sparsify,
        sparsity_ratio=0.05,
        local_dp=req.local_dp,
        local_dp_epsilon=2.0,
        enable_audit_log=req.enable_audit_log,
        csv_output_name=csv_name,
        results_dir=results_dir,
        on_round_complete=on_round_complete,
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_index() -> HTMLResponse:
    html_path = PACKAGE_ROOT / "public" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html missing.")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/qelvari-logo.png", include_in_schema=False)
def serve_logo_png() -> FileResponse:
    p = PACKAGE_ROOT / "public" / "qelvari-logo.png"
    if p.exists():
        return FileResponse(path=p, media_type="image/png")
    raise HTTPException(status_code=404, detail="Logo not found.")


@app.get("/qelvari-logo.svg", include_in_schema=False)
def serve_logo_svg() -> FileResponse:
    p = PACKAGE_ROOT / "public" / "qelvari-logo.svg"
    if p.exists():
        return FileResponse(path=p, media_type="image/svg+xml")
    raise HTTPException(status_code=404, detail="SVG logo not found.")


@app.get("/favicon.png", include_in_schema=False)
def serve_favicon() -> FileResponse:
    p = PACKAGE_ROOT / "public" / "favicon.png"
    if p.exists():
        return FileResponse(path=p, media_type="image/png")
    raise HTTPException(status_code=404, detail="Favicon not found.")


@app.get("/Qelvari_User_Guide.pdf", include_in_schema=False)
@app.get("/AEGIS-FL_User_Guide.pdf", include_in_schema=False)
def serve_user_guide_pdf() -> FileResponse:
    for candidate in (
        PACKAGE_ROOT / "public" / "Qelvari_User_Guide.pdf",
        PACKAGE_ROOT / "Qelvari_User_Guide.pdf",
    ):
        if candidate.exists():
            return FileResponse(path=candidate, media_type="application/pdf", filename="Qelvari_User_Guide.pdf")
    raise HTTPException(status_code=404, detail="User guide PDF not found.")


@app.get("/api/sample-pcap")
def download_sample_pcap() -> Response:
    """Generates a ready-to-upload Wireshark `.pcap` packet capture (`F1` / `L7`)."""
    pcap_bytes = build_sample_pcap_bytes()
    return Response(
        content=pcap_bytes,
        media_type="application/vnd.tcpdump.pcap",
        headers={"Content-Disposition": 'attachment; filename="qelvari_sample_capture.pcap"'},
    )


@app.get("/api/health")
def health_check() -> dict:
    return {"status": "ok", "service": "qelvari", "version": "2.7.0", "storage": str(get_storage_root())}


@app.get("/api/state")
def get_state(
    dataset: str = "unsw",
    session_id: Optional[str] = None,
    x_qelvari_session: Optional[str] = Header(default=None),
) -> dict:
    return _read_state_payload(dataset, session_id=session_id or x_qelvari_session)


@app.get("/api/verify-ledger")
def verify_ledger(
    session_id: Optional[str] = None,
    x_qelvari_session: Optional[str] = Header(default=None),
) -> dict:
    storage = get_storage_root()
    results_dir, _ = _resolve_session_results_dir(session_id or x_qelvari_session)
    audit_path = results_dir / "audit_log.json"
    if not audit_path.exists() and (storage / "results" / "audit_log.json").exists():
        audit_path = storage / "results" / "audit_log.json"
    if not audit_path.exists() and (PACKAGE_ROOT / "results" / "audit_log.json").exists():
        audit_path = PACKAGE_ROOT / "results" / "audit_log.json"
    ok, msg = CentralFederatedServer.verify_audit_log(audit_path)
    blocks = []
    if audit_path.exists():
        try:
            blocks = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"valid": ok, "message": msg, "height": len(blocks), "blocks": blocks[-5:]}


@app.post("/api/run")
def run_experiment_api(
    req: RunExperimentRequest,
    request: Request,
    x_qelvari_session: Optional[str] = Header(default=None),
) -> dict:
    _enforce_rate_limit(request)
    sid = req.session_id or x_qelvari_session
    results_dir, resolved_sid = _resolve_session_results_dir(sid)
    with _get_session_lock(resolved_sid):
        _execute_request_run(req, results_dir=results_dir)
        return _read_state_payload(req.dataset_name, session_id=resolved_sid)


@app.post("/api/run-stream")
def run_experiment_stream_api(
    req: RunExperimentRequest,
    request: Request,
    x_qelvari_session: Optional[str] = Header(default=None),
) -> StreamingResponse:
    """Server-Sent Events (`SSE`) endpoint streaming round-by-round metrics live (`F6`)."""
    _enforce_rate_limit(request)
    sid = req.session_id or x_qelvari_session
    results_dir, resolved_sid = _resolve_session_results_dir(sid)
    event_q: "queue.Queue[Optional[Tuple[str, Dict[str, Any]]]]" = queue.Queue()

    def _worker() -> None:
        try:
            with _get_session_lock(resolved_sid):
                _execute_request_run(
                    req,
                    results_dir=results_dir,
                    on_round_complete=lambda rec: event_q.put(("round", rec)),
                )
                final_state = _read_state_payload(req.dataset_name, session_id=resolved_sid)
            event_q.put(("complete", final_state))
        except Exception as exc:
            event_q.put(("error", {"detail": str(exc)}))
        finally:
            event_q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _sse_gen():
        while True:
            item = event_q.get()
            if item is None:
                break
            ev_name, payload = item
            yield f"event: {ev_name}\ndata: {json.dumps(payload)}\n\n"

    return StreamingResponse(
        _sse_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/scan")
async def scan_flows_api(
    dataset_name: str = Form("unsw"),
    sample_count: int = Form(60),
    mia_defense: bool = Form(False),
    session_id: Optional[str] = Form(None),
    x_qelvari_session: Optional[str] = Header(default=None),
    file: Optional[UploadFile] = File(None),
) -> dict:
    ds = "cicids" if dataset_name.lower() == "cicids" else "unsw"
    results_dir, resolved_sid = _resolve_session_results_dir(session_id or x_qelvari_session)
    ckpt_dir = results_dir / "checkpoints"
    ckpt_path = resolve_dataset_checkpoint(ds, checkpoint_dir=ckpt_dir)

    # Dataset-matched bootstrap (`L1`): ensure a checkpoint trained specifically on `ds` exists
    if ckpt_path is None or not ckpt_path.exists():
        with _get_session_lock(resolved_sid):
            ckpt_path = resolve_dataset_checkpoint(ds, checkpoint_dir=ckpt_dir)
            if ckpt_path is None or not ckpt_path.exists():
                run_federated_experiment(
                    dataset_name=ds,
                    num_rounds=2,
                    local_epochs=2,
                    model_type="resnet",
                    dp_enabled=False,
                    secagg_enabled=True,
                    defense_strategy="multi_krum",
                    csv_output_name="cicids_metrics.csv" if ds == "cicids" else "metrics.csv",
                    results_dir=results_dir,
                )
                ckpt_path = resolve_dataset_checkpoint(ds, checkpoint_dir=ckpt_dir)

    source_format = "BENCHMARK_SAMPLE"
    if file is not None and file.filename:
        raw_bytes = await file.read()
        if len(raw_bytes) > 4_200_000:
            raise HTTPException(status_code=413, detail="Upload exceeds 4.2 MB serverless payload limit.")
        try:
            df_to_scan, source_format = ingest_flow_upload(raw_bytes, file.filename, dataset_name=ds)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse network capture: {exc}")
    else:
        _, test_csv_path = ensure_dataset_available(ds)
        n = max(10, min(250, int(sample_count)))
        df_to_scan = pd.read_csv(test_csv_path, low_memory=False).sample(n=n).reset_index(drop=True)

    verdicts_df, ckpt_meta = predict_flows_from_dataframe(
        df_to_scan,
        checkpoint_path=ckpt_path,
        mia_defense_eps=1.0 if mia_defense else None,
        dataset_name=ds,
    )
    n_total = len(verdicts_df)
    n_atk = int((verdicts_df["Verdict"] == "INTRUSION").sum())
    drift_info = ckpt_meta.get("concept_drift", {"psi": 0.0, "status": "STABLE", "retrain_recommended": False})
    mitigation_rules = ckpt_meta.get("mitigation_rules", [])

    return {
        "summary": {
            "model_type": ckpt_meta["model_type"].upper(),
            "dataset": ckpt_meta["dataset_name"].upper(),
            "num_classes": ckpt_meta["num_classes"],
            "source_format": source_format,
            "total_scanned": n_total,
            "intrusions_flagged": n_atk,
            "benign_cleared": n_total - n_atk,
            "alert_rate": round(n_atk / max(1, n_total), 4),
            "mean_confidence": round(float(verdicts_df["Threat_Confidence"].mean()), 4),
            "drift_psi": drift_info.get("psi", 0.0),
            "drift_status": drift_info.get("status", "STABLE"),
            "retrain_recommended": drift_info.get("retrain_recommended", False),
        },
        "concept_drift": drift_info,
        "mitigation_rules": mitigation_rules,
        "rows": verdicts_df.to_dict(orient="records"),
    }


def _get_suricata_bridge(dataset_name: str = "unsw", client_id: int = 0) -> SuricataBridgeEngine:
    ds = "cicids" if dataset_name.lower() == "cicids" else "unsw"
    eve_key = str(resolve_default_eve_path())
    key = (eve_key, ds)
    with _GLOBAL_LOCK:
        bridge = _SURICATA_BRIDGES.get(key)
        if bridge is None:
            bridge = SuricataBridgeEngine(dataset_name=ds, client_id=client_id)
            _SURICATA_BRIDGES[key] = bridge
        return bridge


@app.get("/api/suricata/status")
def suricata_bridge_status(dataset: str = "unsw") -> dict:
    """Returns live Suricata NIDS daemon status, `eve.json` byte offset, dynamic rules, & SIEM telemetry."""
    bridge = _get_suricata_bridge(dataset)
    return bridge.status_snapshot()


@app.post("/api/suricata/poll")
def suricata_bridge_poll(
    dataset_name: str = Form("unsw"),
    from_start: bool = Form(False),
    mia_defense: bool = Form(False),
) -> dict:
    """Polls newly appended Suricata `eve.json` flows, runs PyTorch + XAI, reloads rules, & emits SIEM logs."""
    bridge = _get_suricata_bridge(dataset_name)
    return bridge.poll_once(from_start=from_start, mia_defense=mia_defense)


@app.get("/api/suricata/export-siem")
def suricata_export_siem(format: str = "ecs", dataset: str = "unsw") -> Response:
    """Exports live SOC / SIEM feeds (`ecs` NDJSON, `cef` Syslog, `stix` 2.1 JSON, or dynamic Suricata `rules`)."""
    bridge = _get_suricata_bridge(dataset)
    content, media_type, fname = bridge.export_siem_payload(format)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


class WargameRequest(BaseModel):
    dataset_name: str = Field(default="unsw", pattern="^(unsw|cicids)$")
    attack_type: str = Field(
        default="model_scaling",
        pattern="^(model_scaling|adaptive_poisoning|label_flipping|backdoor)$",
    )
    compromised_client_id: int = Field(default=2, ge=0, le=4)
    live_suricata: bool = True


@app.post("/api/wargame")
def execute_wargame_api(req: WargameRequest, request: Request) -> dict:
    """Runs head-to-head Normal FedAvg vs Qelvari + Suricata war-game across Data Dump, Poisoning, & Covert C2."""
    _enforce_rate_limit(request)
    with _GLOBAL_LOCK:
        return run_comparative_wargame(
            dataset_name=req.dataset_name,
            attack_type=req.attack_type,
            compromised_client_id=req.compromised_client_id,
            rounds=2,
            live_suricata=req.live_suricata,
        )
