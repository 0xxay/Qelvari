"""
suricata_bridge.py — Real-Time Qelvari <-> Suricata NIDS / SOC / SIEM Bridge Engine.

Connects a live Suricata sensor (`/var/log/suricata/eve.json`) to Qelvari's privacy-preserving
federated PyTorch checkpoints (`.pt`), providing:
  1. Incremental stateful `eve.json` flow tailing (handles log rotation & sliding burst context).
  2. Real-time neural flow classification + `Gradient x Input` XAI + PSI Concept-Drift scoring.
  3. Closed-loop Suricata dynamic rule synthesis (`qelvari_dynamic.rules`, `sid:9400001+`) with
     zero-downtime live hot-reload (`suricatasc` or `SIGUSR2`).
  4. Enterprise SOC / SIEM output streams:
     - Elastic Common Schema (`ECS 8.x` NDJSON) for Elastic / OpenSearch / Splunk / Wazuh
     - ArcSight / QRadar / Sentinel Common Event Format (`CEF:0`) + optional UDP Syslog push
     - OASIS `STIX 2.1` Cyber Threat Intelligence (`bundle` of `indicator` + `sighting`)
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import signal
import socket
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from . import get_storage_root
from .client import CLIENT_IDENTITIES
from .federated_runner import run_federated_experiment
from .models import predict_flows_from_dataframe, resolve_dataset_checkpoint
from .soc_engine import parse_zeek_suricata_json_bytes


def resolve_default_eve_path() -> Path:
    env_p = os.environ.get("QELVARI_EVE_PATH", "").strip()
    if env_p:
        return Path(env_p)
    sys_eve = Path("/var/log/suricata/eve.json")
    if sys_eve.exists() or sys_eve.parent.exists():
        return sys_eve
    return get_storage_root() / "suricata" / "eve.json"


def resolve_default_dynamic_rules_path() -> Path:
    env_r = os.environ.get("QELVARI_DYNAMIC_RULES_PATH", "").strip()
    if env_r:
        return Path(env_r)
    sys_rules_dir = Path("/var/lib/suricata/rules")
    if sys_rules_dir.exists() and os.access(sys_rules_dir, os.W_OK):
        return sys_rules_dir / "qelvari_dynamic.rules"
    return get_storage_root() / "suricata" / "qelvari_dynamic.rules"


def resolve_default_siem_dir() -> Path:
    env_s = os.environ.get("QELVARI_SIEM_DIR", "").strip()
    if env_s:
        return Path(env_s)
    return get_storage_root() / "suricata" / "siem"


def _iso_utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def format_ecs_alert(row: Dict[str, Any], silo_name: str, dataset: str, model_type: str) -> Dict[str, Any]:
    """Formats an intrusion row into Elastic Common Schema (`ECS 8.11`) JSON for SIEM ingestion."""
    conf = float(row.get("Threat_Confidence", 0.0))
    sev = 90 if conf >= 0.90 else (75 if conf >= 0.75 else 55)
    dport_raw = str(row.get("Dst_Port", "0"))
    dport = int(dport_raw) if dport_raw.isdigit() else 0
    return {
        "@timestamp": _iso_utc_now(),
        "ecs": {"version": "8.11.0"},
        "event": {
            "kind": "alert",
            "category": ["intrusion_detection", "network"],
            "type": ["denied" if conf >= 0.80 else "info"],
            "module": "qelvari.suricata_bridge",
            "dataset": f"qelvari.{dataset.lower()}",
            "severity": sev,
            "risk_score": round(conf * 100.0, 2),
        },
        "observer": {
            "vendor": "Qelvari",
            "product": "PPFL-IDS Suricata Bridge",
            "version": "2.7.0",
            "name": silo_name,
        },
        "source": {"ip": str(row.get("Src_IP", "0.0.0.0"))},
        "destination": {"ip": str(row.get("Dst_IP", "0.0.0.0")), "port": dport},
        "network": {"transport": str(row.get("Proto", "TCP")).lower()},
        "qelvari": {
            "silo_identity": silo_name,
            "model_backbone": model_type,
            "verdict": str(row.get("Verdict", "INTRUSION")),
            "attack_category": str(row.get("Predicted_Class", "Attack")),
            "confidence": round(conf, 4),
            "primary_signal": str(row.get("Primary_Anomaly_Signal", "")),
            "xai_attribution": str(row.get("XAI_Top_Attribution", "")),
            "mitigation_action": str(row.get("Mitigation_Action", "")),
            "pqc_verified_model": True,
        },
    }


def format_cef_alert(row: Dict[str, Any], silo_name: str, model_type: str) -> str:
    """Formats an intrusion row into ArcSight / QRadar / Sentinel Common Event Format (`CEF:0`)."""
    conf = float(row.get("Threat_Confidence", 0.0))
    sev = 9 if conf >= 0.90 else (7 if conf >= 0.75 else 5)
    cls_name = str(row.get("Predicted_Class", "Attack")).replace("|", " ")
    src_ip = str(row.get("Src_IP", "0.0.0.0"))
    dst_ip = str(row.get("Dst_IP", "0.0.0.0"))
    dport = str(row.get("Dst_Port", "0"))
    proto = str(row.get("Proto", "TCP")).upper()
    xai = str(row.get("XAI_Top_Attribution", "")).replace("=", ":").replace("|", ";")
    sig_id = 9400000 + (abs(hash(cls_name)) % 999)
    return (
        f"CEF:0|Qelvari|PPFL-IDS|2.7.0|{sig_id}|Federated AI {cls_name} Detected|{sev}|"
        f"src={src_ip} dst={dst_ip} dpt={dport} proto={proto} "
        f"cs1Label=SiloIdentity cs1={silo_name} cs2Label=ModelBackbone cs2={model_type} "
        f"cs3Label=XAIAttribution cs3={xai} cfp1Label=ThreatConfidence cfp1={conf:.4f}"
    )


def build_stix21_bundle(alerts: List[Dict[str, Any]], silo_name: str) -> Dict[str, Any]:
    """Constructs an OASIS `STIX 2.1` Threat Intelligence Bundle (`identity`, `indicator`, `sighting`)."""
    now = _iso_utc_now()
    ident_id = f"identity--{uuid.uuid5(uuid.NAMESPACE_DNS, f'qelvari.{silo_name}')}"
    objects: List[Dict[str, Any]] = [
        {
            "type": "identity",
            "spec_version": "2.1",
            "id": ident_id,
            "created": now,
            "modified": now,
            "name": silo_name,
            "identity_class": "organization",
        }
    ]
    seen_ips = set()
    for al in alerts[-100:]:
        verdict = str(al.get("Verdict") or al.get("qelvari", {}).get("verdict") or "INTRUSION")
        if verdict != "INTRUSION":
            continue
        src_ip = str(al.get("Src_IP") or al.get("source", {}).get("ip") or "")
        if not src_ip or src_ip in ("-", "0.0.0.0") or src_ip in seen_ips:
            continue
        seen_ips.add(src_ip)
        cls_name = str(al.get("Predicted_Class") or al.get("qelvari", {}).get("attack_category") or "Intrusion")
        conf = float(al.get("Threat_Confidence") or al.get("qelvari", {}).get("confidence") or 0.85)
        ind_uuid = uuid.uuid5(uuid.NAMESPACE_URL, f"qelvari-indicator-{src_ip}-{cls_name}")
        ind_id = f"indicator--{ind_uuid}"
        addr_kind = "ipv6-addr" if ":" in src_ip else "ipv4-addr"
        objects.append(
            {
                "type": "indicator",
                "spec_version": "2.1",
                "id": ind_id,
                "created": now,
                "modified": now,
                "created_by_ref": ident_id,
                "name": f"Qelvari Federated IDS: {cls_name} from {src_ip}",
                "description": f"Flagged by Qelvari PPFL-IDS ({silo_name}) with confidence {conf:.4f}",
                "indicator_types": ["malicious-activity", "anomalous-activity"],
                "pattern": f"[{addr_kind}:value = '{src_ip}']",
                "pattern_type": "stix",
                "valid_from": now,
                "confidence": int(round(conf * 100)),
            }
        )
        objects.append(
            {
                "type": "sighting",
                "spec_version": "2.1",
                "id": f"sighting--{uuid.uuid4()}",
                "created": now,
                "modified": now,
                "sighting_of_ref": ind_id,
                "where_sighted_refs": [ident_id],
                "count": 1,
            }
        )

    return {
        "type": "bundle",
        "id": f"bundle--{uuid.uuid4()}",
        "objects": objects,
    }


class SuricataBridgeEngine:
    """
    Stateful bridge between Suricata `eve.json` and Qelvari federated PyTorch inference.
    Safe for both continuous background daemon operation and on-demand `/api/suricata/poll` calls.
    """

    def __init__(
        self,
        eve_path: Optional[Path] = None,
        dynamic_rules_path: Optional[Path] = None,
        siem_dir: Optional[Path] = None,
        dataset_name: str = "unsw",
        client_id: int = 0,
        min_rule_confidence: float = 0.72,
        rule_action: str = "alert",
        auto_reload_suricata: bool = True,
        syslog_target: Optional[Tuple[str, int]] = None,
    ) -> None:
        self.eve_path = Path(eve_path) if eve_path else resolve_default_eve_path()
        self.dynamic_rules_path = Path(dynamic_rules_path) if dynamic_rules_path else resolve_default_dynamic_rules_path()
        self.siem_dir = Path(siem_dir) if siem_dir else resolve_default_siem_dir()
        self.siem_dir.mkdir(parents=True, exist_ok=True)
        self.dynamic_rules_path.parent.mkdir(parents=True, exist_ok=True)

        self.dataset_name = "cicids" if dataset_name.lower() == "cicids" else "unsw"
        self.client_id = max(0, min(4, int(client_id)))
        self.silo_name = CLIENT_IDENTITIES[self.client_id]["name"]
        self.min_rule_confidence = float(min_rule_confidence)
        self.rule_action = "drop" if str(rule_action).lower() == "drop" else "alert"
        self.auto_reload_suricata = bool(auto_reload_suricata)
        self.syslog_target = syslog_target

        self._lock = threading.Lock()
        self._file_offset: int = 0
        self._file_inode: Optional[int] = None
        self._initialized_tail: bool = False
        self._context_lines: Deque[str] = collections.deque(maxlen=240)
        self._recent_rows: Deque[Dict[str, Any]] = collections.deque(maxlen=200)
        self._recent_ecs_alerts: Deque[Dict[str, Any]] = collections.deque(maxlen=200)
        self._active_rules: Dict[Tuple[str, str, str], str] = {}
        self._next_sid: int = 9_400_001

        self.total_flows_ingested: int = 0
        self.total_intrusions_flagged: int = 0
        self.total_suricata_native_alerts: int = 0
        self.suricata_reloads_triggered: int = 0
        self.last_reload_method: str = "none"
        self.last_poll_utc: Optional[str] = None
        self.last_drift: Dict[str, Any] = {"psi": 0.0, "status": "STABLE", "retrain_recommended": False}
        self._load_existing_rules()

    def _load_existing_rules(self) -> None:
        if not self.dynamic_rules_path.exists():
            return
        try:
            for line in self.dynamic_rules_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#") and "sid:" in s:
                    key_hash = hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]
                    self._active_rules[("restored", key_hash, "any")] = s
                    self._next_sid += 1
        except Exception:
            pass

    @staticmethod
    def detect_suricata_process() -> Dict[str, Any]:
        """Checks whether a live Suricata daemon (`Suricata-Main` / `suricata`) is running."""
        pids: List[int] = []
        version_str = None
        if os.name != "nt":
            for cmd in (["pgrep", "-x", "Suricata-Main"], ["pidof", "suricata"], ["pgrep", "-x", "suricata"]):
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
                    if proc.returncode == 0 and proc.stdout.strip():
                        pids = [int(x) for x in proc.stdout.split() if x.strip().isdigit()]
                        if pids:
                            break
                except Exception:
                    pass
            try:
                vproc = subprocess.run(["suricata", "-V"], capture_output=True, text=True, timeout=2)
                if vproc.returncode == 0:
                    version_str = vproc.stdout.strip()
            except Exception:
                pass
        return {
            "running": len(pids) > 0,
            "pids": pids,
            "version": version_str,
        }

    def reload_suricata_rules(self) -> Tuple[bool, str]:
        """Triggers zero-downtime live rule reload in Suricata via `suricatasc` or `SIGUSR2`."""
        if os.name == "nt":
            return False, "windows_host_dry_run"

        # 1. Try Suricata control socket first (`suricatasc -c reload-rules`)
        try:
            sc = subprocess.run(
                ["suricatasc", "-c", "reload-rules"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if sc.returncode == 0 and "OK" in sc.stdout:
                self.suricata_reloads_triggered += 1
                self.last_reload_method = "suricatasc"
                return True, "suricatasc:reload-rules"
        except Exception:
            pass

        # 2. Fallback to POSIX `SIGUSR2` on live Suricata PID(s)
        info = self.detect_suricata_process()
        if info["pids"]:
            signaled = 0
            for pid in info["pids"]:
                try:
                    os.kill(pid, signal.SIGUSR2)
                    signaled += 1
                except PermissionError:
                    try:
                        subprocess.run(["sudo", "-n", "kill", "-USR2", str(pid)], check=True, timeout=2)
                        signaled += 1
                    except Exception:
                        pass
                except Exception:
                    pass
            if signaled > 0:
                self.suricata_reloads_triggered += 1
                self.last_reload_method = f"SIGUSR2(pid={info['pids'][0]})"
                return True, self.last_reload_method

        return False, "suricata_not_running_rule_staged"

    def _ensure_checkpoint(self) -> Path:
        ckpt = resolve_dataset_checkpoint(self.dataset_name)
        if ckpt is not None and ckpt.exists():
            return ckpt
        run_federated_experiment(
            dataset_name=self.dataset_name,
            num_rounds=2,
            local_epochs=2,
            model_type="resnet",
            dp_enabled=False,
            secagg_enabled=True,
            defense_strategy="multi_krum",
        )
        ckpt = resolve_dataset_checkpoint(self.dataset_name)
        if ckpt is None:
            raise FileNotFoundError(f"Unable to initialize Qelvari checkpoint for {self.dataset_name}")
        return ckpt

    def _read_new_eve_lines(self, from_start: bool = False, max_bytes: int = 512_000) -> List[str]:
        if not self.eve_path.exists():
            return []

        stat = self.eve_path.stat()
        inode = getattr(stat, "st_ino", None)
        size = stat.st_size

        if from_start:
            read_pos = max(0, size - max_bytes)
        elif not self._initialized_tail:
            # On initial attach, inspect up to the most recent 128 KB so active traffic appears immediately
            read_pos = max(0, size - 131_072)
            self._initialized_tail = True
        else:
            if (self._file_inode is not None and inode != self._file_inode) or size < self._file_offset:
                read_pos = 0
            else:
                read_pos = self._file_offset

        if size <= read_pos:
            self._file_offset = size
            self._file_inode = inode
            return []

        with open(self.eve_path, "rb") as fh:
            fh.seek(read_pos)
            chunk = fh.read(min(max_bytes, size - read_pos))
            new_pos = fh.tell()

        # Avoid consuming a half-written trailing JSON line
        if not chunk.endswith(b"\n"):
            last_nl = chunk.rfind(b"\n")
            if last_nl == -1:
                return []
            new_pos = read_pos + last_nl + 1
            chunk = chunk[: last_nl + 1]

        self._file_offset = new_pos
        self._file_inode = inode

        lines: List[str] = []
        for raw_line in chunk.decode("utf-8", errors="replace").splitlines():
            s = raw_line.strip()
            if not s.startswith("{"):
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            ev_t = str(obj.get("event_type", "")).lower()
            if ev_t == "alert":
                self.total_suricata_native_alerts += 1
            if ev_t in {"flow", "netflow", "alert", "drop"} and (obj.get("src_ip") or obj.get("id.orig_h")):
                lines.append(s)
        return lines

    def _synthesize_and_persist_rules(self, intrusion_rows: List[Dict[str, Any]]) -> List[str]:
        newly_added: List[str] = []
        local_ips = {"-", "0.0.0.0", "127.0.0.1", "::1"}
        try:
            local_ips.add(socket.gethostbyname(socket.gethostname()))
        except Exception:
            pass
        for row in intrusion_rows:
            conf = float(row.get("Threat_Confidence", 0.0))
            if conf < self.min_rule_confidence:
                continue
            src_ip = str(row.get("Src_IP", "")).strip()
            dst_ip = str(row.get("Dst_IP", "")).strip()
            if not src_ip or src_ip in local_ips or src_ip == dst_ip:
                continue
            proto = str(row.get("Proto", "tcp")).lower()
            if proto not in ("tcp", "udp", "icmp"):
                proto = "ip"
            cls_name = str(row.get("Predicted_Class", "Intrusion")).replace('"', "")
            sig_feat = str(row.get("Primary_Anomaly_Signal", "anomaly")).split(" ")[0]

            # Dedup by `(src_ip, proto, cls_name)` so port scans across 50 ports get ONE blanket host rule (`any` port)!
            dedup_key = (src_ip, proto, cls_name)
            if dedup_key in self._active_rules:
                continue

            sid = self._next_sid
            self._next_sid += 1
            rule_line = (
                f'{self.rule_action} {proto} {src_ip} any -> $HOME_NET any '
                f'(msg:"QELVARI [AI-IDS] {cls_name} from {src_ip} ({sig_feat}, conf={conf:.2f})"; '
                f'classtype:attempted-recon; sid:{sid}; rev:1;)'
            )
            self._active_rules[dedup_key] = rule_line
            newly_added.append(rule_line)

        if newly_added:
            header = (
                "# Auto-generated by Qelvari Privacy-Preserving Federated IDS (Suricata Bridge)\n"
                f"# Silo: {self.silo_name} | Updated: {_iso_utc_now()}\n"
            )
            body = "\n".join(self._active_rules.values()) + "\n"
            self.dynamic_rules_path.write_text(header + body, encoding="utf-8")
            if self.auto_reload_suricata:
                self.reload_suricata_rules()
        return newly_added

    def _emit_siem_artifacts(self, intrusion_rows: List[Dict[str, Any]], model_type: str) -> None:
        if not intrusion_rows:
            return

        ecs_file = self.siem_dir / "qelvari_siem_ecs.jsonl"
        cef_file = self.siem_dir / "qelvari_siem.cef"
        stix_file = self.siem_dir / "qelvari_stix21_bundle.json"

        ecs_lines: List[str] = []
        cef_lines: List[str] = []

        for row in intrusion_rows:
            ecs_obj = format_ecs_alert(row, self.silo_name, self.dataset_name, model_type)
            cef_str = format_cef_alert(row, self.silo_name, model_type)
            self._recent_ecs_alerts.append(ecs_obj)
            ecs_lines.append(json.dumps(ecs_obj))
            cef_lines.append(cef_str)

            if self.syslog_target is not None:
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    pri_msg = f"<132>1 {_iso_utc_now()} qelvari-sensor qelvari - - - {cef_str}".encode("utf-8")
                    sock.sendto(pri_msg, self.syslog_target)
                    sock.close()
                except Exception:
                    pass

        with open(ecs_file, "a", encoding="utf-8") as fh:
            fh.write("\n".join(ecs_lines) + "\n")
        with open(cef_file, "a", encoding="utf-8") as fh:
            fh.write("\n".join(cef_lines) + "\n")

        bundle = build_stix21_bundle(list(self._recent_rows), self.silo_name)
        stix_file.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    def poll_once(self, from_start: bool = False, mia_defense: bool = False) -> Dict[str, Any]:
        """
        Reads newly appended Suricata `eve.json` flow events, evaluates them with Qelvari's
        federated PyTorch model alongside recent sliding-window context, updates SIEM files
        and `qelvari_dynamic.rules`, and returns a rich SOC telemetry snapshot.
        """
        with self._lock:
            self.last_poll_utc = _iso_utc_now()
            new_lines = self._read_new_eve_lines(from_start=from_start)
            new_count = len(new_lines)

            if new_count > 0:
                prior_context = list(self._context_lines)
                for ln in new_lines:
                    self._context_lines.append(ln)

                combined_lines = (prior_context + new_lines)[-240:]
                raw_payload = ("\n".join(combined_lines)).encode("utf-8")
                df_all = parse_zeek_suricata_json_bytes(raw_payload, dataset_name=self.dataset_name)
                ckpt_path = self._ensure_checkpoint()
                verdicts_df, ckpt_meta = predict_flows_from_dataframe(
                    df_all,
                    checkpoint_path=ckpt_path,
                    mia_defense_eps=1.0 if mia_defense else None,
                    dataset_name=self.dataset_name,
                )

                # Slice out the newly arrived tail rows while keeping burst context features intact
                tail_n = min(len(verdicts_df), new_count)
                new_rows = verdicts_df.tail(tail_n).to_dict(orient="records")
                intrusion_rows = [r for r in new_rows if r.get("Verdict") == "INTRUSION"]

                self.total_flows_ingested += len(new_rows)
                self.total_intrusions_flagged += len(intrusion_rows)
                self.last_drift = ckpt_meta.get("concept_drift", self.last_drift)
                for r in new_rows:
                    r["Ingested_UTC"] = self.last_poll_utc
                    self._recent_rows.append(r)

                new_rules = self._synthesize_and_persist_rules(intrusion_rows)
                self._emit_siem_artifacts(intrusion_rows, str(ckpt_meta.get("model_type", "resnet")).upper())
            else:
                new_rules = []

            return self.status_snapshot(new_flows=new_count, newly_added_rules=new_rules)

    def status_snapshot(
        self,
        new_flows: int = 0,
        newly_added_rules: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        proc_info = self.detect_suricata_process()
        rows_list = list(reversed(self._recent_rows))
        return {
            "silo_identity": self.silo_name,
            "dataset": self.dataset_name.upper(),
            "eve_path": str(self.eve_path),
            "eve_exists": self.eve_path.exists(),
            "eve_size_bytes": self.eve_path.stat().st_size if self.eve_path.exists() else 0,
            "file_offset": self._file_offset,
            "suricata_daemon": proc_info,
            "dynamic_rules_path": str(self.dynamic_rules_path),
            "active_dynamic_rules_count": len(self._active_rules),
            "active_dynamic_rules": list(self._active_rules.values())[-12:],
            "newly_added_rules": newly_added_rules or [],
            "suricata_reloads_triggered": self.suricata_reloads_triggered,
            "last_reload_method": self.last_reload_method,
            "new_flows_in_poll": new_flows,
            "total_flows_ingested": self.total_flows_ingested,
            "total_intrusions_flagged": self.total_intrusions_flagged,
            "total_suricata_native_alerts": self.total_suricata_native_alerts,
            "last_poll_utc": self.last_poll_utc,
            "concept_drift": self.last_drift,
            "siem_outputs": {
                "ecs_jsonl": str(self.siem_dir / "qelvari_siem_ecs.jsonl"),
                "cef_syslog": str(self.siem_dir / "qelvari_siem.cef"),
                "stix21_bundle": str(self.siem_dir / "qelvari_stix21_bundle.json"),
            },
            "rows": rows_list[:120],
        }

    def export_siem_payload(self, fmt: str = "ecs") -> Tuple[str, str, str]:
        """Returns `(content, media_type, download_filename)` for SIEM/SOC export."""
        kind = fmt.lower().strip()
        if kind == "cef":
            p = self.siem_dir / "qelvari_siem.cef"
            content = p.read_text(encoding="utf-8") if p.exists() else "# No CEF alerts emitted yet.\n"
            return content, "text/plain; charset=utf-8", "qelvari_siem_alerts.cef"
        if kind == "stix":
            p = self.siem_dir / "qelvari_stix21_bundle.json"
            if p.exists():
                content = p.read_text(encoding="utf-8")
            else:
                content = json.dumps(build_stix21_bundle(list(self._recent_rows), self.silo_name), indent=2)
            return content, "application/json", "qelvari_stix21_bundle.json"
        if kind == "rules":
            p = self.dynamic_rules_path
            content = p.read_text(encoding="utf-8") if p.exists() else "# No dynamic Suricata rules generated yet.\n"
            return content, "text/plain; charset=utf-8", "qelvari_dynamic.rules"

        p = self.siem_dir / "qelvari_siem_ecs.jsonl"
        content = p.read_text(encoding="utf-8") if p.exists() else ""
        if not content and self._recent_ecs_alerts:
            content = "\n".join(json.dumps(x) for x in self._recent_ecs_alerts) + "\n"
        return content, "application/x-ndjson", "qelvari_siem_ecs.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Qelvari <-> Suricata Live NIDS/SOC/SIEM Bridge Daemon")
    parser.add_argument("--eve", type=str, default="", help="Path to Suricata eve.json")
    parser.add_argument("--rules", type=str, default="", help="Path to qelvari_dynamic.rules")
    parser.add_argument("--dataset", type=str, default="unsw", choices=["unsw", "cicids"])
    parser.add_argument("--client-id", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--interval", type=float, default=2.0, help="Polling interval in seconds")
    parser.add_argument("--action", type=str, default="alert", choices=["alert", "drop"])
    parser.add_argument("--min-conf", type=float, default=0.72)
    parser.add_argument("--syslog", type=str, default="", help="Optional UDP SIEM host:port (e.g. 127.0.0.1:514)")
    parser.add_argument("--once", action="store_true", help="Run a single poll from start of recent window and exit")
    args = parser.parse_args()

    syslog_ep: Optional[Tuple[str, int]] = None
    if args.syslog and ":" in args.syslog:
        h, p_str = args.syslog.rsplit(":", 1)
        syslog_ep = (h, int(p_str))

    bridge = SuricataBridgeEngine(
        eve_path=Path(args.eve) if args.eve else None,
        dynamic_rules_path=Path(args.rules) if args.rules else None,
        dataset_name=args.dataset,
        client_id=args.client_id,
        min_rule_confidence=args.min_conf,
        rule_action=args.action,
        syslog_target=syslog_ep,
    )

    print(f"[QELVARI-SURICATA] Bridge online for {bridge.silo_name}", flush=True)
    print(f"  EVE input   : {bridge.eve_path}", flush=True)
    print(f"  Dynamic IPS : {bridge.dynamic_rules_path} (action={bridge.rule_action})", flush=True)
    print(f"  SIEM dir    : {bridge.siem_dir}", flush=True)
    print("  Listening for live Suricata EVE network flows (Ctrl+C to stop)...\n", flush=True)

    if args.once:
        snap = bridge.poll_once(from_start=True)
        print(json.dumps({k: v for k, v in snap.items() if k != "rows"}, indent=2), flush=True)
        return

    try:
        while True:
            prev_alerts = bridge.total_suricata_native_alerts
            snap = bridge.poll_once()
            n_new = snap["new_flows_in_poll"]
            native_delta = snap["total_suricata_native_alerts"] - prev_alerts
            if n_new > 0 or native_delta > 0:
                print(
                    f"[{snap['last_poll_utc']}] +{n_new} EVE flows | "
                    f"AI Intrusions={snap['total_intrusions_flagged']} | "
                    f"Native Suricata Alerts={snap['total_suricata_native_alerts']} (+{native_delta}) | "
                    f"DynamicRules={snap['active_dynamic_rules_count']} | "
                    f"Reload={snap['last_reload_method']}",
                    flush=True,
                )
                for row in snap["rows"][: min(6, max(1, n_new))]:
                    tag = "!! INTRUSION !!" if row.get("Verdict") == "INTRUSION" else "   BENIGN      "
                    ep = row.get("Endpoint_5Tuple", "-")
                    conf = float(row.get("Threat_Confidence", 0.0))
                    cls_lbl = row.get("Predicted_Class", "-")
                    xai = row.get("Primary_Anomaly_Signal", "-")
                    print(f"    [{tag}] {ep:<40} | {cls_lbl:<14} | conf={conf:.4f} | signal={xai}", flush=True)
                for rline in snap.get("newly_added_rules", []):
                    print(f"    [SURICATA HOT-RELOAD -> {snap['last_reload_method']}] {rline}", flush=True)
            time.sleep(max(0.5, args.interval))
    except KeyboardInterrupt:
        print("\n[QELVARI-SURICATA] Bridge stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
