"""
soc_engine.py — Live SOC Telemetry Ingestion, Explainable AI (XAI), Mitigation Rule
Generation, and Continual Concept-Drift Detection for Qelvari.

Provides:
1. Pure-Python RFC `.pcap`, `.pcapng`, and Suricata/Zeek JSONL flow extractor (`ingest_flow_upload`)
   converting raw packet captures directly into UNSW-NB15 (42 features) or CICIDS2017 (78 features).
2. Batched `Gradient x Input` Explainable AI attribution (`compute_xai_attributions`) & automated
   Suricata IDS / `iptables` mitigation rule synthesis (`generate_mitigation_rules`).
3. Population Stability Index (PSI) + Z-Shift continual concept-drift detector (`compute_concept_drift`).
4. Sample binary Wireshark `.pcap` builder (`build_sample_pcap_bytes`) for instant SOC testing.
"""

from __future__ import annotations

import io
import json
import math
import socket
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .dataset_downloader import CICIDS_EXTRA_COLUMNS, normalize_real_csv


_PROTO_MAP = {1: "icmp", 6: "tcp", 17: "udp", 47: "gre", 89: "ospf", 132: "sctp"}
_PORT_SERVICE_MAP = {
    20: "ftp-data",
    21: "ftp",
    22: "ssh",
    25: "smtp",
    53: "dns",
    80: "http",
    110: "pop3",
    194: "irc",
    443: "ssl",
    465: "smtp",
    587: "smtp",
    993: "ssl",
    8080: "http",
    8443: "ssl",
}


# ---------------------------------------------------------------------------
# 1. Pure-Python `.pcap` / `.pcapng` & Suricata/Zeek JSON Flow Extractor
# ---------------------------------------------------------------------------

def _iter_pcap_packets(raw_bytes: bytes) -> List[Tuple[float, bytes, int]]:
    """
    Parses classic libpcap (`.pcap`, microsecond or nanosecond, little or big endian)
    and `.pcapng` (`Section Header` + `Enhanced/Simple Packet Block`) into
    `[(timestamp_sec, raw_frame, linktype), ...]`.
    """
    if len(raw_bytes) < 24:
        raise ValueError("Packet capture file is truncated (< 24 bytes).")

    magic_le = struct.unpack("<I", raw_bytes[:4])[0]
    packets: List[Tuple[float, bytes, int]] = []

    # Classic .pcap magic numbers
    if magic_le in (0xA1B2C3D4, 0xA1B23C4D, 0xD4C3B2A1, 0x4D3CB2A1):
        if magic_le in (0xA1B2C3D4, 0xA1B23C4D):
            endian = "<"
            ts_scale = 1e-9 if magic_le == 0xA1B23C4D else 1e-6
        else:
            endian = ">"
            ts_scale = 1e-9 if magic_le == 0x4D3CB2A1 else 1e-6

        linktype = struct.unpack(endian + "I", raw_bytes[20:24])[0]
        offset = 24
        n = len(raw_bytes)
        while offset + 16 <= n:
            ts_sec, ts_sub, incl_len, _ = struct.unpack(endian + "IIII", raw_bytes[offset : offset + 16])
            offset += 16
            if offset + incl_len > n:
                break
            frame = raw_bytes[offset : offset + incl_len]
            offset += incl_len
            packets.append((float(ts_sec) + float(ts_sub) * ts_scale, frame, linktype))
        return packets

    # PCAPNG Section Header Block (0x0A0D0D0A)
    if magic_le == 0x0A0D0D0A:
        offset = 0
        n = len(raw_bytes)
        endian = "<"
        linktype = 1
        ts_resol = 1e-6
        while offset + 12 <= n:
            blk_type = struct.unpack(endian + "I", raw_bytes[offset : offset + 4])[0]
            if blk_type == 0x0A0D0D0A and offset + 12 <= n:
                bom = struct.unpack("<I", raw_bytes[offset + 8 : offset + 12])[0]
                endian = "<" if bom == 0x1A2B3C4D else ">"
            blk_len = struct.unpack(endian + "I", raw_bytes[offset + 4 : offset + 8])[0]
            if blk_len < 12 or offset + blk_len > n:
                break
            body = raw_bytes[offset + 8 : offset + blk_len - 4]
            if blk_type == 0x00000001 and len(body) >= 8:  # Interface Description Block
                linktype = struct.unpack(endian + "H", body[:2])[0]
            elif blk_type == 0x00000006 and len(body) >= 20:  # Enhanced Packet Block
                _, ts_hi, ts_lo, cap_len, _ = struct.unpack(endian + "IIIII", body[:20])
                ts = ((ts_hi << 32) | ts_lo) * ts_resol
                frame = body[20 : 20 + cap_len]
                packets.append((float(ts), frame, linktype))
            elif blk_type == 0x00000003 and len(body) >= 4:  # Simple Packet Block
                orig_len = struct.unpack(endian + "I", body[:4])[0]
                frame = body[4 : 4 + min(len(body) - 4, orig_len)]
                packets.append((float(len(packets)) * 0.001, frame, linktype))
            offset += blk_len
        return packets

    raise ValueError("Unrecognized binary packet capture header (expected .pcap or .pcapng).")


def _decode_ipv4_packet(frame: bytes, linktype: int) -> Optional[Dict[str, Any]]:
    """Extracts IPv4 + L4 (TCP/UDP/ICMP/OSPF) metadata from Ethernet, Raw IP, or Linux SLL frames."""
    ip_offset = 0
    if linktype == 1:  # Ethernet
        if len(frame) < 14:
            return None
        eth_type = struct.unpack("!H", frame[12:14])[0]
        ip_offset = 14
        if eth_type == 0x8100 and len(frame) >= 18:  # 802.1Q VLAN
            eth_type = struct.unpack("!H", frame[16:18])[0]
            ip_offset = 18
        if eth_type != 0x0800:
            return None
    elif linktype == 113:  # Linux cooked capture (SLL)
        if len(frame) < 16:
            return None
        eth_type = struct.unpack("!H", frame[14:16])[0]
        if eth_type != 0x0800:
            return None
        ip_offset = 16
    elif linktype in (12, 101, 228):  # Raw IP / IPv4
        ip_offset = 0
    else:
        ip_offset = 14 if len(frame) >= 34 else 0

    ip_buf = frame[ip_offset:]
    if len(ip_buf) < 20:
        return None
    ver_ihl = ip_buf[0]
    if (ver_ihl >> 4) != 4:
        return None
    ihl = (ver_ihl & 0x0F) * 4
    if ihl < 20 or len(ip_buf) < ihl:
        return None

    total_len = struct.unpack("!H", ip_buf[2:4])[0] or len(ip_buf)
    ttl = int(ip_buf[8])
    proto_num = int(ip_buf[9])
    src_ip = socket.inet_ntoa(ip_buf[12:16])
    dst_ip = socket.inet_ntoa(ip_buf[16:20])

    l4 = ip_buf[ihl:]
    sport, dport, flags, win, seq, hdr_len = 0, 0, 0, 0, 0, 0
    if proto_num == 6 and len(l4) >= 20:  # TCP
        sport, dport, seq, _, off_flags, win = struct.unpack("!HHIIHH", l4[:16])
        hdr_len = ((off_flags >> 12) & 0x0F) * 4
        flags = off_flags & 0x01FF
    elif proto_num == 17 and len(l4) >= 8:  # UDP
        sport, dport = struct.unpack("!HH", l4[:4])
        hdr_len = 8

    return {
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "sport": int(sport),
        "dport": int(dport),
        "proto_num": proto_num,
        "proto": _PROTO_MAP.get(proto_num, "unas"),
        "bytes": int(max(len(ip_buf), total_len)),
        "payload_bytes": int(max(0, total_len - ihl - hdr_len)),
        "hdr_len": int(ihl + hdr_len),
        "ttl": ttl,
        "flags": int(flags),
        "win": int(win),
        "seq": int(seq),
    }


def _flows_to_dataframe(flows: List[Dict[str, Any]], dataset_name: str = "unsw") -> pd.DataFrame:
    """Projects bidirectional aggregated packet flows into UNSW-NB15 (42 features) or CICIDS2017 (78 features)."""
    if not flows:
        raise ValueError("No decodable IPv4 network flows found in uploaded file.")

    dst_counts: Dict[str, int] = {}
    src_counts: Dict[str, int] = {}
    srv_dst_counts: Dict[Tuple[str, int], int] = {}
    src_dport_counts: Dict[Tuple[str, int], int] = {}
    dst_sport_counts: Dict[Tuple[str, int], int] = {}

    for fl in flows:
        dst_counts[fl["dst_ip"]] = dst_counts.get(fl["dst_ip"], 0) + 1
        src_counts[fl["src_ip"]] = src_counts.get(fl["src_ip"], 0) + 1
        srv_dst_counts[(fl["dst_ip"], fl["dport"])] = srv_dst_counts.get((fl["dst_ip"], fl["dport"]), 0) + 1
        src_dport_counts[(fl["src_ip"], fl["dport"])] = src_dport_counts.get((fl["src_ip"], fl["dport"]), 0) + 1
        dst_sport_counts[(fl["dst_ip"], fl["sport"])] = dst_sport_counts.get((fl["dst_ip"], fl["sport"]), 0) + 1

    rows: List[Dict[str, Any]] = []
    ds = dataset_name.lower()

    for idx, fl in enumerate(flows, start=1):
        dur = max(1e-4, float(fl["end_ts"] - fl["start_ts"]))
        spkts = max(1, int(fl["spkts"]))
        dpkts = int(fl["dpkts"])
        sbytes = int(fl["sbytes"])
        dbytes = int(fl["dbytes"])
        tot_pkts = spkts + dpkts

        fwd_iats = np.diff(fl["fwd_ts"]) * 1000.0 if len(fl["fwd_ts"]) >= 2 else np.array([0.0])
        bwd_iats = np.diff(fl["bwd_ts"]) * 1000.0 if len(fl["bwd_ts"]) >= 2 else np.array([0.0])
        all_iats = np.diff(sorted(fl["fwd_ts"] + fl["bwd_ts"])) * 1e6 if tot_pkts >= 2 else np.array([0.0])

        service = _PORT_SERVICE_MAP.get(fl["dport"]) or _PORT_SERVICE_MAP.get(fl["sport"]) or "-"
        fin_cnt = int(fl["fin_cnt"])
        syn_cnt = int(fl["syn_cnt"])
        rst_cnt = int(fl["rst_cnt"])
        psh_cnt = int(fl["psh_cnt"])
        ack_cnt = int(fl["ack_cnt"])
        urg_cnt = int(fl["urg_cnt"])

        if rst_cnt > 0:
            state = "RST"
        elif fin_cnt > 0 and dpkts > 0:
            state = "FIN"
        elif dpkts == 0 and syn_cnt > 0:
            state = "REQ"
        elif dpkts == 0:
            state = "INT"
        else:
            state = "CON"

        if ds == "unsw":
            rows.append({
                "id": idx,
                "src_ip": fl["src_ip"],
                "dst_ip": fl["dst_ip"],
                "dst_port": fl["dport"],
                "dur": round(dur, 6),
                "proto": fl["proto"],
                "service": service,
                "state": state,
                "spkts": spkts,
                "dpkts": dpkts,
                "sbytes": sbytes,
                "dbytes": dbytes,
                "rate": round((tot_pkts - 1) / dur, 4),
                "sttl": fl["sttl"],
                "dttl": fl["dttl"],
                "sload": round((sbytes * 8.0) / dur, 2),
                "dload": round((dbytes * 8.0) / dur, 2),
                "sloss": max(0, syn_cnt - 1),
                "dloss": 0,
                "sinpkt": round(float(np.mean(fwd_iats)), 4),
                "dinpkt": round(float(np.mean(bwd_iats)), 4),
                "sjit": round(float(np.std(fwd_iats)), 4),
                "djit": round(float(np.std(bwd_iats)), 4),
                "swin": min(255, fl["swin"]),
                "stcpb": fl["sseq"],
                "dtcpb": fl["dseq"],
                "dwin": min(255, fl["dwin"]),
                "tcprtt": round(min(0.5, dur * 0.05), 5),
                "synack": round(min(0.25, dur * 0.025), 5),
                "ackdat": round(min(0.25, dur * 0.025), 5),
                "smean": max(40, sbytes // spkts),
                "dmean": max(0, dbytes // max(1, dpkts)) if dpkts > 0 else 0,
                "trans_depth": 1 if service == "http" and dbytes > 0 else 0,
                "response_body_len": float(max(0, dbytes - dpkts * 54)) if service == "http" else 0.0,
                "ct_srv_src": src_counts[fl["src_ip"]],
                "ct_state_ttl": 2 if (fl["sttl"] >= 200 and dpkts == 0) else (0 if dpkts > 0 else 1),
                "ct_dst_ltm": dst_counts[fl["dst_ip"]],
                "ct_src_dport_ltm": src_dport_counts[(fl["src_ip"], fl["dport"])],
                "ct_dst_sport_ltm": dst_sport_counts[(fl["dst_ip"], fl["sport"])],
                "ct_dst_src_ltm": srv_dst_counts[(fl["dst_ip"], fl["dport"])],
                "is_ftp_login": 1 if service == "ftp" and dpkts > 0 else 0,
                "ct_ftp_cmd": 1 if service == "ftp" else 0,
                "ct_flw_http_mthd": 1 if service == "http" else 0,
                "ct_src_ltm": src_counts[fl["src_ip"]],
                "ct_srv_dst": srv_dst_counts[(fl["dst_ip"], fl["dport"])],
                "is_sm_ips_ports": 1 if (fl["src_ip"] == fl["dst_ip"] and fl["sport"] == fl["dport"]) else 0,
            })
        else:
            dur_us = dur * 1e6
            fwd_lens = np.array(fl["fwd_lens"], dtype=np.float64)
            bwd_lens = np.array(fl["bwd_lens"], dtype=np.float64) if fl["bwd_lens"] else np.array([0.0])
            all_lens = np.array(fl["fwd_lens"] + fl["bwd_lens"], dtype=np.float64)
            row: Dict[str, Any] = {
                "src_ip": fl["src_ip"],
                "dst_ip": fl["dst_ip"],
                "Destination Port": fl["dport"],
                "Flow Duration": dur_us,
                "Total Fwd Packets": spkts,
                "Total Backward Packets": dpkts,
                "Total Length of Fwd Packets": float(sbytes),
                "Total Length of Bwd Packets": float(dbytes),
                "Fwd Packet Length Max": float(np.max(fwd_lens)),
                "Fwd Packet Length Min": float(np.min(fwd_lens)),
                "Fwd Packet Length Mean": float(np.mean(fwd_lens)),
                "Fwd Packet Length Std": float(np.std(fwd_lens)),
                "Bwd Packet Length Max": float(np.max(bwd_lens)),
                "Bwd Packet Length Min": float(np.min(bwd_lens)),
                "Bwd Packet Length Mean": float(np.mean(bwd_lens)),
                "Bwd Packet Length Std": float(np.std(bwd_lens)),
                "Flow Bytes/s": (sbytes + dbytes) / dur,
                "Flow Packets/s": tot_pkts / dur,
                "Flow IAT Mean": float(np.mean(all_iats)),
                "Flow IAT Std": float(np.std(all_iats)),
                "Flow IAT Max": float(np.max(all_iats)),
                "Flow IAT Min": float(np.min(all_iats)),
            }
            for col in CICIDS_EXTRA_COLUMNS:
                row[col] = 0.0
            row["Fwd IAT Total"] = float(np.sum(fwd_iats) * 1000.0)
            row["Fwd IAT Mean"] = float(np.mean(fwd_iats) * 1000.0)
            row["Fwd IAT Std"] = float(np.std(fwd_iats) * 1000.0)
            row["Fwd IAT Max"] = float(np.max(fwd_iats) * 1000.0)
            row["Fwd IAT Min"] = float(np.min(fwd_iats) * 1000.0)
            row["Bwd IAT Total"] = float(np.sum(bwd_iats) * 1000.0)
            row["Bwd IAT Mean"] = float(np.mean(bwd_iats) * 1000.0)
            row["Fwd Header Length"] = float(fl["fwd_hdr"])
            row["Bwd Header Length"] = float(fl["bwd_hdr"])
            row["Fwd Packets/s"] = spkts / dur
            row["Bwd Packets/s"] = dpkts / dur
            row["Min Packet Length"] = float(np.min(all_lens))
            row["Max Packet Length"] = float(np.max(all_lens))
            row["Packet Length Mean"] = float(np.mean(all_lens))
            row["Packet Length Std"] = float(np.std(all_lens))
            row["Packet Length Variance"] = float(np.var(all_lens))
            row["FIN Flag Count"] = fin_cnt
            row["SYN Flag Count"] = syn_cnt
            row["RST Flag Count"] = rst_cnt
            row["PSH Flag Count"] = psh_cnt
            row["ACK Flag Count"] = ack_cnt
            row["URG Flag Count"] = urg_cnt
            row["Average Packet Size"] = float(np.mean(all_lens))
            row["Init_Win_bytes_forward"] = float(fl["swin"])
            row["Init_Win_bytes_backward"] = float(fl["dwin"])
            rows.append(row)

    return normalize_real_csv(pd.DataFrame(rows).head(400), ds)


def parse_pcap_bytes(raw_bytes: bytes, dataset_name: str = "unsw") -> pd.DataFrame:
    """Aggregates raw `.pcap` / `.pcapng` bytes into bidirectional 5-tuple network flows."""
    raw_packets = _iter_pcap_packets(raw_bytes)
    flow_table: Dict[Tuple[str, int, str, int, str], Dict[str, Any]] = {}

    for ts, frame, linktype in raw_packets:
        pkt = _decode_ipv4_packet(frame, linktype)
        if pkt is None:
            continue

        fwd_key = (pkt["src_ip"], pkt["sport"], pkt["dst_ip"], pkt["dport"], pkt["proto"])
        rev_key = (pkt["dst_ip"], pkt["dport"], pkt["src_ip"], pkt["sport"], pkt["proto"])

        if fwd_key in flow_table:
            fl = flow_table[fwd_key]
            is_fwd = True
        elif rev_key in flow_table:
            fl = flow_table[rev_key]
            is_fwd = False
        else:
            fl = {
                "src_ip": pkt["src_ip"],
                "dst_ip": pkt["dst_ip"],
                "sport": pkt["sport"],
                "dport": pkt["dport"],
                "proto": pkt["proto"],
                "start_ts": ts,
                "end_ts": ts,
                "spkts": 0,
                "dpkts": 0,
                "sbytes": 0,
                "dbytes": 0,
                "sttl": pkt["ttl"],
                "dttl": 0,
                "swin": pkt["win"],
                "dwin": 0,
                "sseq": pkt["seq"],
                "dseq": 0,
                "fwd_ts": [],
                "bwd_ts": [],
                "fwd_lens": [],
                "bwd_lens": [],
                "fwd_hdr": 0,
                "bwd_hdr": 0,
                "fin_cnt": 0,
                "syn_cnt": 0,
                "rst_cnt": 0,
                "psh_cnt": 0,
                "ack_cnt": 0,
                "urg_cnt": 0,
            }
            flow_table[fwd_key] = fl
            is_fwd = True

        fl["end_ts"] = max(fl["end_ts"], ts)
        fl["start_ts"] = min(fl["start_ts"], ts)
        flags = pkt["flags"]
        fl["fin_cnt"] += 1 if (flags & 0x01) else 0
        fl["syn_cnt"] += 1 if (flags & 0x02) else 0
        fl["rst_cnt"] += 1 if (flags & 0x04) else 0
        fl["psh_cnt"] += 1 if (flags & 0x08) else 0
        fl["ack_cnt"] += 1 if (flags & 0x10) else 0
        fl["urg_cnt"] += 1 if (flags & 0x20) else 0

        if is_fwd:
            fl["spkts"] += 1
            fl["sbytes"] += pkt["bytes"]
            fl["fwd_ts"].append(ts)
            fl["fwd_lens"].append(pkt["bytes"])
            fl["fwd_hdr"] += pkt["hdr_len"]
            fl["swin"] = max(fl["swin"], pkt["win"])
        else:
            fl["dpkts"] += 1
            fl["dbytes"] += pkt["bytes"]
            fl["bwd_ts"].append(ts)
            fl["bwd_lens"].append(pkt["bytes"])
            fl["bwd_hdr"] += pkt["hdr_len"]
            fl["dttl"] = pkt["ttl"] if fl["dttl"] == 0 else fl["dttl"]
            fl["dwin"] = max(fl["dwin"], pkt["win"])
            fl["dseq"] = pkt["seq"] if fl["dseq"] == 0 else fl["dseq"]

    return _flows_to_dataframe(list(flow_table.values()), dataset_name=dataset_name)


def _parse_iso_ts(val: Any) -> Optional[float]:
    if not val or not isinstance(val, str):
        return None
    s = val.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    elif len(s) >= 5 and (s[-5] in ("+", "-")) and ":" not in s[-5:]:
        # Normalize Suricata `+0530` -> `+05:30` for Python ISO parser
        s = s[:-2] + ":" + s[-2:]
    try:
        from datetime import datetime
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


def _pick_int(d1: Dict[str, Any], d2: Dict[str, Any], keys: Tuple[str, ...], default: int) -> int:
    for k in keys:
        if k in d1 and d1[k] is not None:
            return int(d1[k])
        if k in d2 and d2[k] is not None:
            return int(d2[k])
    return default


def parse_zeek_suricata_json_bytes(raw_bytes: bytes, dataset_name: str = "unsw") -> pd.DataFrame:
    """Ingests Suricata EVE JSON (`eve.json`) / Zeek `conn.log` JSON or JSON-Lines into Qelvari flow schemas."""
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Uploaded JSON/log file is empty.")

    raw_records: List[Dict[str, Any]] = []
    if text.startswith("["):
        parsed = json.loads(text)
        raw_records = parsed if isinstance(parsed, list) else [parsed]
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                raw_records.append(json.loads(line))
            except Exception:
                continue

    if not raw_records:
        raise ValueError("No valid Suricata/Zeek JSON flow records found.")

    # Filter out non-flow Suricata daemon telemetry (`stats`, `engine`, `fileinfo`) when IP records exist
    non_flow_types = {"stats", "engine", "packetinfo", "fileinfo", "anomaly"}
    ip_records = [
        r for r in raw_records
        if isinstance(r, dict)
        and str(r.get("event_type", "")).lower() not in non_flow_types
        and (r.get("src_ip") or r.get("id.orig_h") or r.get("dest_ip") or r.get("id.resp_h"))
    ]
    records = ip_records if ip_records else [r for r in raw_records if isinstance(r, dict)]
    if not records:
        raise ValueError("No network flow records with IP endpoints found in EVE/Zeek log.")

    # Prefer `flow` / `alert` / `drop` records when duplicate `flow_id` app-layer events exist
    flow_ids_with_summary = {
        r.get("flow_id")
        for r in records
        if r.get("flow_id") is not None and str(r.get("event_type", "")).lower() in {"flow", "netflow", "alert", "drop"}
    }
    deduped: List[Dict[str, Any]] = []
    seen_fids = set()
    for r in records:
        fid = r.get("flow_id")
        ev_t = str(r.get("event_type", "flow")).lower()
        if fid is not None and fid in flow_ids_with_summary:
            if ev_t not in {"flow", "netflow", "alert", "drop"}:
                continue
            if (fid, ev_t) in seen_fids and ev_t == "flow":
                continue
            seen_fids.add((fid, ev_t))
        deduped.append(r)

    flows: List[Dict[str, Any]] = []
    for idx, rec in enumerate(deduped[-400:]):
        flow_obj = rec.get("flow", {}) if isinstance(rec.get("flow"), dict) else {}
        tcp_obj = rec.get("tcp", {}) if isinstance(rec.get("tcp"), dict) else {}

        src_ip = str(rec.get("src_ip") or rec.get("id.orig_h") or "10.0.0.10")
        dst_ip = str(rec.get("dest_ip") or rec.get("dst_ip") or rec.get("id.resp_h") or "10.0.0.20")
        sport = _pick_int(rec, flow_obj, ("src_port", "id.orig_p"), 49152)
        dport = _pick_int(rec, flow_obj, ("dest_port", "dst_port", "id.resp_p"), 80)
        proto = str(rec.get("proto") or "tcp").lower()

        # Compute sub-second duration accurately from Suricata ISO timestamps when available
        ts_start = _parse_iso_ts(flow_obj.get("start")) or _parse_iso_ts(rec.get("timestamp"))
        ts_end = _parse_iso_ts(flow_obj.get("end"))
        if rec.get("duration") is not None:
            dur = float(rec["duration"])
        elif ts_start is not None and ts_end is not None and ts_end >= ts_start:
            raw_age = float(flow_obj.get("age", 0.0) or 0.0)
            iso_span = ts_end - ts_start
            dur = iso_span if iso_span > 0 else (raw_age if raw_age > 0 else 0.002)
        elif flow_obj.get("age") is not None:
            raw_age = float(flow_obj["age"])
            dur = raw_age if raw_age > 0 else 0.002
        else:
            dur = 0.25

        spkts = _pick_int(rec, flow_obj, ("orig_pkts", "pkts_toserver"), 6)
        dpkts = _pick_int(rec, flow_obj, ("resp_pkts", "pkts_toclient"), 4)
        sbytes = _pick_int(rec, flow_obj, ("orig_ip_bytes", "orig_bytes", "bytes_toserver"), max(40, spkts * 60))
        dbytes = _pick_int(rec, flow_obj, ("resp_ip_bytes", "resp_bytes", "bytes_toclient"), dpkts * 240)

        flags_hex = str(tcp_obj.get("tcp_flags", "")).strip()
        flags_mask = int(flags_hex, 16) if flags_hex and all(c in "0123456789abcdefABCDEF" for c in flags_hex) else 0
        fin_flag = bool(tcp_obj.get("fin")) or bool(flags_mask & 0x01)
        syn_flag = bool(tcp_obj.get("syn")) or bool(flags_mask & 0x02) or (proto == "tcp")
        rst_flag = bool(tcp_obj.get("rst")) or bool(flags_mask & 0x04)
        psh_flag = bool(tcp_obj.get("psh")) or bool(flags_mask & 0x08) or (sbytes > 200 and dpkts > 0)
        ack_flag = bool(tcp_obj.get("ack")) or bool(flags_mask & 0x10) or (dpkts > 0 and not rst_flag)
        urg_flag = bool(tcp_obj.get("urg")) or bool(flags_mask & 0x20)

        # Infer realistic TTL signature when Suricata flow mode omits IP header TTL
        is_unanswered_or_rst_probe = (dpkts == 0) or (rst_flag and dpkts <= 2 and dbytes <= 120 and spkts <= 6)
        default_sttl = 254 if is_unanswered_or_rst_probe else 64
        sttl = int(rec["sttl"]) if rec.get("sttl") is not None else default_sttl
        dttl = int(rec["dttl"]) if rec.get("dttl") is not None else (60 if (dpkts > 0 and not rst_flag) else 0)

        t0 = ts_start if ts_start is not None else float(idx) * 0.5
        flows.append({
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "sport": sport,
            "dport": dport,
            "proto": proto,
            "start_ts": t0,
            "end_ts": t0 + max(1e-4, dur),
            "spkts": max(1, spkts),
            "dpkts": max(0, dpkts),
            "sbytes": max(40, sbytes),
            "dbytes": max(0, dbytes),
            "sttl": sttl,
            "dttl": dttl,
            "swin": 255 if proto == "tcp" else 0,
            "dwin": 255 if (proto == "tcp" and dpkts > 0 and not rst_flag) else 0,
            "sseq": 1000 + idx,
            "dseq": 2000 + idx if dpkts > 0 else 0,
            "fwd_ts": np.linspace(t0, t0 + max(1e-4, dur), max(1, min(max(1, spkts), 64))).tolist(),
            "bwd_ts": np.linspace(t0, t0 + max(1e-4, dur), max(1, min(max(1, dpkts), 64))).tolist() if dpkts > 0 else [],
            "fwd_lens": [max(40, sbytes // max(1, spkts))] * max(1, min(max(1, spkts), 10)),
            "bwd_lens": [max(40, dbytes // max(1, dpkts))] * max(1, min(max(1, dpkts), 10)) if dpkts > 0 else [],
            "fwd_hdr": max(1, spkts) * 40,
            "bwd_hdr": max(0, dpkts) * 40,
            "fin_cnt": 1 if (fin_flag and not rst_flag) else 0,
            "syn_cnt": max(1, spkts // 4) if (dpkts == 0 and spkts >= 20) else (1 if syn_flag else 0),
            "rst_cnt": 1 if rst_flag else 0,
            "psh_cnt": 1 if psh_flag else 0,
            "ack_cnt": 1 if ack_flag else 0,
            "urg_cnt": 1 if urg_flag else 0,
        })

    return _flows_to_dataframe(flows, dataset_name=dataset_name)


def ingest_flow_upload(raw_bytes: bytes, filename: str, dataset_name: str = "unsw") -> Tuple[pd.DataFrame, str]:
    """
    Auto-detects and parses `.pcap`, `.pcapng`, Suricata/Zeek `.json`/`.jsonl`/`.log`, or `.csv`
    uploads into normalized Qelvari DataFrames. Returns `(df, source_format)`.
    """
    lower_name = (filename or "").lower()
    magic = struct.unpack("<I", raw_bytes[:4])[0] if len(raw_bytes) >= 4 else 0

    if lower_name.endswith((".pcap", ".pcapng", ".cap")) or magic in (
        0xA1B2C3D4, 0xA1B23C4D, 0xD4C3B2A1, 0x4D3CB2A1, 0x0A0D0D0A
    ):
        return parse_pcap_bytes(raw_bytes, dataset_name=dataset_name), "PCAP"

    stripped = raw_bytes.lstrip()[:1]
    if lower_name.endswith((".json", ".jsonl", ".ndjson", ".log")) or stripped in (b"{", b"["):
        return parse_zeek_suricata_json_bytes(raw_bytes, dataset_name=dataset_name), "ZEEK_SURICATA_JSON"

    raw_df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False).head(400)
    return normalize_real_csv(raw_df, dataset_name), "CSV"


def build_sample_pcap_bytes() -> bytes:
    """
    Constructs a valid binary Wireshark `.pcap` containing realistic benign enterprise flows
    (HTTPS, DNS, HTTP) alongside DoS SYN-flood and PortScan Reconnaissance bursts.
    """
    hdr = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)  # Linktype 1 = Ethernet
    chunks: List[bytes] = [hdr]

    def _add_tcp_pkt(
        ts: float, src_ip: str, dst_ip: str, sport: int, dport: int, flags: int, ttl: int, payload_len: int
    ) -> None:
        eth = b"\x00\x16\x3e\x10\x20\x30\x00\x16\x3e\x40\x50\x60\x08\x00"
        total_len = 40 + payload_len
        ip_hdr = struct.pack(
            "!BBHHHBBH4s4s",
            0x45, 0, total_len, 1234, 0, ttl, 6, 0,
            socket.inet_aton(src_ip), socket.inet_aton(dst_ip),
        )
        tcp_hdr = struct.pack("!HHIIHHHH", sport, dport, 1001, 2002, (5 << 12) | flags, 255, 0, 0)
        frame = eth + ip_hdr + tcp_hdr + (b"Q" * payload_len)
        sec = int(ts)
        usec = int(round((ts - sec) * 1_000_000))
        chunks.append(struct.pack("<IIII", sec, usec, len(frame), len(frame)) + frame)

    # 1. Benign HTTPS & HTTP flows (bidirectional FIN/ACK sessions, TTL=64)
    t = 1_700_000_000.0
    for i in range(8):
        cip = f"10.10.1.{20 + i}"
        sip = "172.16.0.10"
        port = 443 if i % 2 == 0 else 80
        for p in range(12):
            _add_tcp_pkt(t + p * 0.08, cip, sip, 51000 + i, port, 0x18 if p < 11 else 0x11, 64, 140)
            _add_tcp_pkt(t + p * 0.08 + 0.015, sip, cip, port, 51000 + i, 0x18 if p < 11 else 0x11, 60, 520)
        t += 1.5

    # 2. High-rate TCP SYN DoS flood from 198.51.100.77 -> 172.16.0.10:80 (TTL=254, 0 replies)
    for f_idx in range(5):
        for p in range(220):
            _add_tcp_pkt(t + p * 0.0004, "198.51.100.77", "172.16.0.10", 40000 + f_idx, 80, 0x02, 254, 560)
        t += 0.2

    # 3. PortScan Reconnaissance sweep from 203.0.113.99 across sequential ports
    for p_idx in range(12):
        _add_tcp_pkt(t + p_idx * 0.002, "203.0.113.99", "172.16.0.10", 60100, 1000 + p_idx, 0x02, 254, 0)

    return b"".join(chunks)


# ---------------------------------------------------------------------------
# 2. Explainable AI (`Gradient x Input`) & Auto-Generated Firewall/IDS Rules
# ---------------------------------------------------------------------------

def compute_xai_attributions(
    model: nn.Module,
    x_tensor: torch.Tensor,
    preds: np.ndarray,
    feature_names: List[str],
    top_k: int = 3,
) -> List[str]:
    """
    Computes per-flow Explainable AI feature attributions in a single batched pass:
    - Supervised backbones: `|Gradient x Input|` saliency w.r.t. the predicted logit.
    - Autoencoder backbone: per-feature squared reconstruction residual `(x - x_hat)^2`.
    """
    from .models import AutoencoderIDSModel, _unwrap_model

    base = _unwrap_model(model)
    base.eval()

    if isinstance(base, AutoencoderIDSModel):
        with torch.no_grad():
            recon = base(x_tensor)
            scores = ((x_tensor - recon) ** 2).detach().cpu().numpy()
    else:
        x_in = x_tensor.detach().clone().requires_grad_(True)
        logits = base(x_tensor=x_in) if "x_tensor" in base.forward.__code__.co_varnames else base(x_in)
        pred_idx = torch.tensor(preds, dtype=torch.long, device=x_in.device).unsqueeze(1)
        chosen = logits.gather(1, pred_idx).sum()
        chosen.backward()
        grad_x_input = (x_in.grad * x_in).abs().detach().cpu().numpy()
        scores = grad_x_input

    explanations: List[str] = []
    x_np = x_tensor.detach().cpu().numpy()
    k = min(top_k, scores.shape[1])
    for row_i in range(scores.shape[0]):
        row_scores = scores[row_i]
        top_indices = np.argsort(-row_scores)[:k]
        parts = [
            f"{feature_names[idx]} (s={row_scores[row_i_idx := idx]:.2f}, z={x_np[row_i, row_i_idx]:+.2f})"
            for idx in top_indices
        ]
        explanations.append(" · ".join(parts))
    return explanations


def generate_mitigation_rules(
    df_raw: pd.DataFrame,
    verdicts: List[str],
    predicted_classes: List[str],
    confidences: np.ndarray,
    top_signals: List[str],
) -> Tuple[List[str], List[str]]:
    """
    Synthesizes per-row SOC mitigation actions AND deduplicated Suricata / `iptables`
    block rules for high-confidence (`>= 0.60`) flagged intrusions.
    """
    per_row: List[str] = []
    consolidated_rules: List[str] = []
    seen_keys = set()

    for idx, verdict in enumerate(verdicts):
        if verdict != "INTRUSION":
            per_row.append("ALLOW (Normal baseline)")
            continue

        cls_name = predicted_classes[idx]
        conf = float(confidences[idx])
        row = df_raw.iloc[idx] if idx < len(df_raw) else {}
        proto = str(row.get("proto", "tcp")).lower() if hasattr(row, "get") else "tcp"
        if proto not in ("tcp", "udp", "icmp"):
            proto = "ip"
        src_ip = str(row.get("src_ip", "$EXTERNAL_NET")) if hasattr(row, "get") else "$EXTERNAL_NET"
        dport = row.get("dst_port", row.get("Destination Port", "any")) if hasattr(row, "get") else "any"
        try:
            dport_str = str(int(float(dport))) if str(dport) not in ("", "any", "0", "nan") else "any"
        except Exception:
            dport_str = "any"

        sig_feat = top_signals[idx].split(" ")[0] if idx < len(top_signals) else "anomaly"
        action = "DROP + RATE-LIMIT" if conf >= 0.80 else "ALERT + THROTTLE"
        per_row.append(f"{action} [{cls_name}] ({proto.upper()} dport={dport_str})")

        dedup_key = (cls_name, proto, dport_str, src_ip)
        if dedup_key not in seen_keys and len(consolidated_rules) < 8:
            seen_keys.add(dedup_key)
            sid = 9_400_001 + len(consolidated_rules)
            suricata = (
                f'drop {proto} {src_ip} any -> $HOME_NET {dport_str} '
                f'(msg:"QELVARI [{cls_name}] Federated IDS Block ({sig_feat}, conf={conf:.2f})"; '
                f'threshold:type both, track by_src, count 25, seconds 10; sid:{sid}; rev:1;)'
            )
            ipt = (
                f"iptables -A INPUT -p {proto if proto != 'ip' else 'all'}"
                + (f" -s {src_ip}" if src_ip != "$EXTERNAL_NET" else "")
                + (f" --dport {dport_str}" if dport_str != "any" and proto in ("tcp", "udp") else "")
                + f" -m comment --comment 'Qelvari-{cls_name}' -j DROP"
            )
            consolidated_rules.append(f"{suricata}\n  # {ipt}")

    return per_row, consolidated_rules


# ---------------------------------------------------------------------------
# 3. Continual Concept-Drift Detector (PSI + Standardized Covariate Shift)
# ---------------------------------------------------------------------------

def compute_concept_drift(X_proc: np.ndarray, attack_probs: np.ndarray) -> Dict[str, Any]:
    """
    Evaluates incoming standardized network flows `X_proc` against the federated N(0, 1)
    training distribution using Population Stability Index (PSI) across normal-quantile bins
    plus mean |z|-score shift. Flags when federated consortium retraining is warranted.
    """
    if X_proc.size == 0:
        return {
            "psi": 0.0,
            "mean_abs_z": 0.0,
            "uncertainty_rate": 0.0,
            "status": "STABLE",
            "retrain_recommended": False,
        }

    # Standard Normal decile edges -> expected bin probability = 0.10 each
    edges = np.array([-np.inf, -1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816, np.inf])
    # Evaluate PSI on numerical columns (up to first 39 dense numerical features)
    num_slice = np.clip(X_proc[:, : min(39, X_proc.shape[1])], -12.0, 12.0)
    flat_vals = num_slice.flatten()
    hist, _ = np.histogram(flat_vals, bins=edges)
    actual = np.clip(hist / max(1, flat_vals.size), 1e-4, 1.0)
    expected = np.full(10, 0.10)
    psi = float(np.sum((actual - expected) * np.log(actual / expected)))

    mean_abs_z = float(np.mean(np.abs(num_slice)))
    # Fraction of predictions sitting in ambiguous [0.30, 0.70] decision boundary region
    uncertainty = float(np.mean((attack_probs >= 0.30) & (attack_probs <= 0.70)))

    if psi >= 0.35 or mean_abs_z >= 1.85:
        status = "CRITICAL_DRIFT"
        retrain = True
    elif psi >= 0.18 or mean_abs_z >= 1.35:
        status = "MODERATE_DRIFT"
        retrain = False
    else:
        status = "STABLE"
        retrain = False

    return {
        "psi": round(psi, 4),
        "mean_abs_z": round(mean_abs_z, 4),
        "uncertainty_rate": round(uncertainty, 4),
        "status": status,
        "retrain_recommended": retrain,
    }
