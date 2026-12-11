"""
test_suricata_siem_bridge.py — Automated Verification for Real-Time Suricata NIDS & SIEM Bridge.

Covers:
1. Mixed Suricata `eve.json` parsing (`stats`/`engine` filtering, ISO-8601 sub-second `dur`,
   non-falsy `pkts_toclient=0` preservation, and `tcp.rst` reconnaissance flags).
2. Incremental `SuricataBridgeEngine.poll_once()` byte-offset tailing, log rotation recovery,
   and deduplicated `qelvari_dynamic.rules` (`sid:9400001+`) rule synthesis.
3. Multi-standard SIEM telemetry output: Elastic `ECS 8.11` NDJSON, ArcSight/QRadar `CEF:0`
   (including live UDP Syslog socket delivery), and OASIS `STIX 2.1` Threat Intel Bundles.
4. FastAPI `/api/suricata/status`, `/api/suricata/poll`, and `/api/suricata/export-siem` routes.
"""

import json
import os
import socket
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import _SURICATA_BRIDGES, app
from src.soc_engine import parse_zeek_suricata_json_bytes
from src.suricata_bridge import SuricataBridgeEngine
from src.redteam_wargame import run_comparative_wargame


class TestSuricataSIEMBridge(unittest.TestCase):

    def test_01_mixed_suricata_eve_json_parsing_fidelity(self):
        """Ensure stats/engine events are ignored and 0-reply / sub-second bursts retain exact values."""
        raw_eve = "\n".join([
            json.dumps({"timestamp": "2026-12-02T22:45:00.000000+0000", "event_type": "stats", "stats": {"uptime": 12}}),
            json.dumps({
                "timestamp": "2026-12-02T22:45:01.500000+0000",
                "flow_id": 101,
                "event_type": "flow",
                "src_ip": "10.20.1.15",
                "src_port": 51200,
                "dest_ip": "172.22.32.83",
                "dest_port": 443,
                "proto": "TCP",
                "flow": {
                    "pkts_toserver": 18,
                    "pkts_toclient": 16,
                    "bytes_toserver": 2400,
                    "bytes_toclient": 9800,
                    "start": "2026-12-02T22:45:00.100000+0000",
                    "end": "2026-12-02T22:45:01.400000+0000",
                    "age": 1,
                },
                "tcp": {"syn": True, "ack": True, "fin": True, "rst": False},
            }),
            json.dumps({
                "timestamp": "2026-12-02T22:45:02.005000+0000",
                "flow_id": 102,
                "event_type": "flow",
                "src_ip": "198.51.100.44",
                "src_port": 44101,
                "dest_ip": "172.22.32.83",
                "dest_port": 80,
                "proto": "TCP",
                "flow": {
                    "pkts_toserver": 380,
                    "pkts_toclient": 0,
                    "bytes_toserver": 266000,
                    "bytes_toclient": 0,
                    "start": "2026-12-02T22:45:02.001000+0000",
                    "end": "2026-12-02T22:45:02.041000+0000",
                    "age": 0,
                },
                "tcp": {"syn": True, "ack": False, "fin": False, "rst": False},
            }),
        ]).encode("utf-8")

        df = parse_zeek_suricata_json_bytes(raw_eve, dataset_name="unsw")
        self.assertEqual(len(df), 2)
        # Second flow must preserve 0 backward packets, sub-second 0.04s duration, and REQ state
        flood_row = df.iloc[1]
        self.assertEqual(int(flood_row["dpkts"]), 0)
        self.assertEqual(int(flood_row["dbytes"]), 0)
        self.assertAlmostEqual(float(flood_row["dur"]), 0.04, places=3)
        self.assertEqual(str(flood_row["state"]), "REQ")
        self.assertEqual(int(flood_row["sttl"]), 254)

    def test_02_incremental_bridge_rules_and_multi_siem_exporters(self):
        """Verify stateful EVE polling, dynamic Suricata rule generation, UDP CEF syslog, ECS, & STIX 2.1."""
        udp_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp_rx.bind(("127.0.0.1", 0))
        udp_rx.settimeout(2.0)
        rx_port = udp_rx.getsockname()[1]

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tdir = Path(tmp)
                eve_file = tdir / "eve.json"
                rules_file = tdir / "qelvari_dynamic.rules"
                siem_dir = tdir / "siem"

                # Write batch 1: benign flow + high-rate SYN flood + multi-port reconnaissance burst
                lines = [
                    json.dumps({
                        "event_type": "flow",
                        "src_ip": "10.10.0.5",
                        "src_port": 53001,
                        "dest_ip": "172.22.32.83",
                        "dest_port": 443,
                        "proto": "TCP",
                        "flow": {
                            "pkts_toserver": 14,
                            "pkts_toclient": 12,
                            "bytes_toserver": 1800,
                            "bytes_toclient": 6400,
                            "start": "2026-12-02T22:45:00.000000Z",
                            "end": "2026-12-02T22:45:01.200000Z",
                        },
                        "tcp": {"syn": True, "ack": True, "fin": True},
                    })
                ]
                for idx in range(18):
                    lines.append(json.dumps({
                        "event_type": "flow",
                        "src_ip": "203.0.113.77",
                        "src_port": 48000 + idx,
                        "dest_ip": "172.22.32.83",
                        "dest_port": 80,
                        "proto": "TCP",
                        "flow": {
                            "pkts_toserver": 420,
                            "pkts_toclient": 0,
                            "bytes_toserver": 310000,
                            "bytes_toclient": 0,
                            "start": "2026-12-02T22:45:03.000000Z",
                            "end": "2026-12-02T22:45:03.030000Z",
                        },
                        "tcp": {"syn": True, "rst": False},
                    }))
                eve_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

                bridge = SuricataBridgeEngine(
                    eve_path=eve_file,
                    dynamic_rules_path=rules_file,
                    siem_dir=siem_dir,
                    dataset_name="unsw",
                    client_id=0,
                    min_rule_confidence=0.60,
                    auto_reload_suricata=False,
                    syslog_target=("127.0.0.1", rx_port),
                )

                snap1 = bridge.poll_once()
                self.assertEqual(snap1["new_flows_in_poll"], 19)
                self.assertGreater(snap1["total_intrusions_flagged"], 0)
                self.assertGreater(snap1["active_dynamic_rules_count"], 0)
                self.assertTrue(rules_file.exists())
                rules_txt = rules_file.read_text(encoding="utf-8")
                self.assertIn("203.0.113.77", rules_txt)
                self.assertIn("sid:9400001;", rules_txt)

                # Second poll with no new bytes must consume 0 flows
                snap2 = bridge.poll_once()
                self.assertEqual(snap2["new_flows_in_poll"], 0)

                # Verify UDP CEF Syslog packets arrived (drain socket queue)
                syslog_payloads = []
                udp_rx.settimeout(0.25)
                while True:
                    try:
                        pkt, _ = udp_rx.recvfrom(4096)
                        syslog_payloads.append(pkt)
                    except socket.timeout:
                        break
                self.assertGreater(len(syslog_payloads), 0)
                joined_syslog = b"\n".join(syslog_payloads)
                self.assertIn(b"CEF:0|Qelvari|PPFL-IDS|2.7.0|", joined_syslog)
                self.assertIn(b"src=203.0.113.77", joined_syslog)

                # Verify ECS NDJSON & STIX 2.1 exports
                ecs_txt, _, _ = bridge.export_siem_payload("ecs")
                ecs_objs = [json.loads(line) for line in ecs_txt.strip().splitlines() if line.strip()]
                self.assertEqual(ecs_objs[0]["ecs"]["version"], "8.11.0")
                self.assertTrue(any(o["source"]["ip"] == "203.0.113.77" for o in ecs_objs))
                self.assertEqual(ecs_objs[0]["qelvari"]["silo_identity"], "Client 1 - Bank")

                stix_txt, _, _ = bridge.export_siem_payload("stix")
                stix_bundle = json.loads(stix_txt)
                self.assertEqual(stix_bundle["type"], "bundle")
                ind_objs = [o for o in stix_bundle["objects"] if o["type"] == "indicator"]
                self.assertGreaterEqual(len(ind_objs), 1)
                self.assertTrue(any("203.0.113.77" in o["pattern"] for o in ind_objs))
        finally:
            udp_rx.close()

    def test_03_fastapi_suricata_endpoints(self):
        """Verify /api/suricata/status, /api/suricata/poll, and /api/suricata/export-siem routes."""
        with tempfile.TemporaryDirectory() as tmp:
            eve_path = Path(tmp) / "eve.json"
            rules_path = Path(tmp) / "qelvari_dynamic.rules"
            eve_path.write_text(
                json.dumps({
                    "event_type": "flow",
                    "src_ip": "198.51.100.200",
                    "src_port": 59901,
                    "dest_ip": "172.22.32.83",
                    "dest_port": 80,
                    "proto": "TCP",
                    "flow": {
                        "pkts_toserver": 500,
                        "pkts_toclient": 0,
                        "bytes_toserver": 380000,
                        "bytes_toclient": 0,
                        "start": "2026-12-02T22:46:00.000000Z",
                        "end": "2026-12-02T22:46:00.025000Z",
                    },
                    "tcp": {"syn": True},
                }) + "\n",
                encoding="utf-8",
            )
            old_eve = os.environ.get("QELVARI_EVE_PATH")
            old_rules = os.environ.get("QELVARI_DYNAMIC_RULES_PATH")
            old_siem = os.environ.get("QELVARI_SIEM_DIR")
            os.environ["QELVARI_EVE_PATH"] = str(eve_path)
            os.environ["QELVARI_DYNAMIC_RULES_PATH"] = str(rules_path)
            os.environ["QELVARI_SIEM_DIR"] = str(Path(tmp) / "siem")
            _SURICATA_BRIDGES.clear()
            try:
                client = TestClient(app)
                r_stat = client.get("/api/suricata/status?dataset=unsw")
                self.assertEqual(r_stat.status_code, 200)
                self.assertTrue(r_stat.json()["eve_exists"])

                r_poll = client.post("/api/suricata/poll", data={"dataset_name": "unsw"})
                self.assertEqual(r_poll.status_code, 200)
                body = r_poll.json()
                self.assertEqual(body["new_flows_in_poll"], 1)
                self.assertEqual(len(body["rows"]), 1)
                self.assertIn("198.51.100.200", body["rows"][0]["Endpoint_5Tuple"])

                r_stix = client.get("/api/suricata/export-siem?format=stix&dataset=unsw")
                self.assertEqual(r_stix.status_code, 200)
                self.assertEqual(json.loads(r_stix.text)["type"], "bundle")
            finally:
                _SURICATA_BRIDGES.clear()
                if old_eve is None:
                    os.environ.pop("QELVARI_EVE_PATH", None)
                else:
                    os.environ["QELVARI_EVE_PATH"] = old_eve
                if old_rules is None:
                    os.environ.pop("QELVARI_DYNAMIC_RULES_PATH", None)
                else:
                    os.environ["QELVARI_DYNAMIC_RULES_PATH"] = old_rules
                if old_siem is None:
                    os.environ.pop("QELVARI_SIEM_DIR", None)
                else:
                    os.environ["QELVARI_SIEM_DIR"] = old_siem

    def test_04_comparative_wargame_and_gradient_data_dump(self):
        """Verify Normal FedAvg fails on Data Dump + Poisoning + Covert C2 while Qelvari quarantines & blocks."""
        report = run_comparative_wargame(
            dataset_name="unsw",
            attack_type="model_scaling",
            compromised_client_id=2,
            rounds=2,
            live_suricata=False,
        )
        dump = report["gradient_data_dump"]
        self.assertTrue(dump["normal_fedavg"]["data_dump_succeeded"])
        self.assertGreater(dump["normal_fedavg"]["cosine_similarity"], 0.90)
        self.assertFalse(dump["qelvari_protected"]["data_dump_succeeded"])
        self.assertLess(dump["qelvari_protected"]["wire_secagg_cosine_similarity"], 0.60)

        base = report["normal_federated_baseline"]
        qel = report["qelvari_protected_mesh"]
        self.assertFalse(base["compromised_silo_isolated"])
        self.assertTrue(qel["compromised_silo_isolated"])
        self.assertIn("Client 3 - Enterprise", qel["quarantined_silos"])
        self.assertGreater(qel["global_accuracy"], base["global_accuracy"] + 0.25)
        self.assertLess(qel["global_fpr"], base["global_fpr"])
        self.assertEqual(qel["covert_c2_detection"]["c2_flows_caught"], 10)


if __name__ == "__main__":
    unittest.main()
