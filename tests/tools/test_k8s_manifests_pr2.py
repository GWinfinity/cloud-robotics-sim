"""Static contract tests for K8s worker, KEDA and NetworkPolicy manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _docs(name: str) -> list[dict[str, Any]]:
    text = (ROOT / "deploy/kubernetes" / name).read_text(encoding="utf-8")
    return [doc for doc in yaml.safe_load_all(text) if doc is not None]


def test_keda_scales_on_ready_and_processing_lists() -> None:
    """Each tier has native triggers for both ready and processing lists."""
    scaled = _docs("keda-scaledobjects.yaml")
    assert len(scaled) == 2
    for obj in scaled:
        assert obj["kind"] == "ScaledObject"
        assert obj["spec"]["minReplicaCount"] == 0
        triggers = obj["spec"]["triggers"]
        assert len(triggers) == 2
        assert all(t["type"] == "redis" for t in triggers)
        lists = {t["metadata"]["listName"] for t in triggers}
        expected_ready = obj["spec"]["scaleTargetRef"]["name"].replace(
            "sim-worker-", "sim-tasks-"
        )
        assert lists == {expected_ready, f"{expected_ready}:processing"}
        assert all("name" not in t for t in triggers)


def test_worker_deployments_have_lease_artifacts_and_no_taichi() -> None:
    """Workers are safe under read-only root, bounded cache and TTL shutdown."""
    for name in ("sim-worker-cpu.yaml", "sim-worker-gpu.yaml"):
        (deployment,) = _docs(name)
        pod = deployment["spec"]["template"]["spec"]
        assert pod["terminationGracePeriodSeconds"] >= 60
        assert pod["securityContext"]["runAsNonRoot"] is True
        container = pod["containers"][0]
        env_names = {item["name"] for item in container["env"]}
        assert "CRS_ARTIFACT_STORE" in env_names
        assert "CRS_S3_BUCKET" in env_names
        assert any(
            secret.get("secretRef", {}).get("optional") is True
            for secret in container.get("envFrom", [])
        )
        assert "TAICHI_ARCH" not in env_names
        assert container["securityContext"]["readOnlyRootFilesystem"] is True
        mounts = {m["name"]: m for m in container["volumeMounts"]}
        volumes = {v["name"]: v for v in pod["volumes"]}
        assert "records" in mounts and "genesis-cache" in mounts
        assert volumes["records"]["emptyDir"]["sizeLimit"]
    (config_map,) = [
        doc for doc in _docs("artifact-store-config.yaml") if doc["kind"] == "ConfigMap"
    ]
    assert config_map["data"]["store"] == "s3"


def test_network_policies_include_keda_dns_and_no_open_internet() -> None:
    """KEDA namespace and UDP/TCP DNS are allowed without 0.0.0.0/0 egress."""
    policies = _docs("networkpolicy.yaml")
    by_name = {p["metadata"]["name"]: p for p in policies}
    ingress_from = by_name["redis-allow-workers"]["spec"]["ingress"][0]["from"]
    keda_peers = [
        item
        for item in ingress_from
        if item.get("namespaceSelector", {})
        .get("matchLabels", {})
        .get("kubernetes.io/metadata.name")
        == "keda"
    ]
    assert len(keda_peers) == 1

    for name in (
        "sim-worker-egress",
        "task-producer-egress",
        "world-llm-egress",
    ):
        policy = by_name[name]
        assert policy["spec"]["policyTypes"] == ["Egress"]
        rules = policy["spec"]["egress"]
        dns_ports: set[tuple[str, int]] = set()
        for rule in rules:
            for to in rule.get("to", []):
                for block in [to.get("ipBlock", {})]:
                    if block:
                        assert block.get("cidr") != "0.0.0.0/0"
            if any(
                ns.get("matchLabels", {}).get("kubernetes.io/metadata.name")
                == "kube-system"
                for ns in [to.get("namespaceSelector", {}) for to in rule.get("to", [])]
            ):
                for port in rule.get("ports", []):
                    dns_ports.add((port["protocol"], port["port"]))
        assert dns_ports == {("UDP", 53), ("TCP", 53)}

    worker_rules = by_name["sim-worker-egress"]["spec"]["egress"]
    worker_ports = {
        (p["protocol"], p["port"])
        for rule in worker_rules
        for p in rule.get("ports", [])
    }
    assert ("TCP", 6379) in worker_ports
    # world-llm external access is only via the egress-gateway role.
    llm_rules = by_name["world-llm-egress"]["spec"]["egress"]
    external_rule = llm_rules[-1]
    assert external_rule["to"][0]["podSelector"]["matchLabels"] == {
        "role": "egress-gateway"
    }


def test_kustomization_references_existing_files() -> None:
    """Every kustomization resource exists and network policy is included."""
    kustomization = yaml.safe_load(
        (ROOT / "deploy/kubernetes/kustomization.yaml").read_text(encoding="utf-8")
    )
    resources = kustomization["resources"]
    assert "networkpolicy.yaml" in resources
    for resource in resources:
        assert (ROOT / "deploy/kubernetes" / resource).is_file()
