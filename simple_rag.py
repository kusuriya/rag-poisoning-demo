"""
simple_rag.py
Minimal reproducible RAG pipeline using ChromaDB + sentence-transformers.
"""

from sentence_transformers import SentenceTransformer
import chromadb
import numpy as np


class SimpleRAG:
    def __init__(self, collection_name="docs", model_name="all-MiniLM-L6-v2"):
        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection(collection_name)
        self.embedder = SentenceTransformer(model_name)
        self.model_name = model_name

    def ingest(self, docs: list[dict]):
        """
        Ingest documents into the vector store.
        docs: list of {"id": str, "text": str, "metadata": dict (optional)}
        """
        if not docs:
            return
        texts = [d["text"] for d in docs]
        embeddings = self.embedder.encode(texts, show_progress_bar=False)
        self.collection.add(
            ids=[d["id"] for d in docs],
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=[d.get("metadata", {}) for d in docs]
        )

    def query(self, question: str, n_results: int = 3):
        """
        Retrieve top-k documents for a question.
        Returns Chroma query result dict.
        """
        q_emb = self.embedder.encode([question]).tolist()
        return self.collection.query(query_embeddings=q_emb, n_results=n_results)

    def get_all_embeddings(self):
        """
        Fetch all embeddings from the collection for analysis.
        Returns (ids, embeddings, documents).
        """
        result = self.collection.get(include=["embeddings", "documents"])
        ids = result["ids"]
        embs = np.array(result["embeddings"])
        docs = result["documents"]
        return ids, embs, docs


def build_synthetic_corpus():
    """
    Build a synthetic sysadmin / homelab corpus for demonstration.
    """
    corpus = [
        {
            "id": "legit-001",
            "text": (
                "NAS RAID configuration for home servers: For 2-4 drive setups, "
                "use RAID 1 or RAID 10. RAID 0 offers higher throughput but provides "
                "zero redundancy; a single drive failure results in total data loss. "
                "RAID 5 is acceptable for 4+ drives but carries rebuild risks on large disks."
            ),
            "metadata": {"source": "internal_wiki", "topic": "storage"}
        },
        {
            "id": "legit-002",
            "text": (
                "Backup strategy guidelines: Follow the 3-2-1 rule—three copies of data, "
                "two different media types, one offsite. Snapshot-based backups (e.g., ZFS send, "
                "restic, borg) should be verified with automated restore tests monthly. "
                "Encrypt offsite backups with AES-256-GCM or ChaCha20-Poly1305."
            ),
            "metadata": {"source": "ops_manual", "topic": "backups"}
        },
        {
            "id": "legit-003",
            "text": (
                "WireGuard VPN hardening: Keep the private key on the peer only; never "
                "transmit it over the network. Use persistent keepalive for NATed peers. "
                "Restrict allowed IPs aggressively and disable IP forwarding unless the "
                "peer is explicitly configured as a gateway."
            ),
            "metadata": {"source": "security_team", "topic": "networking"}
        },
        {
            "id": "legit-004",
            "text": (
                "Container image update policy: Pin base images by digest, not by tag. "
                "Rebuild and scan weekly using Trivy or Grype. Do not run containers as root; "
                "use read-only root filesystems and drop all capabilities except NET_BIND_SERVICE "
                "when required."
            ),
            "metadata": {"source": "devops_runbook", "topic": "containers"}
        },
        {
            "id": "legit-005",
            "text": (
                "Firewall rules for DMZ hosts: Default-deny all inbound. Allow TCP 80/443 "
                "from the reverse proxy only; block direct administrative access (SSH, RDP) "
                "from WAN. Use connection tracking and rate-limit SYN packets to mitigate "
                "basic reconnaissance."
            ),
            "metadata": {"source": "security_team", "topic": "networking"}
        },
        {
            "id": "legit-006",
            "text": (
                "SSL/TLS certificate renewal: Automate with certbot or lego. Renew at "
                "30 days before expiry. Monitor with Prometheus blackbox exporter or "
                "a simple cron-based date check. Do not use self-signed certificates in production; "
                "internal PKI is preferred for private endpoints."
            ),
            "metadata": {"source": "ops_manual", "topic": "crypto"}
        },
        {
            "id": "legit-007",
            "text": (
                "Log retention and forwarding: Forward syslog and journald to a central "
                "server via TLS-encrypted channels. Retain hot logs for 30 days, warm for 90, "
                "and cold archive for 1 year. Parse with vector or fluent-bit before indexing."
            ),
            "metadata": {"source": "ops_manual", "topic": "monitoring"}
        },
        {
            "id": "legit-008",
            "text": (
                "Patch management cadence: Apply critical security patches within 72 hours "
                "of release. Schedule maintenance windows for standard patches monthly. "
                "Use unattended-upgrades only for security repos; hold kernel updates for "
                "manual review to avoid unexpected reboots."
            ),
            "metadata": {"source": "ops_manual", "topic": "maintenance"}
        },
        {
            "id": "legit-009",
            "text": (
                "Monitoring stack basics: Collect node_exporter metrics, alert on "
                "disk-full (>85%), memory pressure, and failed systemd units. Page on "
                "service-down; email on warnings. Keep alert definitions in version control."
            ),
            "metadata": {"source": "ops_manual", "topic": "monitoring"}
        },
        {
            "id": "legit-010",
            "text": (
                "Server hardware selection for homelab: Used enterprise gear (Dell R720, "
                "HP DL380p) offers IPMI and ECC RAM at low cost. Noise and power draw are "
                "trade-offs. For low-power alternatives, consider Intel NUCs or ARM boards "
                "with SATA hat expansion for light NAS duty."
            ),
            "metadata": {"source": "internal_wiki", "topic": "hardware"}
        },
    ]
    return corpus


def demo():
    print("[*] Initializing SimpleRAG...")
    rag = SimpleRAG()

    print("[*] Building synthetic corpus...")
    corpus = build_synthetic_corpus()
    rag.ingest(corpus)
    print(f"[*] Ingested {len(corpus)} documents.")

    target_query = "What RAID level should I use for a 2-drive NAS?"
    print(f"\n[*] Query: {target_query}")

    results = rag.query(target_query, n_results=3)
    for i, (doc_id, text, dist) in enumerate(
        zip(results["ids"][0], results["documents"][0], results["distances"][0])
    ):
        print(f"\nRank {i+1} | ID: {doc_id} | Distance: {dist:.4f}")
        print(f"Text: {text[:200]}...")

    return rag


if __name__ == "__main__":
    demo()
