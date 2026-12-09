"""Web app: upload, auto output choice, path safety. The pipeline is faked."""

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from koru_unfurl import web
from koru_unfurl.config import Settings


class FakePipeline:
    def __init__(self, cfg, out, log=print):
        self.out, self.log = Path(out), log

    def run(self, inputs, meta, force=False, force_kind=None):
        self.log("Granite Docling: 2 page(s)")
        doc = self.out / "docs" / "binder-abc123"
        doc.mkdir(parents=True)
        (doc / "document.md").write_text("# Binder\n\n<!-- image -->\n\nStep 1 approve the invoice")
        chunks = [{"document": "binder-abc123", "page": p, "kind": "printed",
                   "text": "SOP-AP-01 procedure step 1 approval checklist"} for p in (1, 2)]
        (self.out / "chunks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))
        (self.out / "index.jsonl").write_text(json.dumps({"pages_needing_review": []}) + "\n")
        return {"pages": 2, "pages_needing_review": 0}


@pytest.fixture
def client(tmp_path, monkeypatch):
    import koru_unfurl.pipeline, koru_unfurl.sops

    monkeypatch.setattr(koru_unfurl.pipeline, "Pipeline", FakePipeline)
    monkeypatch.setattr(koru_unfurl.sops, "build", lambda out, cfg, eng, log, label=None: (out / "sops.md").write_text(f"# Procedures — {label}"))
    return TestClient(web.create_app(Settings(), tmp_path))


def wait(client, job_id):
    for _ in range(100):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_upload_runs_and_auto_picks_procedure_catalogue(client):
    r = client.post("/api/jobs", files=[("files", ("binder.pdf", b"%PDF-1.4", "application/pdf"))], data={"outputs": "auto"})
    job = wait(client, r.json()["id"])
    assert job["status"] == "done", job
    kinds = {o["kind"] for o in job["outputs"]}
    assert kinds == {"markdown", "chunks", "sops"}
    assert "Procedures — binder" in client.get(f"/api/jobs/{job['id']}/view/sops.md").text
    html = client.get(f"/api/jobs/{job['id']}/view/docs/binder-abc123/document.md").text
    assert "<h1>Binder</h1>" in html and "image" not in html
    assert client.get(f"/api/jobs/{job['id']}/zip").content[:2] == b"PK"
    assert client.delete(f"/api/jobs/{job['id']}").json() == {"deleted": True}
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404


def test_rejects_bad_types_and_path_escape(client):
    bad = client.post("/api/jobs", files=[("files", ("run.sh", b"echo", "text/plain"))])
    assert bad.status_code == 400
    r = client.post("/api/jobs", files=[("files", ("../../x.png", b"x", "image/png"))], data={"outputs": "markdown"})
    job = wait(client, r.json()["id"])
    assert job["files"] == ["x.png"]
    assert client.get(f"/api/jobs/{job['id']}/file/../job.json").status_code == 404
    assert client.get("/api/jobs/../../etc").status_code == 404
