import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from app.core.security import create_access_token
from app.infra.database import MetadataStore
from app.infra.secure_routes import get_coordinator
from app.infra.storage import LocalObjectStorage
from app.infra.worker_pool import HardenedPipelineCoordinator, RateLimiter
from app.main import app


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        db_file = Path(td) / "bench.db"
        db = MetadataStore(database_url=f"sqlite:///{db_file}")
        coord = HardenedPipelineCoordinator(
            db=db,
            storage=LocalObjectStorage(base_dir=Path(td) / "vault"),
            rate_limiter=RateLimiter(),
        )
        app.dependency_overrides[get_coordinator] = lambda: coord
        try:
            client = TestClient(app)
            tok = create_access_token("bench_u", ttl_sec=600)
            hdr = {"Authorization": f"Bearer {tok}"}
            client.get("/health")

            def hit(i: int):
                t0 = time.perf_counter()
                if i % 3 == 0:
                    r = client.get("/health")
                elif i % 3 == 1:
                    r = client.get("/api/v1/genres")
                else:
                    r = client.get("/api/v1/secure/references", headers=hdr)
                return (time.perf_counter() - t0) * 1000.0, r.status_code

            with ThreadPoolExecutor(max_workers=50) as ex:
                res = list(ex.map(hit, range(150)))

            lats = sorted(x[0] for x in res)
            errs = sum(1 for x in res if x[1] >= 400)
            p50 = lats[int(len(lats) * 0.50)]
            p95 = lats[int(len(lats) * 0.95)]
            p99 = lats[int(len(lats) * 0.99)]
            print(f"REQUESTS=150 CONCURRENCY=50 ERRORS={errs} P50={p50:.1f}ms P95={p95:.1f}ms P99={p99:.1f}ms")
            return 0 if errs == 0 and p95 < 150.0 else 1
        finally:
            app.dependency_overrides.clear()
            db.close()


if __name__ == "__main__":
    raise SystemExit(main())
