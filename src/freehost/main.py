import uvicorn
from .config import Settings


def run() -> None:
    settings = Settings.from_env()
    if settings.runtime != "mock":
        raise SystemExit(f"Runtime '{settings.runtime}' is not implemented. Use FREEHOST_RUNTIME=mock.")
    uvicorn.run("freehost.api:app", host=settings.host, port=settings.port, reload=False)


if __name__ == "__main__":
    run()
