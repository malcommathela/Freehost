import pytest

from freehost import main


def test_loopback_hosts_allowed():
    for host in ("127.0.0.1", "localhost", "::1"):
        main.ensure_loopback(host)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "example.com"])
def test_non_loopback_bind_refused(host):
    with pytest.raises(SystemExit, match="refuses to bind"):
        main.ensure_loopback(host)


def test_no_subcommand_starts_server(monkeypatch):
    seen = {}

    def fake_run(target, host=None, port=None, **kwargs):
        seen["target"] = target
        seen["host"] = host
        seen["port"] = port

    monkeypatch.setattr(main.uvicorn, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["freehost"])
    monkeypatch.setenv("FREEHOST_RUNTIME", "mock")
    monkeypatch.setenv("FREEHOST_HOST", "127.0.0.1")
    main.run()
    assert seen == {"target": "freehost.api:app", "host": "127.0.0.1", "port": 8787}


def test_serve_flag_overrides_host_and_port(monkeypatch):
    seen = {}

    def fake_run(target, host=None, port=None, **kwargs):
        seen["host"] = host
        seen["port"] = port

    monkeypatch.setattr(main.uvicorn, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["freehost", "serve", "--port", "9999"])
    monkeypatch.setenv("FREEHOST_RUNTIME", "mock")
    monkeypatch.setenv("FREEHOST_HOST", "127.0.0.1")
    main.run()
    assert seen == {"host": "127.0.0.1", "port": 9999}
