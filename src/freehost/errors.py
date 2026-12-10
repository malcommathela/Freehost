class FreeHostError(Exception):
    """Base class for errors that are safe to surface to a local client."""


class ColabNotInstalled(FreeHostError):
    pass


class ColabAuthRequired(FreeHostError):
    pass


class ColabQuotaExceeded(FreeHostError):
    pass


class ColabCommandError(FreeHostError):
    def __init__(self, action: str, returncode: int, detail: str = "") -> None:
        self.action = action
        self.returncode = returncode
        self.detail = detail
        message = f"Colab {action} failed (exit {returncode})"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


class TunnelError(FreeHostError):
    pass


class RemoteInferenceError(FreeHostError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class RuntimeUnavailable(FreeHostError):
    pass


class UnsupportedContent(FreeHostError):
    pass


class InvalidRequest(FreeHostError):
    pass
