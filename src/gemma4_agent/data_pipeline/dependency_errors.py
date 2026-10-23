def docker_infrastructure_failure(error: Exception) -> bool:
    message = str(error).lower()
    return (
        "read-only file system" in message
        and ("error response from daemon" in message or "oci runtime" in message)
    ) or any(
        marker in message
        for marker in (
            "no space left on device",
            "disk quota exceeded",
            "failed to create shim task",
            "failed to start shim",
            "oci runtime create failed",
            "cannot connect to the docker daemon",
            "error during connect:",
            "resource temporarily unavailable",
            "pthread_create failed",
            "failed to create new os thread",
        )
    )


def transient_dependency_failure(error: Exception) -> bool:
    message = str(error).lower()
    return docker_infrastructure_failure(error) or any(
        marker in message
        for marker in [
            "failed to fetch",
            "proxy connect aborted",
            "could not fetch",
            "unable to access",
            "failed to download",
            "connection refused",
            "network is unreachable",
            "remote end closed",
            "timed out",
            "502 bad gateway",
            "connection reset",
            "eof occurred",
            "broken pipe",
            "package cdn hash mismatch",
            "resource temporarily unavailable",
            "pthread_create",
            "failed to create new os thread",
            "failed to start shim",
        ]
    )
