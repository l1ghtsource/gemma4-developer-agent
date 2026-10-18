def transient_dependency_failure(error: Exception) -> bool:
    message = str(error).lower()
    return any(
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
