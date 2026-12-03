class Unavailable(Exception):
    """A library is unavailable or reports an unsupported workload."""


class ValidationFailure(ValueError):
    """A kernel failed reference or graph validation."""
