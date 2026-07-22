"""Package-specific exceptions with actionable error messages."""


class TopoCycleError(Exception):
    """Base exception for TopoCycleBench."""


class ComplexValidationError(TopoCycleError, ValueError):
    """Raised when cells do not form a valid oriented complex."""


class SignalValidationError(TopoCycleError, ValueError):
    """Raised when a signal cannot be associated with a complex."""


class UndefinedDescriptorError(TopoCycleError):
    """Raised when descriptor output is undefined under the selected policy."""


class ConfigurationError(TopoCycleError, ValueError):
    """Raised for invalid experiment or CLI configuration."""
