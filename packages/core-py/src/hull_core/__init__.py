"""n24q02m-hull: shared auth, model config, limiter, storage, and MCP server core."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("n24q02m-hull")
except PackageNotFoundError:  # package not installed (e.g. running from source tree)
    __version__ = "0.0.0+unknown"

from hull_core.auth.context import AuthContext, IdentityNotBoundError, current_user, require_bound_identity
from hull_core.auth.middleware import Authenticator
from hull_core.auth.tokens import hash_token, verify_token
from hull_core.auth.users import User, UserLimits, UsersError, load_users
from hull_core.config.models import ModelCell, resolve_model_cells
from hull_core.credentials.models import PoolExhaustedError
from hull_core.credentials.pool import KeyPool
from hull_core.credentials.registry import AccountRegistry
from hull_core.credentials.store import CredentialStore
from hull_core.config.settings import HullSettings, ServerSettings, load_settings
from hull_core.limits.limiter import SlidingWindowLimiter
from hull_core.storage.account_registry import NamedAccountRegistry, validate_account_alias
from hull_core.storage.data_dir import (
    migrate_legacy_data_dir,
    n24q02m_base_dir,
    resolve_profile,
    validate_profile,
)
from hull_core.storage.sqlite import HullDatabase

__all__ = [
    "AccountRegistry",
    "AuthContext",
    "Authenticator",
    "CredentialStore",
    "HullDatabase",
    "KeyPool",
    "HullSettings",
    "IdentityNotBoundError",
    "ModelCell",
    "NamedAccountRegistry",
    "PoolExhaustedError",
    "ServerSettings",
    "SlidingWindowLimiter",
    "User",
    "UserLimits",
    "UsersError",
    "current_user",
    "hash_token",
    "load_settings",
    "load_users",
    "migrate_legacy_data_dir",
    "n24q02m_base_dir",
    "require_bound_identity",
    "resolve_model_cells",
    "resolve_profile",
    "validate_account_alias",
    "validate_profile",
    "verify_token",
]
