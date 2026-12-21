"""Local SQLite authentication store with PBKDF2-SHA256 hashing and lockout (PHASE 11).

Security scope note:
    Designed strictly for **local single-workstation FYP demo/research access control**.
    It uses per-user random salts with PBKDF2-HMAC-SHA256, constant-time digest comparison,
    parameterized SQLite queries, and basic failed-attempt lockout. It is NOT a substitute
    for TLS-terminated enterprise SSO / production identity management.
"""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
from pathlib import Path
import re
import secrets
import sqlite3
import time
from typing import Dict, FrozenSet, Optional, Tuple, Union

from src import config

DEFAULT_AUTH_DB_PATH: Path = (
    config.OUTPUTS_DIR / "session_logs" / "fieldleaf_users.sqlite3"
)

ALLOWED_SIGNUP_ROLES: Tuple[str, ...] = ("viewer", "researcher")
ALL_ROLES: Tuple[str, ...] = ("viewer", "researcher", "admin")

PBKDF2_ITERATIONS: int = 200_000
SALT_BYTES: int = 16
MIN_PASSWORD_LENGTH: int = 8
MAX_FAILED_ATTEMPTS: int = 5
LOCKOUT_SECONDS: int = 300  # 5 minutes

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")

ROLE_PERMISSIONS: Dict[str, FrozenSet[str]] = {
    "viewer": frozenset({"view", "predict", "compare", "sensors"}),
    "researcher": frozenset(
        {"view", "predict", "compare", "sensors", "save_log", "edit_ground_truth", "export_csv"}
    ),
    "admin": frozenset(
        {
            "view",
            "predict",
            "compare",
            "sensors",
            "save_log",
            "edit_ground_truth",
            "export_csv",
            "manage_users",
        }
    ),
}


@dataclass(frozen=True)
class AuthenticatedUser:
    """Session-safe authenticated user record (never includes password hash or salt)."""

    username: str
    role: str
    display_name: str
    created_utc: str


@dataclass(frozen=True)
class AuthResult:
    """Outcome of a signup or login attempt."""

    ok: bool
    user: Optional[AuthenticatedUser] = None
    error: Optional[str] = None
    locked_remaining_sec: int = 0


def has_permission(role: Optional[str], action: str) -> bool:
    """Return True if `role` is permitted to perform `action`."""
    if not role:
        return False
    return action in ROLE_PERMISSIONS.get(role.strip().lower(), frozenset())


def hash_password(
    password: str,
    salt: Optional[bytes] = None,
    iterations: int = PBKDF2_ITERATIONS,
) -> Tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random per-user salt."""
    raw_salt = secrets.token_bytes(SALT_BYTES) if salt is None else bytes(salt)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        raw_salt,
        int(iterations),
    )
    return digest.hex(), raw_salt.hex()


def verify_password(
    password: str,
    stored_hash_hex: str,
    stored_salt_hex: str,
    iterations: int = PBKDF2_ITERATIONS,
) -> bool:
    """Verify a password against stored PBKDF2 hash/salt using hmac.compare_digest."""
    try:
        salt_bytes = bytes.fromhex(stored_salt_hex)
    except ValueError:
        return False
    candidate_hex, _ = hash_password(password, salt=salt_bytes, iterations=iterations)
    return hmac.compare_digest(candidate_hex, stored_hash_hex)


class SQLiteAuthStore:
    """Parameterized local SQLite user store with PBKDF2 hashing and login lockout."""

    def __init__(
        self,
        db_path: Union[Path, str] = DEFAULT_AUTH_DB_PATH,
        max_failed_attempts: int = MAX_FAILED_ATTEMPTS,
        lockout_seconds: int = LOCKOUT_SECONDS,
    ) -> None:
        self.db_path: Path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_failed_attempts = int(max_failed_attempts)
        self.lockout_seconds = int(lockout_seconds)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL CHECK (role IN ('viewer', 'researcher', 'admin')),
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    iterations INTEGER NOT NULL,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until REAL NOT NULL DEFAULT 0.0,
                    created_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def count_users(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            return int(row["cnt"]) if row else 0

    def register_user(
        self,
        username: str,
        password: str,
        role: str = "researcher",
        display_name: str = "",
    ) -> AuthResult:
        """Create a new viewer or researcher account with input validation."""
        clean_user = (username or "").strip()
        if not _USERNAME_RE.match(clean_user):
            return AuthResult(
                False,
                error="Username must be 3–32 characters using letters, numbers, '.', '_', or '-'.",
            )
        if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
            return AuthResult(
                False,
                error=f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.",
            )
        clean_role = (role or "").strip().lower()
        if clean_role not in ALLOWED_SIGNUP_ROLES:
            return AuthResult(
                False,
                error=f"Self-registration role must be one of {list(ALLOWED_SIGNUP_ROLES)}.",
            )

        clean_display = (display_name or clean_user).strip()
        pw_hash, pw_salt = hash_password(password)
        created_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

        try:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    INSERT INTO users (
                        username, display_name, role, password_hash, password_salt,
                        iterations, failed_attempts, locked_until, created_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, 0.0, ?)
                    """,
                    (
                        clean_user,
                        clean_display,
                        clean_role,
                        pw_hash,
                        pw_salt,
                        PBKDF2_ITERATIONS,
                        created_utc,
                    ),
                )
                conn.commit()
        except sqlite3.IntegrityError:
            return AuthResult(False, error=f"Username '{clean_user}' is already registered.")

        return AuthResult(
            True,
            user=AuthenticatedUser(
                username=clean_user,
                role=clean_role,
                display_name=clean_display,
                created_utc=created_utc,
            ),
        )

    def authenticate(
        self,
        username: str,
        password: str,
        now_ts: Optional[float] = None,
    ) -> AuthResult:
        """Verify credentials and enforce basic failed-attempt lockout/backoff."""
        clean_user = (username or "").strip()
        if not clean_user or not isinstance(password, str):
            return AuthResult(False, error="Invalid username or password.")

        now = float(time.time() if now_ts is None else now_ts)
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT username, display_name, role, password_hash, password_salt,
                       iterations, failed_attempts, locked_until, created_utc
                FROM users
                WHERE username = ?
                """,
                (clean_user,),
            ).fetchone()

            if row is None:
                return AuthResult(False, error="Invalid username or password.")

            locked_until = float(row["locked_until"] or 0.0)
            if locked_until > now:
                remaining = int(locked_until - now) + 1
                return AuthResult(
                    False,
                    error=f"Account temporarily locked after failed attempts. Try again in {remaining}s.",
                    locked_remaining_sec=remaining,
                )

            ok = verify_password(
                password=password,
                stored_hash_hex=row["password_hash"],
                stored_salt_hex=row["password_salt"],
                iterations=int(row["iterations"]),
            )
            if ok:
                conn.execute(
                    """
                    UPDATE users
                    SET failed_attempts = 0, locked_until = 0.0
                    WHERE username = ?
                    """,
                    (clean_user,),
                )
                conn.commit()
                return AuthResult(
                    True,
                    user=AuthenticatedUser(
                        username=row["username"],
                        role=row["role"],
                        display_name=row["display_name"],
                        created_utc=row["created_utc"],
                    ),
                )

            attempts = int(row["failed_attempts"] or 0) + 1
            if attempts >= self.max_failed_attempts:
                new_locked_until = now + self.lockout_seconds
                conn.execute(
                    """
                    UPDATE users
                    SET failed_attempts = ?, locked_until = ?
                    WHERE username = ?
                    """,
                    (attempts, new_locked_until, clean_user),
                )
                conn.commit()
                return AuthResult(
                    False,
                    error=(
                        f"Too many failed attempts ({attempts}). "
                        f"Account locked for {self.lockout_seconds}s."
                    ),
                    locked_remaining_sec=self.lockout_seconds,
                )

            conn.execute(
                """
                UPDATE users
                SET failed_attempts = ?
                WHERE username = ?
                """,
                (attempts, clean_user),
            )
            conn.commit()
            remaining_tries = self.max_failed_attempts - attempts
            return AuthResult(
                False,
                error=f"Invalid username or password ({remaining_tries} attempt(s) left before lockout).",
            )
