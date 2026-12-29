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
RESET_TOKEN_TTL_SECONDS: int = 900  # 15 minutes
RESET_TOKEN_BYTES: int = 32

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
    session_version: int = 1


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


def hash_reset_token(raw_token: str) -> str:
    """Hash a high-entropy single-use recovery token with SHA-256 (never store plaintext)."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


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
                    created_utc TEXT NOT NULL,
                    session_version INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            # Safe migration for existing SQLite databases created before session_version
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(users)").fetchall()
            }
            if "session_version" not in cols:
                conn.execute(
                    "ALTER TABLE users ADD COLUMN session_version INTEGER NOT NULL DEFAULT 1"
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS password_reset_tokens (
                    token_hash TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    used_at REAL,
                    issued_by TEXT NOT NULL DEFAULT ''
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
                        iterations, failed_attempts, locked_until, created_utc, session_version
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, 0.0, ?, 1)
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
                       iterations, failed_attempts, locked_until, created_utc, session_version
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
                        session_version=int(row["session_version"] or 1),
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

    def is_session_valid(self, username: str, session_version: int) -> bool:
        """Verify that a signed session cookie's version matches the user's current version."""
        clean_user = (username or "").strip()
        if not clean_user:
            return False
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT session_version FROM users WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if row is None:
                return False
            return int(row["session_version"] or 1) == int(session_version)

    def issue_password_reset_token(
        self,
        username: str,
        issued_by: str = "local-cli",
        ttl_sec: int = RESET_TOKEN_TTL_SECONDS,
        now_ts: Optional[float] = None,
    ) -> Tuple[bool, Optional[str], float]:
        """Issue a single-use SHA-256-hashed recovery token for an existing user.

        Returns `(found_user, raw_token_or_none, expires_at)`. Plaintext tokens
        are never persisted in SQLite.
        """
        clean_user = (username or "").strip()
        now = float(time.time() if now_ts is None else now_ts)
        expires_at = now + max(60, int(ttl_sec))
        if not clean_user:
            return False, None, expires_at

        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT username FROM users WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if row is None:
                return False, None, expires_at

            raw_token = secrets.token_urlsafe(RESET_TOKEN_BYTES)
            token_hash = hash_reset_token(raw_token)
            created_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

            # Invalidate any earlier unused tokens for this user
            conn.execute(
                "UPDATE password_reset_tokens SET used_at = ? WHERE username = ? AND used_at IS NULL",
                (now, clean_user),
            )
            conn.execute(
                """
                INSERT INTO password_reset_tokens (
                    token_hash, username, created_utc, expires_at, used_at, issued_by
                ) VALUES (?, ?, ?, ?, NULL, ?)
                """,
                (token_hash, clean_user, created_utc, expires_at, (issued_by or "").strip()[:64]),
            )
            conn.commit()
            return True, raw_token, expires_at

    def reset_password_with_token(
        self,
        raw_token: str,
        new_password: str,
        now_ts: Optional[float] = None,
    ) -> AuthResult:
        """Consume a valid single-use token, re-hash password with PBKDF2, and revoke sessions."""
        if not isinstance(new_password, str) or len(new_password) < MIN_PASSWORD_LENGTH:
            return AuthResult(
                False,
                error=f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.",
            )
        clean_token = (raw_token or "").strip()
        if not clean_token:
            return AuthResult(False, error="Invalid or expired recovery token.")

        now = float(time.time() if now_ts is None else now_ts)
        token_hash = hash_reset_token(clean_token)
        pw_hash, pw_salt = hash_password(new_password)

        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT token_hash, username, expires_at, used_at
                FROM password_reset_tokens
                WHERE token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if (
                row is None
                or row["used_at"] is not None
                or float(row["expires_at"] or 0.0) <= now
            ):
                return AuthResult(False, error="Invalid or expired recovery token.")

            target_user = str(row["username"])
            user_row = conn.execute(
                "SELECT username, display_name, role, created_utc, session_version FROM users WHERE username = ?",
                (target_user,),
            ).fetchone()
            if user_row is None:
                return AuthResult(False, error="Invalid or expired recovery token.")

            new_version = int(user_row["session_version"] or 1) + 1
            conn.execute(
                """
                UPDATE users
                SET password_hash = ?, password_salt = ?, iterations = ?,
                    failed_attempts = 0, locked_until = 0.0, session_version = ?
                WHERE username = ?
                """,
                (pw_hash, pw_salt, PBKDF2_ITERATIONS, new_version, target_user),
            )
            # Mark token and any other outstanding tokens for this user as consumed
            conn.execute(
                "UPDATE password_reset_tokens SET used_at = ? WHERE username = ? AND used_at IS NULL",
                (now, target_user),
            )
            conn.commit()
            return AuthResult(
                True,
                user=AuthenticatedUser(
                    username=user_row["username"],
                    role=user_row["role"],
                    display_name=user_row["display_name"],
                    created_utc=user_row["created_utc"],
                    session_version=new_version,
                ),
            )

    def admin_reset_password(self, username: str, new_password: str) -> AuthResult:
        """Local admin/CLI helper to reset a password, clear lockout, and revoke sessions."""
        clean_user = (username or "").strip()
        if not isinstance(new_password, str) or len(new_password) < MIN_PASSWORD_LENGTH:
            return AuthResult(
                False,
                error=f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.",
            )
        if not clean_user:
            return AuthResult(False, error="Username is required.")

        now = float(time.time())
        pw_hash, pw_salt = hash_password(new_password)
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT username, display_name, role, created_utc, session_version FROM users WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if row is None:
                return AuthResult(False, error="User not found.")

            new_version = int(row["session_version"] or 1) + 1
            conn.execute(
                """
                UPDATE users
                SET password_hash = ?, password_salt = ?, iterations = ?,
                    failed_attempts = 0, locked_until = 0.0, session_version = ?
                WHERE username = ?
                """,
                (pw_hash, pw_salt, PBKDF2_ITERATIONS, new_version, clean_user),
            )
            conn.execute(
                "UPDATE password_reset_tokens SET used_at = ? WHERE username = ? AND used_at IS NULL",
                (now, clean_user),
            )
            conn.commit()
            return AuthResult(
                True,
                user=AuthenticatedUser(
                    username=row["username"],
                    role=row["role"],
                    display_name=row["display_name"],
                    created_utc=row["created_utc"],
                    session_version=new_version,
                ),
            )
