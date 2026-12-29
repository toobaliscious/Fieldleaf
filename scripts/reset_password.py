"""Local CLI password recovery helper for FieldLeaf (no SMTP/email required).

Usage (from H:\\FieldLeaf_FYP):
    .venv\\Scripts\\python.exe scripts\\reset_password.py --username <user> --mode issue-token
    .venv\\Scripts\\python.exe scripts\\reset_password.py --username <user> --mode reset

Security notes:
    - Runs strictly locally against the workstation SQLite auth database.
    - Never stores plaintext recovery tokens (SHA-256 hash only).
    - Re-hashes passwords with PBKDF2-HMAC-SHA256 (200,000 iterations, random salt).
    - Increments `session_version` so existing signed HttpOnly cookies are revoked.
"""

import argparse
import getpass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.auth.auth_store import (
    DEFAULT_AUTH_DB_PATH,
    RESET_TOKEN_TTL_SECONDS,
    SQLiteAuthStore,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Local FieldLeaf SQLite password recovery helper (single-use token or direct reset)."
    )
    parser.add_argument("--username", required=True, help="Target local username.")
    parser.add_argument(
        "--mode",
        choices=("issue-token", "reset"),
        default="issue-token",
        help="Issue a single-use recovery token (default) or reset password interactively.",
    )
    parser.add_argument(
        "--ttl-sec",
        type=int,
        default=RESET_TOKEN_TTL_SECONDS,
        help=f"Token expiry in seconds (default {RESET_TOKEN_TTL_SECONDS}).",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_AUTH_DB_PATH),
        help="Path to the local SQLite auth database.",
    )
    args = parser.parse_args()

    store = SQLiteAuthStore(args.db)
    if args.mode == "issue-token":
        found, raw_token, _ = store.issue_password_reset_token(
            username=args.username,
            issued_by="local-cli",
            ttl_sec=args.ttl_sec,
        )
        if not found or raw_token is None:
            print("Account not found in local auth database.", file=sys.stderr)
            return 1
        print("Single-use recovery token issued (stored as SHA-256 hash only).")
        print(f"Expires in {max(60, int(args.ttl_sec))} seconds.")
        print(f"Token: {raw_token}")
        return 0

    new_pw = getpass.getpass("New password (min 8 chars): ")
    confirm_pw = getpass.getpass("Confirm new password: ")
    if new_pw != confirm_pw:
        print("Passwords do not match.", file=sys.stderr)
        return 1
    res = store.admin_reset_password(args.username, new_pw)
    if not res.ok:
        print(res.error or "Password reset failed.", file=sys.stderr)
        return 1
    print(f"Password updated for '{args.username}'. Existing sessions revoked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
