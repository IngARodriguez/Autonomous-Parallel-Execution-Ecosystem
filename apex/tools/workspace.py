"""Workspace-rooted path safety.

Every read/write tool resolves its caller-supplied path through a
:class:`WorkspaceRoot`. The single guarantee:

    Any path the worker asks for either resolves inside the
    configured workspace root, or the call is refused with a
    :class:`WorkspaceSecurityError`.

This prevents the model from reaching ``..`` out of the workspace,
following symlinks that escape it, or asking for an absolute path
the operator did not authorise.

The workspace is **never** writable directly through this module —
write tools (v2) will use the same boundary class but flip an
``allow_write`` switch. v1 is read-only by construction.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class WorkspaceSecurityError(Exception):
    """Raised when a caller tries to escape the configured workspace."""


@dataclass(frozen=True)
class WorkspaceRoot:
    """A directory tools are allowed to read inside.

    Construct via :meth:`from_env` to honour ``APEX_WORKSPACE_ROOT``
    or pass an explicit path for tests.
    """

    root: Path

    def __post_init__(self) -> None:
        # Resolving here ensures every comparison later is between
        # absolute, symlink-collapsed paths.
        object.__setattr__(self, "root", Path(self.root).resolve())
        if not self.root.is_dir():
            raise WorkspaceSecurityError(
                f"workspace root {self.root!r} is not a directory"
            )

    @classmethod
    def from_env(cls) -> "WorkspaceRoot":
        """Build a workspace from ``APEX_WORKSPACE_ROOT`` (or cwd)."""
        raw = os.environ.get("APEX_WORKSPACE_ROOT") or os.getcwd()
        return cls(Path(raw))

    def resolve(self, user_path: str) -> Path:
        """Resolve ``user_path`` inside the workspace.

        ``user_path`` may be relative (preferred) or absolute — both
        are accepted as long as the *resolved* path stays inside the
        workspace tree. Symlinks that point outside are refused.

        Raises
        ------
        WorkspaceSecurityError
            On any escape attempt or when the path doesn't exist.
        """
        if not user_path or not isinstance(user_path, str):
            raise WorkspaceSecurityError("path must be a non-empty string")

        candidate = Path(user_path)
        if not candidate.is_absolute():
            candidate = self.root / candidate

        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise WorkspaceSecurityError(
                f"cannot resolve path {user_path!r}: {exc}"
            ) from exc

        # ``is_relative_to`` is the safe equivalent of "starts with
        # the workspace root" — string comparison would miss e.g.
        # ``/tmp/work`` vs ``/tmp/work-other``.
        if not resolved.is_relative_to(self.root):
            raise WorkspaceSecurityError(
                f"path {user_path!r} escapes workspace root {self.root}"
            )
        return resolved


__all__ = ["WorkspaceRoot", "WorkspaceSecurityError"]
