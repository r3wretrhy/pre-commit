from __future__ import annotations

import contextlib
import filecmp
import logging
import os.path
import shutil
import stat
import tempfile
import time
from collections.abc import Generator

from pre_commit import git
from pre_commit.errors import FatalError
from pre_commit.util import CalledProcessError
from pre_commit.util import cmd_output
from pre_commit.util import cmd_output_b
from pre_commit.xargs import xargs


logger = logging.getLogger('pre_commit')


class _FilterRestoreConflict(Exception):
    """User changes to a clean/smudge-filtered file did not merge."""


# without forcing submodule.recurse=0, changes in nested submodules will be
# discarded if `submodule.recurse=1` is configured
# we choose this instead of `--no-recurse-submodules` because it works on
# versions of git before that option was added to `git checkout`
_CHECKOUT_CMD = ('git', '-c', 'submodule.recurse=0', 'checkout', '--', '.')


def _git_apply(patch: str) -> None:
    args = ('apply', '--whitespace=nowarn', patch)
    try:
        cmd_output_b('git', *args)
    except CalledProcessError:
        # Retry with autocrlf=false -- see #570
        cmd_output_b('git', '-c', 'core.autocrlf=false', *args)


@contextlib.contextmanager
def _intent_to_add_cleared() -> Generator[None]:
    intent_to_add = git.intent_to_add_files()
    if intent_to_add:
        logger.warning('Unstaged intent-to-add files detected.')

        xargs(('git', 'rm', '--cached', '--'), intent_to_add)
        try:
            yield
        finally:
            xargs(('git', 'add', '--intent-to-add', '--'), intent_to_add)
    else:
        yield


def _diff_index_cmd(tree: str, pathspecs: list[str]) -> tuple[str, ...]:
    return (
        'git', 'diff-index', '--ignore-submodules', '--binary',
        '--exit-code', '--no-color', '--no-ext-diff', tree, '--',
        *pathspecs,
    )


def _diff_fatal(
        retcode: int,
        cmd: tuple[str, ...],
        stderr: bytes | None,
) -> FatalError:
    error = CalledProcessError(retcode, cmd, b'', stderr)
    return FatalError(
        f'pre-commit failed to diff -- perhaps due to permissions?\n\n{error}',
    )


def _under(root: str, git_path: str) -> str:
    return os.path.join(root, *git_path.split('/'))


def _is_exec(path: str) -> bool:
    if not os.path.lexists(path) or os.path.islink(path):
        return False
    return bool(os.lstat(path).st_mode & stat.S_IXUSR)


def _same_entry(a: str, b: str) -> bool:
    a_exists, b_exists = os.path.lexists(a), os.path.lexists(b)
    if not a_exists or not b_exists:
        return a_exists is b_exists
    a_link, b_link = os.path.islink(a), os.path.islink(b)
    if a_link or b_link:
        return a_link and b_link and os.readlink(a) == os.readlink(b)
    if not (os.path.isfile(a) and os.path.isfile(b)):
        return False
    return filecmp.cmp(a, b, shallow=False)


def _remove_path(path: str) -> None:
    if os.path.lexists(path):
        os.remove(path)


def _write_exec(path: str, exec_bit: bool) -> None:
    os.chmod(path, 0o755 if exec_bit else 0o644)


def _copy_entry(src: str, dest: str) -> None:
    parent = os.path.dirname(dest)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.islink(src):
        os.symlink(os.readlink(src), dest)
        return
    shutil.copyfile(src, dest)
    _write_exec(dest, _is_exec(src))


def _install_entry(dest: str, src: str, *, exec_bit: bool | None) -> None:
    """Copy `src` onto `dest`. A missing `src` deletes `dest`."""
    if not os.path.lexists(src):
        _remove_path(dest)
        return
    parent = os.path.dirname(dest)
    if parent:
        os.makedirs(parent, exist_ok=True)
    _remove_path(dest)
    if os.path.islink(src):
        os.symlink(os.readlink(src), dest)
        return
    shutil.copyfile(src, dest)
    if exec_bit is None:
        exec_bit = _is_exec(src)
    _write_exec(dest, exec_bit)


def _binary_filtered_paths(tree: str) -> list[str]:
    """Paths whose clean-filter output git represents as a binary diff.

    `git diff-index --binary` for those paths records postimage hashes of
    the *cleaned* blob and a body of the worktree bytes. `git apply` then
    rejects the patch. Textual filters still round-trip and are left alone.
    """
    cmd = (
        'git', 'diff-index', '--numstat', '-z', '--ignore-submodules',
        '--exit-code', tree, '--',
    )
    retcode, stdout, stderr = cmd_output_b(*cmd, check=False)
    if retcode not in (0, 1):
        raise _diff_fatal(retcode, cmd, stderr)

    binary: list[str] = []
    for record in stdout.split(b'\0'):
        if not record:
            continue
        added, deleted, path = record.split(b'\t', 2)
        if added == b'-' and deleted == b'-':
            binary.append(os.fsdecode(path))
    if not binary:
        return []

    _, out, _ = cmd_output_b(
        'git', 'check-attr', '-z', 'filter', '--', *binary,
    )
    filtered: list[str] = []
    parts = out.split(b'\0')
    i = 0
    while i + 2 < len(parts):
        path_b, _, value = parts[i:i + 3]
        i += 3
        if value not in {b'unspecified', b'unset', b''}:
            filtered.append(os.fsdecode(path_b))
    return filtered


def _snapshot_filtered(patch_dir: str, paths: list[str]) -> tuple[str, str]:
    """Save worktree bytes and the smudged index copy for `paths`."""
    os.makedirs(patch_dir, exist_ok=True)
    root = tempfile.mkdtemp(prefix='filt', dir=patch_dir)
    base_root = os.path.join(root, 'base')
    user_root = os.path.join(root, 'user')
    os.makedirs(base_root)
    os.makedirs(user_root)
    for path in paths:
        if os.path.lexists(path):
            _copy_entry(path, _under(user_root, path))

    prefix = os.path.abspath(base_root).replace('\\', '/') + '/'
    retcode, _stdout, stderr = cmd_output_b(
        'git', 'checkout-index', f'--prefix={prefix}', '--', *paths,
        check=False,
    )
    if retcode:
        error = CalledProcessError(
            retcode, ('git', 'checkout-index'), b'', stderr,
        )
        raise FatalError(
            'pre-commit failed to save filtered unstaged changes.\n\n'
            f'{error}',
        )
    return base_root, user_root


def _merge_text(current: str, base: str, user: str) -> bytes | None:
    retcode, out, _ = cmd_output_b(
        'git', 'merge-file', '-p', '--', current, base, user,
        check=False,
    )
    if retcode != 0 or out is None:
        return None
    return out


def _restore_filtered(
        paths: list[str],
        base_root: str,
        user_root: str,
        *,
        merge: bool,
) -> bool:
    for path in paths:
        current = path
        base = _under(base_root, path)
        user = _under(user_root, path)
        if not merge:
            _install_entry(current, user, exec_bit=None)
            continue

        user_exists = os.path.lexists(user)
        if not user_exists:
            if not os.path.lexists(current) or _same_entry(current, base):
                _remove_path(current)
                continue
            return False
        if not os.path.lexists(current):
            return False
        if _same_entry(current, base):
            # Hook did not change the bytes. Keep a hook-only mode change
            # when the user did not change the mode themselves.
            exec_bit = None
            if (
                    os.path.isfile(user) and not os.path.islink(user) and
                    os.path.isfile(base) and not os.path.islink(base) and
                    os.path.isfile(current) and not os.path.islink(current) and
                    _is_exec(user) == _is_exec(base)
            ):
                exec_bit = _is_exec(current)
            _install_entry(current, user, exec_bit=exec_bit)
            continue

        if not (
                os.path.isfile(current) and not os.path.islink(current) and
                os.path.isfile(base) and not os.path.islink(base) and
                os.path.isfile(user) and not os.path.islink(user)
        ):
            return False
        merged = _merge_text(current, base, user)
        if merged is None:
            return False
        hook_exec = _is_exec(current)
        _remove_path(current)
        parent = os.path.dirname(current)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(current, 'wb') as f:
            f.write(merged)
        exec_bit = (
            _is_exec(user) if _is_exec(user) != _is_exec(base) else hook_exec
        )
        _write_exec(current, exec_bit)
    return True


def _restore_unstaged(
        patch_filename: str | None,
        filtered: list[str],
        base_root: str,
        user_root: str,
        *,
        merge: bool,
) -> None:
    if patch_filename is not None:
        _git_apply(patch_filename)
    if filtered and not _restore_filtered(
            filtered, base_root, user_root, merge=merge,
    ):
        raise _FilterRestoreConflict()


@contextlib.contextmanager
def _unstaged_changes_cleared(patch_dir: str) -> Generator[None]:
    tree = cmd_output('git', 'write-tree')[1].strip()
    diff_cmd = _diff_index_cmd(tree, [])
    retcode, diff_stdout, diff_stderr = cmd_output_b(*diff_cmd, check=False)
    if retcode == 0:
        # There weren't any staged files so we don't need to do anything
        # special
        yield
    elif retcode == 1 and not diff_stdout.strip():  # pragma: no cover
        # due to behaviour (probably a bug?) in git with crlf endings and
        # autocrlf set to either `true` or `input` sometimes git will refuse
        # to show a crlf-only diff to us :(
        # update: apparently fixed in git 2.98.0rc1 -- c180157a5119b348
        yield
    elif retcode == 1 and diff_stdout.strip():
        filtered = _binary_filtered_paths(tree)
        patch_bytes = diff_stdout
        base_root = ''
        user_root = ''
        if filtered:
            # Drop broken binary hunks; the snapshot restores those paths.
            excludes = [f':(exclude,literal){path}' for path in filtered]
            diff_cmd = _diff_index_cmd(tree, excludes)
            retcode, patch_bytes, diff_stderr = cmd_output_b(
                *diff_cmd, check=False,
            )
            if retcode not in (0, 1):
                raise _diff_fatal(retcode, diff_cmd, diff_stderr)
            base_root, user_root = _snapshot_filtered(patch_dir, filtered)

        patch_filename = None
        if patch_bytes.strip():
            patch_filename = f'patch{int(time.time())}-{os.getpid()}'
            patch_filename = os.path.join(patch_dir, patch_filename)
            os.makedirs(patch_dir, exist_ok=True)
            with open(patch_filename, 'wb') as patch_file:
                patch_file.write(patch_bytes)

        stash_dest = patch_filename or user_root
        logger.warning('Unstaged files detected.')
        logger.info(f'Stashing unstaged files to {stash_dest}.')

        # prevent recursive post-checkout hooks (#1418)
        no_checkout_env = dict(os.environ, _PRE_COMMIT_SKIP_POST_CHECKOUT='1')

        try:
            cmd_output_b(*_CHECKOUT_CMD, env=no_checkout_env)
            yield
        finally:
            # Try to apply the patch we saved
            try:
                _restore_unstaged(
                    patch_filename, filtered, base_root, user_root, merge=True,
                )
            except (CalledProcessError, _FilterRestoreConflict):
                logger.warning(
                    'Stashed changes conflicted with hook auto-fixes... '
                    'Rolling back fixes...',
                )
                # We failed to apply the patch, presumably due to fixes made
                # by hooks.
                # Roll back the changes made by hooks.
                cmd_output_b(*_CHECKOUT_CMD, env=no_checkout_env)
                _restore_unstaged(
                    patch_filename, filtered, base_root, user_root,
                    merge=False,
                )

            logger.info(f'Restored changes from {stash_dest}.')
    else:  # pragma: win32 no cover
        # some error occurred while requesting the diff
        raise _diff_fatal(retcode, diff_cmd, diff_stderr)


@contextlib.contextmanager
def staged_files_only(patch_dir: str) -> Generator[None]:
    """Clear any unstaged changes from the git working directory inside this
    context.
    """
    with _intent_to_add_cleared(), _unstaged_changes_cleared(patch_dir):
        yield
