#!/usr/bin/env python3
"""`swegemma eval` with a subprocess sandbox that mirrors the Kaggle Docker sandbox.

swegemma 0.2.7 with `--sandbox subprocess` does not reproduce the scoring environment:
  * the task venv is created from the interpreter running swegemma (3.12 here, 3.13 on Kaggle)
    and gets the eval env's site-packages via `_host_env.pth` - i.e. google-adk's fastapi,
    starlette, rich, requests, httpx instead of the task's wheels; no pytest at all;
  * `install_test_dependencies` / `install_editable_package` return early for subprocess;
  * `setup_container_wheels` copies the wheels dir as `/wheels/wheels/`, so `/wheels/*.whl` is empty.

This wrapper patches those spots and otherwise runs the stock CLI:
  * each sandbox gets a fresh Python 3.13 venv with the packages from data/docker/Dockerfile.sandbox
    (+ imp.py / telnetlib.py shims), no host site-packages;
  * task wheels are linked into the sandbox `/wheels`;
  * dependencies: the highest version of every task wheel (swegemma's own dedup) is installed with uv,
    except the task's own distribution (its code must come from /workspace); then the repository's
    own test requirements and dependencies missing from the wheel set (PyPI mirror), plus a few
    oracle-derived pins (REPO_PINS); then the official
    data/sandbox/setup.py runs with `--fast-path` (editable install, pytest.ini, conftest).
    Docker instead unpacks wheels over the image's site-packages; equivalence is checked with --oracle.

  * isolation: agent and grading commands run under scripts/isolate.sh (user namespaces: only the
    sandbox dir and the 3.13 interpreter are visible under /data and /home, no network);
  * the task's own distribution is removed from /wheels (later releases contain the fix);
  * ADK context compaction / caching configured as in Kaggle's inference.py (the CLI leaves it off).

Extra flags: `--oracle` replaces the agent with the task's gold patch (sanity check of the sandbox),
`--null` with an empty patch (the task's tests must then fail).
`SWE_NO_ISOLATE=1` disables isolation. `SWE_EXT_LOCKS=<dir>`: external tasks (scripts/ext/) install
the pinned environment <dir>/<instance_id>.txt instead of the competition wheels.
`SWE_L4_PACE=1|virtual`: LLM calls take Kaggle's 4x L4 latency, by sleeping or on a virtual clock
(see the pacing section).
"""
import contextvars
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import swegemma.evaluate as ev
import swegemma.harness.agent_runner as ar
import swegemma.harness.container_setup as cs
import swegemma.harness.verification as ver
import swegemma.sandbox.subprocess as sbx
from swegemma.sandbox.subprocess import SubprocessManager

SANDBOX_PYTHON = os.environ.get(
    'SANDBOX_PYTHON', '/home/a_akifev/.pyenv/versions/3.13.7/bin/python3.13'
)
UV = shutil.which('uv') or '/usr/local/bin/uv'
DATA = Path(os.environ['SWE_DATA'])
# data/docker/Dockerfile.sandbox
BASE_PACKAGES = [
    'pytest', 'pytest-timeout==2.1.0', 'typer', 'pdm-backend', 'setuptools', 'wheel',
    'poetry-core', 'hatchling', 'flit-core', 'editables',
]
SHIMS = [DATA / 'docker' / 'imp.py', DATA / 'docker' / 'telnetlib.py']


def _paths(manager: SubprocessManager, sandbox_id: str) -> dict:
    with manager._lock:
        return dict(manager._sandboxes[sandbox_id])


def _venv_site_packages(venv: Path) -> Path:
    return next(venv.glob('lib/python3*/site-packages'))


# --- sandbox venv: Python 3.13 + Dockerfile packages, no host site-packages --------------------

_orig_start = SubprocessManager.start


def _start(self: SubprocessManager) -> str:
    self.system_site_packages = False
    sandbox_id = _orig_start(self)
    venv = _paths(self, sandbox_id)['venv']
    shutil.rmtree(venv)
    run = lambda *cmd: subprocess.run(cmd, check=True, capture_output=True, text=True)  # noqa: E731
    run(UV, 'venv', '--seed', '--python', SANDBOX_PYTHON, str(venv))
    run(UV, 'pip', 'install', '--python', str(venv / 'bin' / 'python'), *BASE_PACKAGES)
    sp = _venv_site_packages(venv)
    for shim in SHIMS:
        shutil.copy(shim, sp / shim.name)
    return sandbox_id


SubprocessManager.start = _start

# --- isolation: every sandbox command (agent tools and grading) runs under scripts/isolate.sh ---
# Without it the agent ran `find /` and read newer releases of the task's library from host venvs.

ISOLATE = Path(__file__).with_name('isolate.sh')
SANDBOX_PREFIX = str(Path(SANDBOX_PYTHON).resolve().parent.parent)
_setup_phase = threading.local()
_orig_execute = sbx.execute_subprocess_command


def _execute(*args, **kwargs):
    command = kwargs.get('command')
    if (os.environ.get('SWE_NO_ISOLATE') or getattr(_setup_phase, 'on', False)
            or not (isinstance(command, list) and command[:2] == ['/bin/bash', '-c'])):
        return _orig_execute(*args, **kwargs)
    root = Path(kwargs['cwd']).parent  # cwd is <sandbox root>/workspace
    # the sandbox passes its own env to the command: SANDBOX_CPUS (CPU quota, isolate.sh) goes explicitly
    quota = [f'SANDBOX_CPUS={os.environ["SANDBOX_CPUS"]}'] if os.environ.get('SANDBOX_CPUS') else []
    kwargs['command'] = ['/usr/bin/env', *quota, '/bin/bash', str(ISOLATE), str(root), SANDBOX_PREFIX, command[2]]
    return _orig_execute(*args, **kwargs)


sbx.execute_subprocess_command = _execute


# --- wheels, dependencies, editable install ----------------------------------------------------

_SUBPROCESS = {'SubprocessManager', 'SubprocessSandbox'}
_orig_setup_wheels = cs.setup_container_wheels
_orig_install_deps = cs.install_test_dependencies


def setup_container_wheels(docker, container_id, config):
    if type(docker).__name__ not in _SUBPROCESS:
        return _orig_setup_wheels(docker, container_id, config)
    src = cs.resolve_wheels_dir(config)
    dst = _paths(docker, container_id)['wheels']
    if src is None or any(dst.glob('*.whl')):
        return
    for whl in src.glob('*.whl'):
        (dst / whl.name).symlink_to(whl)


def _task_wheels(wheels_dir: Path, repo: str) -> list[Path]:
    """Highest py3.13-compatible version of every wheel (swegemma's own dedup), minus the packages
    that the image provides (swegemma's skip list) and minus the task's own distribution, whose code
    must come from /workspace (editable install by setup.py)."""
    skip = {'pytest', 'pytest_timeout', 'pytest_asyncio', 'pytest_httpbin', 'pytest_xdist',
            'pluggy', 'pip', 'setuptools', 'wheel'}
    if repo:
        skip.add(re.sub(r'[-_.]+', '_', repo.rsplit('/', 1)[-1]).lower())
    picked = cs._deduplicate_wheels([str(p) for p in wheels_dir.glob('*.whl')])
    return [w for w in picked if re.sub(r'[-_.]+', '_', w.name.split('-', 1)[0]).lower() not in skip]


# Versions the task wheels get wrong for a repo, found with --oracle (gold patch must pass).
REPO_PINS = {
    'rich': ['pygments==2.20.0'],  # rich_4070 & co: syntax-highlighting snapshots differ under 2.21.0
}
_SKIP_REQS = {'pytest'}  # the image's pytest stays


def _req_name(line: str) -> str | None:
    line = line.split('#', 1)[0].strip()
    if not line or line.startswith('-'):
        return None
    m = re.match(r'^([A-Za-z0-9][A-Za-z0-9._-]*)', line)
    return m.group(1) if m else None


def _test_requirements(workspace: Path) -> set[str]:
    """Names of test/dev requirements declared by the repository itself."""
    import tomllib

    names: set[str] = set()
    for f in workspace.glob('requirements*.txt'):
        if any(k in f.name for k in ('test', 'dev')):
            names.update(n for n in map(_req_name, f.read_text(errors='ignore').splitlines()) if n)
    pyproject = workspace / 'pyproject.toml'
    if pyproject.exists():
        data = tomllib.loads(pyproject.read_text(errors='ignore'))
        groups = dict(data.get('dependency-groups', {}))
        groups.update(data.get('project', {}).get('optional-dependencies', {}))
        for key, reqs in groups.items():
            if any(k in key for k in ('test', 'dev')):
                names.update(n for r in reqs if isinstance(r, str) and (n := _req_name(r)))
        poetry = data.get('tool', {}).get('poetry', {})
        dev = dict(poetry.get('dev-dependencies', {}))
        for gname, g in poetry.get('group', {}).items():
            if any(k in gname for k in ('test', 'dev')):
                dev.update(g.get('dependencies', {}))
        names.update(dev)
    return names


def _norm(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def _install_task_env(run, python, paths, repo, repo_short, config):
    """Competition tasks: task wheels + the repository's own requirements (mirror)."""
    wheels_dir = cs.resolve_wheels_dir(config)
    find_links = ['--find-links', str(wheels_dir)] if wheels_dir else []
    if wheels_dir is not None:
        # 1. Task wheels, one version each (real install with RECORD, not an overlay).
        res = run(UV, 'pip', 'install', '--python', python, '--no-deps', '--reinstall', '--offline',
                  *map(str, _task_wheels(wheels_dir, repo)))
        if res.returncode:
            raise cs.ContainerSetupError(f'wheel install failed: {res.stderr}')
    # 2. The repository's own version constraints (old fastapi snapshots need old starlette):
    #    resolve the workspace package against what is installed, wheels first, then the mirror.
    run(UV, 'pip', 'install', '--python', python, *find_links, '-e', str(paths['workspace']))
    # 3. Repo-specific pins and the repository's own test requirements that are still missing
    #    (wheels first, then the PyPI mirror), e.g. dirty-equals, pytest-httpbin.
    installed = {_norm(l.split('==')[0]) for l in run(UV, 'pip', 'freeze', '--python', python).stdout.split()}
    wanted = [n for n in _test_requirements(paths['workspace'])
              if _norm(n) not in installed and _norm(n) not in _SKIP_REQS and _norm(n) != repo_short]
    extra = REPO_PINS.get(repo_short, []) + wanted
    if extra:
        run(UV, 'pip', 'install', '--python', python, *find_links, *extra)
    # 4. Dependencies the wheel set lacks (e.g. typing-inspection for pydantic 2.13).
    for _ in range(3):
        res = run(UV, 'pip', 'check', '--python', python)
        missing = sorted(set(re.findall(r"requires `([A-Za-z0-9._-]+)[^`]*`, but it's not installed",
                                        res.stdout + res.stderr)))
        missing = [m for m in missing if _norm(m) != repo_short]
        if not missing:
            break
        run(UV, 'pip', 'install', '--python', python, *find_links, *missing)


# --- external tasks (data/ext, scripts/ext/*): per-task environment pinned on the Mac ------------
# SWE_EXT_LOCKS=<dir> with <instance_id>.txt: `uv pip compile` output resolved as of the task date.
# The task is passed down through a ContextVar set in Evaluator.evaluate_task (asyncio.to_thread
# copies the context into the setup threads).

EXT_LOCKS = Path(os.environ['SWE_EXT_LOCKS']) if os.environ.get('SWE_EXT_LOCKS') else None
_current_task = contextvars.ContextVar('swe_current_task', default=None)
_orig_evaluate_task = ev.Evaluator.evaluate_task


async def _evaluate_task(self, task, *args, **kwargs):
    _current_task.set(task)
    return await _orig_evaluate_task(self, task, *args, **kwargs)


ev.Evaluator.evaluate_task = _evaluate_task


def _ext_lock() -> Path | None:
    task = _current_task.get()
    if EXT_LOCKS is None or task is None:
        return None
    lock = EXT_LOCKS / f'{task.instance_id}.txt'
    return lock if lock.exists() else None


def _install_ext_env(run, python, workspace: Path, lock: Path):
    env = {**os.environ, 'SETUPTOOLS_SCM_PRETEND_VERSION': '0.1.0', 'UV_HTTP_RETRIES': '10'}

    def install(*args):
        # uv cache first (scripts/ext/prewarm.sh fills it): the mirror answers 503 under parallel installs
        for mode in (['--offline'], []):
            res = subprocess.run([UV, 'pip', 'install', '--python', python, *mode, *args],
                                 capture_output=True, text=True, env=env)
            if res.returncode == 0:
                break
        return res

    res = install('-r', str(lock))
    if res.returncode:
        raise cs.ContainerSetupError(f'ext lock install failed: {res.stderr[-2000:]}')
    # the task's own code must come from /workspace (replaces a pinned release of the same name)
    res = install('--no-deps', '-e', str(workspace))
    if res.returncode:
        print(f'[ext] editable install failed (setup.py .pth fallback): {res.stderr[-500:]}', file=sys.stderr)


def install_test_dependencies(docker, container_id, repo='', *, fast_path=True, config=None):
    if type(docker).__name__ not in _SUBPROCESS:
        return _orig_install_deps(docker, container_id, repo, fast_path=fast_path, config=config)
    paths = _paths(docker, container_id)
    python = str(paths['venv'] / 'bin' / 'python')
    repo_short = repo.rsplit('/', 1)[-1].lower()
    run = lambda *cmd: subprocess.run(cmd, capture_output=True, text=True)  # noqa: E731
    lock = _ext_lock()
    if lock is not None:
        _install_ext_env(run, python, paths['workspace'], lock)
    else:
        _install_task_env(run, python, paths, repo, repo_short, config)
    script = (cs.resolve_sandbox_setup_script(config) or DATA / 'sandbox' / 'setup.py').read_text()
    script = script.replace('Path("/wheels")', f'Path("{paths["wheels"]}")')
    (paths['tmp'] / 'setup.py').write_text(script)
    flag = '--fast-path' if fast_path else ''
    _setup_phase.on = True  # harness setup, not the agent: needs the wheel symlinks into /data
    try:
        res = docker.exec(container_id, f'python3 /tmp/setup.py {flag} {repo}'.strip())
    finally:
        _setup_phase.on = False
    if res.exit_code != 0:
        raise cs.ContainerSetupError(f'sandbox setup.py failed: {res.stderr or res.stdout}')
    # Hide the task's own distribution from /wheels: newer releases contain the gold fix
    # (seen: the agent unzipped a later fastapi wheel and copied the solution).
    for whl in paths['wheels'].glob('*.whl'):
        if _norm(whl.name.split('-', 1)[0]) == _norm(repo_short):
            whl.unlink()


def install_editable_package(docker, container_id):
    return None  # setup.py does it (as in the container, where both run)


for module in (cs, ar, ver, ev):
    for name, fn in (
        ('setup_container_wheels', setup_container_wheels),
        ('install_test_dependencies', install_test_dependencies),
        ('install_editable_package', install_editable_package),
    ):
        if hasattr(module, name):
            setattr(module, name, fn)

# --- context management as in Kaggle's scripts/inference.py (HARNESS_README §7.2) ------------
# The CLI leaves both None, so without this the prompt grows until ContextWindowExceeded.

from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import EventsCompactionConfig
from swegemma.config import EvalConfig

_orig_post_init = EvalConfig.__post_init__


def _post_init(self):
    _orig_post_init(self)
    if self.events_compaction_config is None:
        self.events_compaction_config = EventsCompactionConfig(
            compaction_interval=5, overlap_size=2, token_threshold=14336, event_retention_size=5)
    if self.context_cache_config is None:
        self.context_cache_config = ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10)


EvalConfig.__post_init__ = _post_init

# --- optional L4 pacing: LLM calls take as long as on Kaggle's 4x L4 ------------------------------
# Latency model fitted on public 4x L4 runs (vLLM 0.19.1, TP=4, one task at a time;
# refs/kaggle/l4_throughput.md): 28.9 ms per output token (thinking included) + 0.69 ms per uncached
# prompt token + 0.055 ms per context token. Uncached = growth of the prompt since the task's previous
# call (prefix caching), the whole prompt after compaction.
#   SWE_L4_PACE=1        the H200 answers faster; the difference is slept, so the wall-clock limits of
#                        eval_config.yaml bind as they do on Kaggle;
#   SWE_L4_PACE=virtual  no sleeping: the difference is added to the task's agent clock instead
#                        (SwegemmaContext.agent_elapsed_seconds: budget checks, get_status, the harness's
#                        session-timeout checks). A call that would end past the time limit on L4 raises
#                        TimeoutError - what asyncio.timeout does on Kaggle mid-generation. Tool commands
#                        still run in real time.

if os.environ.get('SWE_L4_PACE'):
    import asyncio
    import time

    from google.adk.models.lite_llm import LiteLlm
    from swegemma.context import SwegemmaContext

    _VIRTUAL = os.environ['SWE_L4_PACE'] == 'virtual'
    from adk_eval_core.errors import EvalCoreError

    class _PacedTimeout(EvalCoreError, TimeoutError):
        """Virtual L4 time limit: EvalCoreError so ModelRetryPlugin does not retry it, TimeoutError so the
        harness ends the session as 'Agent exceeded session timeout' and keeps the diff."""
    _PACE = dict(out=0.0289, new=0.00069, ctx=0.000055)
    _last_prompt: dict[str, int] = {}
    # virtual mode: L4 time minus H200 time of the task's LLM calls so far (negative when the node is slower)
    _debt: dict[str, float] = {}
    _contexts: dict[str, SwegemmaContext] = {}
    _orig_generate = LiteLlm.generate_content_async

    if _VIRTUAL:
        _orig_start_session = SwegemmaContext.start_agent_session
        _orig_agent_elapsed = SwegemmaContext.agent_elapsed_seconds.fget

        def _start_agent_session(self):
            _orig_start_session(self)
            _debt[self.task_id] = 0.0
            _contexts[self.task_id] = self

        def _agent_elapsed(self):
            real = _orig_agent_elapsed(self)
            return real + _debt.get(self.task_id, 0.0) if self.agent_start_time is not None else real

        SwegemmaContext.start_agent_session = _start_agent_session
        SwegemmaContext.agent_elapsed_seconds = property(_agent_elapsed)

        # The runner also wraps the session in asyncio.timeout(time_minutes * 60) on the wall clock, which would
        # cut tasks early when the node is slower than L4; the virtual budget checks enforce the limit, keep
        # the wall-clock timeout only as a hang guard.
        import types
        from swegemma.harness import agent_runner as _agent_runner
        _shim = types.SimpleNamespace(**vars(asyncio))
        _shim.timeout = lambda s: asyncio.timeout(None if s is None else 3 * s)
        _agent_runner.asyncio = _shim

    async def _paced_generate(self, llm_request, stream=False):
        task = _current_task.get()
        key = task.instance_id if task is not None else ''
        ctx = _contexts.get(key) if _VIRTUAL else None
        v0 = ctx.agent_elapsed_seconds if ctx is not None else 0.0
        t0 = time.monotonic()
        try:
            responses = [r async for r in _orig_generate(self, llm_request, stream=stream)]
        except BaseException:
            if _VIRTUAL:  # a failed call (server error, hung server) takes no L4 time; retries are paced on their own
                _debt[key] = _debt.get(key, 0.0) - (time.monotonic() - t0)
            raise
        usage = next((r.usage_metadata for r in reversed(responses) if r.usage_metadata), None)
        if usage is not None:
            prompt = usage.prompt_token_count or 0
            out = (usage.candidates_token_count or 0)
            prev = _last_prompt.get(key, 0)
            new = prompt - prev if prompt >= prev else prompt
            _last_prompt[key] = prompt
            target = _PACE['out'] * out + _PACE['new'] * new + _PACE['ctx'] * prompt
            actual = time.monotonic() - t0
            # one line per call: the run is Kaggle-like only while actual <= target (H200 not overloaded)
            print(f'[pace] target={target:.1f} actual={actual:.1f} out={out} new={new}', file=sys.stderr, flush=True)
            if not _VIRTUAL:
                if target > actual:
                    await asyncio.sleep(target - actual)
            else:
                _debt[key] = _debt.get(key, 0.0) + target - actual  # the call takes exactly its L4 time
                limit = ctx.budget.time_minutes * 60 if ctx is not None and ctx.budget.time_minutes else None
                if limit is not None and v0 + target > limit:
                    print(f'[pace] virtual timeout at {v0 + target:.0f}s > {limit:.0f}s', file=sys.stderr, flush=True)
                    raise _PacedTimeout('L4-paced session time limit')
        for r in responses:
            yield r

    LiteLlm.generate_content_async = _paced_generate

# --- optional oracle mode ----------------------------------------------------------------------

if '--null' in sys.argv:  # empty patch: the task's tests must fail without a fix
    sys.argv.remove('--null')
    async def _null(self, task, *args, **kwargs):
        return '', None, ev.SessionTrace()

    ev.Evaluator._run_agent_sandbox = _null

if '--oracle' in sys.argv:
    sys.argv.remove('--oracle')
    async def _oracle(self, task, *args, **kwargs):
        return task.patch, None, ev.SessionTrace()

    ev.Evaluator._run_agent_sandbox = _oracle

if __name__ == '__main__':
    from swegemma.cli import main

    sys.exit(main())
