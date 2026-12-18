"""Run audit commands and preserve their logs, including on MPI timeout."""

import os
import signal
import subprocess


def _signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        # The launcher may have already exited.
        pass


def run_logged(command, log_path, timeout, *, cwd=None, separate_stderr=False, grace=10):
    """Return (exit code, output, timed out), with the output saved to log_path."""
    stderr_target = subprocess.PIPE if separate_stderr else subprocess.STDOUT
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=stderr_target,
                          text=True, start_new_session=True) as process:
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            if grace:
                _signal_group(process, signal.SIGTERM)
                try:
                    stdout, stderr = process.communicate(timeout=grace)
                except subprocess.TimeoutExpired:
                    _signal_group(process, signal.SIGKILL)
                    stdout, stderr = process.communicate()
            else:
                _signal_group(process, signal.SIGKILL)
                stdout, stderr = process.communicate()
        output = stdout + (stderr or "")
        log_path.write_text(output)
        return process.returncode, output, timed_out
