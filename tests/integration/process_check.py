"""An expected input error must never mask a diagnostic from the runtime."""
import subprocess


def run_checked(command, *, timeout, rejection=None):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout)
    if any(marker in result.stdout for marker in
           ("AddressSanitizer", "UndefinedBehaviorSanitizer", "LeakSanitizer", "runtime error:")):
        raise RuntimeError(f"{command}: sanitizer failure\n{result.stdout}")
    if rejection is not None and (result.returncode != 2
            or "AVWiS fatal on rank" in result.stdout or not any(
            "AVWiS error:" in line and rejection in line for line in result.stdout.splitlines())):
        raise ValueError(f"{command}: expected rejection {rejection!r}, got {result.returncode}\n{result.stdout}")
    return result
