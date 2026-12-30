"""An expected input error must never mask a diagnostic from the runtime."""
import subprocess


def run_checked(command, *, timeout):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout)
    if any(marker in result.stdout for marker in
           ("AddressSanitizer", "UndefinedBehaviorSanitizer", "LeakSanitizer", "runtime error:")):
        raise RuntimeError(f"{command}: sanitizer failure\n{result.stdout}")
    return result
