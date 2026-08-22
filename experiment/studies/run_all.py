"""Run the Adult, Diabetes, and theta studies concurrently."""
import argparse
import os
import subprocess
import sys


STUDIES = [
    ("adult", "experiment.studies.policy_comparison.run", [], ".jaxcache"),
    ("diabetes", "experiment.studies.policy_comparison.run",
     ["--dataset", "diabetes"], ".jaxcache-diabetes"),
    ("theta", "experiment.studies.theta_sweep.run", [], ".jaxcache-theta-sweep"),
]


def stop(processes):
    """Terminate every child that is still running."""
    for _, process in processes:
        if process.poll() is None:
            process.terminate()
    for _, process in processes:
        process.wait()


def main(quick=False, resume=False):
    processes = []
    try:
        for name, module, arguments, cache in STUDIES:
            command = [sys.executable, "-m", module, *arguments]
            if quick:
                command.append("--quick")
            if resume:
                command.append("--resume")
            environment = os.environ.copy()
            environment["BLOWFISH_JAX_CACHE"] = cache
            process = subprocess.Popen(command, env=environment)
            processes.append((name, process))
            print(f"started {name:<8} pid={process.pid} cache={cache}", flush=True)

        failed = []
        for name, process in processes:
            status = process.wait()
            print(f"finished {name:<8} status={status}", flush=True)
            if status:
                failed.append(name)
    except KeyboardInterrupt:
        print("interrupted; stopping all studies", flush=True)
        stop(processes)
        return 130
    except BaseException:
        stop(processes)
        raise

    if failed:
        print(f"failed studies: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    raise SystemExit(main(options.quick, options.resume))
