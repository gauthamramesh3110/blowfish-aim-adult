"""Serial, single-CPU postprocessing checks of the four fixed pilot fits."""
import os
from pathlib import Path
import subprocess
import sys
from .run import ARMS, ROOT


def main():
    env=os.environ.copy()
    env.update(BLOWFISH_JAX_CACHE='tmp/smooth-aim-runtime/convergence-cache',
               OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for arm in ARMS:
        output=ROOT/'results/convergence'/f'{arm}.json'
        if output.exists():
            print('Existing convergence result:',arm,flush=True)
            continue
        print('START convergence',arm,flush=True)
        subprocess.run([sys.executable,'-B','-m','experiment.studies.smooth_aim_adult.convergence',
                        '--arm',arm,'--iters','5000'],env=env,check=True)
    print('All four convergence audits complete.',flush=True)


if __name__=='__main__':
    main()
