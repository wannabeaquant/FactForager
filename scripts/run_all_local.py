import subprocess
import sys
from pathlib import Path


def run(command, check=True):
    print(f'> {command}')
    res = subprocess.run(command, shell=True)
    if check and res.returncode != 0:
        print(f'Command failed: {command}')
        sys.exit(res.returncode)


def main():
    # optional: run nltk setup
    if '--nltk' in sys.argv:
        run('python scripts/nltk_setup.py')

    # run evaluation
    run('python load_model.py')

    # run tests
    run('python -m pytest -q')


if __name__ == '__main__':
    main()
