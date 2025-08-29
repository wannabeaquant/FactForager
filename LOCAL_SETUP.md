# Local setup and quick validation

This file contains copy-paste commands to set up the project locally and validate Stream B (data + evaluation).

1. Create and activate a virtual environment (PowerShell):

```powershell
# create venv
python -m venv .venv
# activate
. .\.venv\Scripts\Activate.ps1
```

2. Install minimal dependencies:

```powershell
pip install --upgrade pip
pip install pytest scikit-learn
# optional (for WordNet synonym replacement):
# pip install nltk
# python scripts/nltk_setup.py
```

3. Run evaluation to produce `predictions.json` (uses DummyDetector if no trained model is available):

```powershell
# default input is sample_shroom_small.json
python load_model.py --output predictions.json
```

4. Run tests:

```powershell
pytest -q
```

5. Quick all-in-one script (optional):

```powershell
# runs optional nltk setup if you pass --nltk, then evaluation, then tests
python scripts/run_all_local.py --nltk
# or without nltk setup
python scripts/run_all_local.py
```

Notes:

- If you have a trained checkpoint (state_dict), pass it with `--ckpt path/to/checkpoint.pt`.
- To evaluate a different input JSON, pass `--input path/to/data.json`.
- To change the output path for predictions, pass `--output path/to/preds.json`.

Enjoy!
