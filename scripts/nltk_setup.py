import sys
import importlib


def ensure_wordnet():
    """Ensure NLTK WordNet corpus is available.

    This function avoids importing `nltk` at module import time so editors like
    Pylance won't flag missing imports. At runtime we attempt to import and
    download if necessary.
    """
    try:
        nltk = importlib.import_module('nltk')
    except Exception:
        print('NLTK package is not installed in this environment. Please install it:')
        print('    pip install nltk')
        return False

    try:
        wordnet = importlib.import_module('nltk.corpus.wordnet')
        _ = wordnet.synsets('test')
        print('WordNet already available')
        return True
    except Exception:
        print('WordNet not available — downloading...')
        try:
            nltk.download('wordnet')
            wordnet = importlib.import_module('nltk.corpus.wordnet')
            _ = wordnet.synsets('test')
            print('WordNet downloaded successfully')
            return True
        except Exception as e:
            print('Failed to download WordNet:', e)
            return False


if __name__ == '__main__':
    ok = ensure_wordnet()
    sys.exit(0 if ok else 1)
