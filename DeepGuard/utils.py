"""utils.py — small shared helpers."""
try:
    from tqdm import tqdm  # noqa: F401  (pre-installed on Colab)
except ImportError:
    class tqdm:  # minimal stand-in: no bar, same interface
        def __init__(self, it=None, total=None, desc=None, leave=True, **kw):
            self.it = it

        def __iter__(self):
            return iter(self.it if self.it is not None else [])

        def update(self, n=1):
            pass

        def close(self):
            pass

        def set_postfix(self, *a, **k):
            pass
