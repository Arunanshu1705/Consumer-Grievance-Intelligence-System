"""Consumer Grievance Intelligence System source package.

Environment workaround: this machine's Windows Application Control policy blocks
several scikit-learn native binaries (``_cython_blas``, ``_quad_tree``, ...),
which makes ``sklearn.metrics`` / ``sklearn.model_selection`` unimportable.
Both XGBoost's ``compat`` and LightGBM's ``compat`` optionally import names from
``sklearn.model_selection`` — we pre-inject a minimal stub providing them so the
boosting libraries import cleanly. The stub classes are only used for optional
sklearn-compatible CV helpers, never by plain fit/predict paths.
"""

import sys
import types

try:
    import sklearn.model_selection  # noqa: F401
except Exception:  # blocked native binary or partial-init KeyError
    if "sklearn.model_selection" not in sys.modules:
        _stub = types.ModuleType("sklearn.model_selection")

        class BaseCrossValidator:
            def split(self, X, y=None, groups=None):  # pragma: no cover
                raise NotImplementedError

            def get_n_splits(self, X=None, y=None, groups=None):
                return 5

        class _SimpleKFold(BaseCrossValidator):
            def __init__(self, n_splits=5):
                self.n_splits = n_splits

            def split(self, X, y=None, groups=None):
                import numpy as _np

                idx = _np.arange(len(X))
                for i in range(self.n_splits):
                    test = idx[i :: self.n_splits]
                    yield _np.setdiff1d(idx, test), test

        class StratifiedKFold(_SimpleKFold):
            def __init__(self, n_splits=5, shuffle=False, random_state=None):
                super().__init__(n_splits)
                self.shuffle = shuffle
                self.random_state = random_state

        class GroupKFold(_SimpleKFold):
            pass

        _stub.BaseCrossValidator = BaseCrossValidator
        _stub.StratifiedKFold = StratifiedKFold
        _stub.GroupKFold = GroupKFold
        _stub.KFold = _SimpleKFold
        sys.modules["sklearn.model_selection"] = _stub
