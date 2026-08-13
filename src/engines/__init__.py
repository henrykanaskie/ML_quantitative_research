"""Return engines. Every one conforms to `src.contract.ReturnEngine`.

    historical.py  the workhorse — resamples single historical days
    block.py       preserves volatility clustering (added at build step 5)
    gaussian.py    LABELED BASELINE ONLY — understates tails by construction

Imports are intentionally not re-exported here so that a broken engine cannot
prevent the others from loading. Import from the module that owns the class.
"""

__all__: list[str] = []
