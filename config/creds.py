"""
Broker API credentials, read from the gitignored .env at the project root.

    KEY=your-alpaca-key
    SECRET=your-alpaca-secret

Never hardcode a key here: this module is committed, .env is not.
"""

import os

from dotenv import load_dotenv

load_dotenv()

KEY = os.getenv("KEY")
SECRET = os.getenv("SECRET")

if not KEY or not SECRET:
    raise RuntimeError(
        "KEY and SECRET must be set in the project-root .env file. "
        "See config/creds.py for the expected format."
    )
