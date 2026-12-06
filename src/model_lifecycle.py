"""Optional lifecycle measurements without query text or recording paths."""
import json
import logging
import os
from datetime import datetime, timezone


def log_event(event, **fields):
    if os.getenv('JARVISTRACE_MODEL_METRICS') == '1':
        logging.getLogger('uvicorn.error').warning(
            '%s', json.dumps(dict(event=event,pid=os.getpid(),
                                 at=datetime.now(timezone.utc).isoformat(),**fields))
        )
