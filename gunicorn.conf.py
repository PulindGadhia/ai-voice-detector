"""One model/queue per service; threads keep polling and health requests responsive."""
import os
bind = '0.0.0.0:' + os.environ.get('PORT', '8000')
workers = 1
worker_class = 'gthread'
threads = 4
# Model work runs in a bounded background executor, not in a request handler.
timeout = 120
graceful_timeout = 120
accesslog = '-'
errorlog = '-'
capture_output = True
