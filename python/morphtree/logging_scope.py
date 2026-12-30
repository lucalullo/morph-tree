"""Quiet this fit's Optuna info logs without changing global logger levels."""
from contextlib import contextmanager
import logging,threading

@contextmanager
def optuna_messages(verbosity):
    if verbosity:
        yield;return
    thread=threading.get_ident()
    class LocalInfoFilter(logging.Filter):
        def filter(self,record):
            from_optuna = record.name == 'optuna' or record.name.startswith('optuna.')
            return not (from_optuna and record.thread == thread and record.levelno < logging.WARNING)
    filt=LocalInfoFilter();root=logging.getLogger('optuna');loggers=[root]+[v for name,v in list(logging.Logger.manager.loggerDict.items()) if name.startswith('optuna.') and isinstance(v,logging.Logger)];handlers=set()
    for logger in loggers:
        current=logger
        while current is not None:
            handlers.update(current.handlers)
            if not current.propagate:break
            current=current.parent
    for handler in handlers:handler.addFilter(filt)
    try:yield
    finally:
        for handler in handlers:handler.removeFilter(filt)
