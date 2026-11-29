"""Explicit filesystem observer for owned controllers; other checks never sampled.

No private callback is inferred to be safe to throttle. Only this explicit type
coalesces filesystem STOP reads; budget checks still run on every invocation.
"""
from pathlib import Path
import math,time
class FileStopObserver:
    def __init__(self,path,*,check_budget=None,poll_seconds=.025,clock=time.monotonic):
        if type(poll_seconds) not in (int,float) or not math.isfinite(poll_seconds) or not 0<poll_seconds<=.025:raise ValueError('Finite STOP polling interval in(0,25ms]')
        if check_budget is not None and not callable(check_budget):raise TypeError('Callable budget check required')
        self.path=Path(path);self.check_budget=check_budget;self.poll_seconds=poll_seconds;self.clock=clock
        self.last=-math.inf;self.calls=0;self.reads=0;self.boundaries=0;self._stopped=False
    def _check(self,force):
        self.calls+=1
        if self.check_budget:self.check_budget()
        if self._stopped:raise InterruptedError('Owned STOP is permanent for this observer')
        now=self.clock()
        if force or now-self.last>=self.poll_seconds:
            self._stopped=self.path.exists();self.last=now;self.reads+=1
        if self._stopped:raise InterruptedError('Owned filesystem STOP')
    def __call__(self):self._check(False)
    def physical_boundary(self):self.boundaries+=1;self._check(True)
    def statistics(self):return dict(callbacks=self.calls,filesystem_reads=self.reads,physical_boundaries=self.boundaries,poll_seconds=self.poll_seconds)
