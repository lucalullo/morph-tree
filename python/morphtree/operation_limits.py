"""Local, typed stage budgets; external stops and allocator failures stay fatal."""
class OperationDeadlineExceeded(TimeoutError):
    """The estimator's own operation deadline expired."""
    def __init__(self,message,*,owner=None):
        super().__init__(message);self.owner=owner
class OperationReservationExceeded(MemoryError):
    """A proposed workspace exceeds the declared local operation allowance."""
    def __init__(self,message,*,owner=None):
        super().__init__(message);self.owner=owner
