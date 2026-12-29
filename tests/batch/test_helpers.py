import multiprocessing as mp
from traitly.batch.helpers import _validate_num_workers

def test_validate_num_workers_zero():
    cores, msg = _validate_num_workers(0)
    assert cores == 1
    assert "must be at least 1" in msg

def test_validate_num_workers_exceeds_max():
    max_cores = mp.cpu_count()
    cores, msg = _validate_num_workers(max_cores + 1)
    assert cores == max_cores
    assert "exceeds system cores" in msg

def test_validate_num_workers_valid():
    cores, msg = _validate_num_workers(2)
    assert cores == 2
    assert msg is None
