"""The worker pool grows with the job, and every worker gets work."""

import pytest

from dance_face_indexer.config import IndexingSettings, Settings
from dance_face_indexer.indexing import plan_workers

SETTINGS = Settings(indexing=IndexingSettings(max_auto_workers=8, photos_per_worker=1000, commit_batch=500))


@pytest.mark.parametrize("total", [1, 50, 1000])
def test_small_job_gets_one_worker(total):
    assert plan_workers(total, None, SETTINGS)[0] == 1


def test_auto_adds_a_worker_per_thousand_photos_up_to_the_cap():
    assert plan_workers(2500, None, SETTINGS) == (3, 500)
    assert plan_workers(50_000, None, SETTINGS) == (8, 500)


@pytest.mark.parametrize("total", [101, 330, 799, 1234, 3999])
def test_batches_shrink_so_no_worker_is_idle(total):
    workers, batch_size = plan_workers(total, None, SETTINGS)
    assert -(-total // batch_size) >= workers


def test_requested_workers_are_used_but_never_more_than_photos():
    assert plan_workers(10_000, 3, SETTINGS)[0] == 3
    assert plan_workers(2, 8, SETTINGS)[0] == 2
