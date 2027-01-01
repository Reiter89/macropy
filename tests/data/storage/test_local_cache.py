"""Tests for LocalCache (save / load / exists / delete / list)."""

import pandas as pd
import pytest

from macropy.data import LocalCache, PanelBuilder
from tests.economic._economic_helpers import make_tidy_df


@pytest.fixture
def cache(tmp_path):
    return LocalCache(cache_dir=tmp_path)


@pytest.fixture
def sample_panel():
    return PanelBuilder().build(make_tidy_df())


class TestLocalCacheSaveLoad:
    def test_save_creates_file(self, cache, sample_panel, tmp_path):
        cache.save(sample_panel, "test_panel")
        files = list(tmp_path.iterdir())
        assert len(files) == 1
        assert files[0].suffix == ".parquet"

    def test_load_returns_same_data(self, cache, sample_panel):
        cache.save(sample_panel, "test_panel")
        loaded = cache.load("test_panel")
        assert isinstance(loaded, pd.DataFrame)
        pd.testing.assert_frame_equal(loaded, sample_panel)

    def test_load_missing_raises(self, cache):
        with pytest.raises(FileNotFoundError):
            cache.load("nonexistent")

    def test_save_overwrite_default(self, cache, sample_panel):
        cache.save(sample_panel, "dupe")
        # Default overwrite=True â€” should not raise.
        cache.save(sample_panel, "dupe")

    def test_save_no_overwrite_raises(self, cache, sample_panel):
        cache.save(sample_panel, "nodupe")
        with pytest.raises(FileExistsError):
            cache.save(sample_panel, "nodupe", overwrite=False)


class TestLocalCacheMetadata:
    def test_exists_true_after_save(self, cache, sample_panel):
        assert not cache.exists("mypanel")
        cache.save(sample_panel, "mypanel")
        assert cache.exists("mypanel")

    def test_metadata_keys(self, cache, sample_panel):
        cache.save(sample_panel, "mymeta")
        meta = cache.metadata("mymeta")
        assert "path" in meta
        assert "size_mb" in meta
        assert "modified" in meta

    def test_metadata_missing_raises(self, cache):
        with pytest.raises(FileNotFoundError):
            cache.metadata("nothing")


class TestLocalCacheListDelete:
    def test_list_empty(self, cache):
        assert cache.list() == []

    def test_list_shows_saved(self, cache, sample_panel):
        cache.save(sample_panel, "alpha")
        cache.save(sample_panel, "beta")
        names = cache.list()
        assert "alpha" in names
        assert "beta" in names

    def test_delete_removes_file(self, cache, sample_panel):
        cache.save(sample_panel, "todelete")
        cache.delete("todelete")
        assert not cache.exists("todelete")

    def test_delete_missing_raises(self, cache):
        with pytest.raises(FileNotFoundError):
            cache.delete("ghost")
