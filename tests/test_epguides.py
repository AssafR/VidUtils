"""Test episode guide parsing and cache reuse without network access."""

import pytest

import vidutils.episode.epguides as epguides


PAGE = """<table>
<tr><td class='epinfo right'>1.</td><td class='epinfo left pad'>1-1&nbsp;</td>
<td class='epinfo right pad'>03 Mar 02</td><td class='eptitle left'><a href='/x'>First &amp; Last</a></td></tr>
<tr><td class='epinfo right'>2.</td><td class='epinfo left pad'>2-1&nbsp;</td>
<td class='epinfo right pad'>04 Mar 03</td><td class='eptitle left'><a href='/y'>Second Wind</a></td></tr>
</table>"""


def test_cache_reused_across_seasons_and_refreshed(tmp_path, monkeypatch):
    downloads = []

    def download(url):
        downloads.append(url)
        return PAGE.encode()

    monkeypatch.setattr(epguides, "download_page", download)
    first = epguides.load_epguides("Example", 1, cache_dir=tmp_path)
    assert first["episodes"] == [{"id": "S01E01", "title": "First & Last"}]
    assert not first["cache_hit"]
    second = epguides.load_epguides("https://www.epguides.com/Example/", 2, cache_dir=tmp_path)
    assert second["episodes"] == [{"id": "S02E01", "title": "Second Wind"}]
    assert second["cache_hit"]
    assert len(downloads) == 1
    assert not epguides.load_epguides("Example", cache_dir=tmp_path, refresh=True)["cache_hit"]
    assert len(downloads) == 2
    assert (tmp_path / "Example.html").read_bytes() == PAGE.encode()
    with pytest.raises(ValueError, match="No season 3"):
        epguides.load_epguides("Example", 3, cache_dir=tmp_path)


def test_failed_refresh_preserves_previous_page(tmp_path, monkeypatch):
    monkeypatch.setattr(epguides, "download_page", lambda _: PAGE.encode())
    epguides.load_epguides("Example", cache_dir=tmp_path)
    monkeypatch.setattr(epguides, "download_page", lambda _: b"<html>Not found</html>")
    with pytest.raises(ValueError, match="No regular episode rows"):
        epguides.load_epguides("Example", cache_dir=tmp_path, refresh=True)
    assert (tmp_path / "Example.html").read_bytes() == PAGE.encode()


def test_legacy_guide_and_url_validation():
    html = "<pre> 1.  1-1   03 Mar 02   First &amp; Last\n 2.  1-2   123   04 Mar 02   Second Wind</pre>"
    assert epguides.parse_episodes(html) == [{"id": "S01E01", "title": "First & Last"},
                                            {"id": "S01E02", "title": "Second Wind"}]
    with pytest.raises(ValueError, match="Expected an epguides show URL"):
        epguides.show_url("https://example.com/Example/")
