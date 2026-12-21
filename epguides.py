"""Download and cache an epguides.com episode list for the Episode Finder."""

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


CACHE_DIR = Path(__file__).resolve().parent / "data" / "epguides-cache"
EPISODE_NUMBER = re.compile(r"(\d+)\s*-\s*(\d+)")


def show_url(source):
    """Accept a show directory name or its epguides URL."""
    if "://" not in source:
        source = f"https://epguides.com/{source.strip('/')}/"
    parts = urlsplit(source)
    if (parts.scheme not in ("http", "https") or parts.netloc.lower() not in ("epguides.com", "www.epguides.com")
            or not re.fullmatch(r"/[A-Za-z0-9_-]+/?", parts.path) or parts.query or parts.fragment):
        raise ValueError("Expected an epguides show URL, e.g. https://epguides.com/Jeremiah/")
    return f"https://epguides.com/{parts.path.strip('/')}/"


class EpisodeTable(HTMLParser):
    """Extract regular episode rows from the site's epinfo/eptitle table."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.episodes = []
        self.number = None
        self.cell = None
        self.text = []
        self.pre = False
        self.pre_text = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.number = None
        elif tag == "td":
            classes = dict(attrs).get("class", "").split()
            self.cell = "number" if "epinfo" in classes else "title" if "eptitle" in classes else None
            self.text = []
        elif tag == "pre":
            self.pre = True
        elif tag == "br" and self.pre:
            self.pre_text.append("\n")

    def handle_data(self, data):
        if self.cell:
            self.text.append(data)
        if self.pre:
            self.pre_text.append(data)

    def handle_endtag(self, tag):
        if tag == "td":
            text = " ".join("".join(self.text).split())
            if self.cell == "number":
                match = EPISODE_NUMBER.fullmatch(text)
                if match:
                    self.number = tuple(map(int, match.groups()))
            elif self.cell == "title" and self.number and text:
                self.add_episode(*self.number, text)
            self.cell = None
        elif tag == "pre":
            self.pre = False

    def add_episode(self, season, episode, title):
        if season > 0 and episode > 0:
            self.episodes.append({"id": f"S{season:02d}E{episode:02d}", "title": title})


def parse_episodes(html):
    parser = EpisodeTable()
    parser.feed(html)
    parser.close()
    # Older guides use a fixed-width list in <pre> instead of table cells.
    if not parser.episodes:
        pattern = re.compile(r"^\s*\d+\.\s+(\d+)\s*-\s*(\d+)\s+(?:\S+\s+)?"
                             r"\d{1,2}\s+[A-Za-z]{3}\s+\d{2,4}\s+(.+?)\s*$")
        for line in "".join(parser.pre_text).splitlines():
            match = pattern.fullmatch(line)
            if match:
                season, episode, title = match.groups()
                parser.add_episode(int(season), int(episode), title)
    if not parser.episodes:
        raise ValueError("No regular episode rows found on the epguides page")
    result = {}
    for episode in parser.episodes:
        previous = result.setdefault(episode["id"], episode)
        if previous != episode:
            raise ValueError(f"Conflicting titles for {episode['id']} on epguides")
    return list(result.values())


def download_page(url):
    request = Request(url, headers={"User-Agent": "VidUtils/0.1 episode guide importer"})
    with urlopen(request, timeout=30) as response:
        return response.read()


def load_epguides(source, season=None, *, cache_dir=None, refresh=False):
    """Return source metadata and episode IDs/titles, reusing the whole-show HTML cache."""
    if season is not None and season < 1:
        raise ValueError("Season must be positive")
    url = show_url(source)
    cache_dir = CACHE_DIR if cache_dir is None else Path(cache_dir)
    cache = cache_dir / (urlsplit(url).path.strip("/") + ".html")
    cache_hit = cache.is_file() and not refresh
    raw = cache.read_bytes() if cache_hit else download_page(url)
    try:
        html = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        html = raw.decode("cp1252")
    episodes = parse_episodes(html)
    if not cache_hit:
        # Save the original page (including its credits) only after successful parsing.
        cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
        try:
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    if season is not None:
        episodes = [episode for episode in episodes if episode["id"].startswith(f"S{season:02d}E")]
        if not episodes:
            raise ValueError(f"No season {season} episodes found at {url}")
    return {"source": url, "season": season, "cache_hit": cache_hit,
            "cache_file": str(cache), "episodes": episodes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("show", help="epguides show URL or directory name, e.g. Jeremiah")
    parser.add_argument("--season", type=int)
    parser.add_argument("--refresh", action="store_true", help="Download a fresh copy of the page")
    args = parser.parse_args(argv)
    try:
        result = load_epguides(args.show, args.season, refresh=args.refresh)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{'Cache hit' if result['cache_hit'] else 'Downloaded'}: {result['cache_file']}", file=sys.stderr)
    print(json.dumps(result["episodes"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
