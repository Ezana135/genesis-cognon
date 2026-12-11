"""Explicit, bounded public-source reading. Retrieved text is evidence, never code.

The default remains fixture-only. Network reads require allow_network=True;
this module neither schedules work nor searches/crawls other pages. DNS answers
are checked as a set and a checked address is used directly for the connection.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import queue
import re
import socket
import ssl
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .resources import MAX_WEB_RESPONSE_BYTES, ResourceSupervisor
from .sensory import content_hash

FIXTURES = Path(__file__).resolve().parents[1] / "data" / "research_fixtures"
MAX_REDIRECTS = 3
MAX_URL_LENGTH = 4096
READ_CHUNK = 64 * 1024
_DNS_SLOTS = threading.BoundedSemaphore(2)


@dataclass
class SourceRecord:
    url: str
    title: str
    retrieval_date: str
    publication_date: str | None
    author: str | None
    content_hash: str
    extracted_text: str
    relevant_passage: str
    license_note: str
    claim_type: str


@dataclass(frozen=True)
class _Target:
    url: str
    scheme: str
    host: str
    port: int
    authority: str
    path: str


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("source retrieval deadline exceeded")
    return remaining


def _public_address(value: str) -> bool:
    address = ipaddress.ip_address(value)
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_global and not (
        address.is_multicast or address.is_loopback or address.is_link_local
        or address.is_reserved or address.is_unspecified
    )


def _target(url: str) -> _Target:
    if not isinstance(url, str) or not url or len(url) > MAX_URL_LENGTH:
        raise ValueError("provide one public URL of at most 4096 characters")
    if re.search(r"[\x00-\x20\x7f\\]", url):
        raise PermissionError("URL whitespace, control characters and backslashes are blocked")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise PermissionError("only http/https source URLs are supported")
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise PermissionError("credential-bearing URLs are blocked")
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host or "%" in host:
        raise PermissionError("a public hostname or address is required")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        host = host.encode("idna").decode("ascii")
        if len(host) > 253 or not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", x) for x in host.split(".")):
            raise PermissionError("invalid public hostname")
        if "." not in host or host.endswith((".localhost", ".local", ".internal", ".home.arpa", ".invalid")):
            raise PermissionError("local and internal names are blocked")
    else:
        if not _public_address(host):
            raise PermissionError("non-public addresses are blocked")
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    if not 1 <= port <= 65535:
        raise ValueError("invalid source URL port")
    authority = f"[{host}]" if ":" in host else host
    if port != (443 if parsed.scheme == "https" else 80):
        authority += f":{port}"
    path = urllib.parse.quote(parsed.path or "/", safe="/%:@!$&'()*+,;=-._~")
    query = urllib.parse.quote(parsed.query, safe="=&?/%:@!$'()*+,;~-._")
    return _Target(urllib.parse.urlunsplit((parsed.scheme, authority, path, query, "")),
                   parsed.scheme, host, port, authority, path + ("?" + query if query else ""))


def _resolve(target: _Target, deadline: float) -> list[tuple[int, tuple]]:
    """Bound DNS waiting; at most two outstanding OS resolutions can exist.

    An OS resolver cannot be cancelled portably. Its daemon thread may finish
    later, but has no socket access and cannot cause a fetch after the deadline.
    """
    try:
        address = ipaddress.ip_address(target.host)
    except ValueError:
        address = None
    if address is not None:
        return [(socket.AF_INET6, (target.host, target.port, 0, 0))] if address.version == 6 else [(socket.AF_INET, (target.host, target.port))]
    if not _DNS_SLOTS.acquire(blocking=False):
        raise TimeoutError("DNS resolver busy; no request was sent")
    result: queue.Queue = queue.Queue(maxsize=1)

    def lookup() -> None:
        try:
            result.put((True, socket.getaddrinfo(target.host, target.port, type=socket.SOCK_STREAM)))
        except Exception as exc:
            result.put((False, exc))
        finally:
            _DNS_SLOTS.release()

    threading.Thread(target=lookup, name="genesis-public-dns", daemon=True).start()
    try:
        okay, answer = result.get(timeout=_remaining(deadline))
    except queue.Empty as exc:
        raise TimeoutError("DNS resolution exceeded retrieval deadline") from exc
    _remaining(deadline)
    if not okay:
        raise OSError("public hostname could not be resolved") from answer
    addresses = []
    for family, kind, protocol, _, sockaddr in answer:
        if family not in (socket.AF_INET, socket.AF_INET6) or not _public_address(sockaddr[0]):
            raise PermissionError("DNS returned a non-public address; source blocked")
        item = (family, sockaddr)
        if item not in addresses:
            addresses.append(item)
    if not addresses:
        raise OSError("public hostname has no usable addresses")
    return addresses


class _PinnedConnection(http.client.HTTPConnection):
    """Direct checked-IP transport: original hostname is used for Host and TLS."""

    def __init__(self, target: _Target, address: tuple[int, tuple], deadline: float):
        super().__init__(target.host, target.port, timeout=_remaining(deadline))
        self.target, self.address, self.deadline = target, address, deadline
        self.aborted = False
        self._transport = None

    def connect(self) -> None:
        family, sockaddr = self.address
        self.sock = socket.socket(family, socket.SOCK_STREAM)
        self._transport = self.sock
        self.sock.settimeout(_remaining(self.deadline))
        self.sock.connect(sockaddr)
        if self.target.scheme == "https":
            self.sock.settimeout(_remaining(self.deadline))
            self.sock = ssl.create_default_context().wrap_socket(
                self.sock, server_hostname=self.target.host, do_handshake_on_connect=False)
            self._transport = self.sock
            self.sock.do_handshake()
        _remaining(self.deadline)
        if self.aborted:
            self.close()
            raise TimeoutError("source retrieval deadline exceeded")

    def abort(self) -> None:
        self.aborted = True
        # HTTPConnection can relinquish its socket to a close-delimited response;
        # keep a reference so the total-deadline watchdog still interrupts reads.
        sock = self._transport
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.close()


class _VisibleHTML(HTMLParser):
    """Extract text only; scripts, styles and non-visible head content are omitted."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.paragraphs: list[str] = []
        self._pbuf: list[str] = []
        self.title_parts: list[str] = []
        self.hidden: list[str] = []
        self.in_title = False
        self.in_p = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        attrs_d = {k.lower(): (v or "") for k, v in attrs}
        role = attrs_d.get("role", "").lower()
        chrome = (
            tag in ("head", "script", "style", "noscript", "template", "nav", "footer")
            or role in ("navigation", "banner", "contentinfo", "search")
        )
        if chrome:
            self.hidden.append(tag)
        if tag == "p" and not self.hidden:
            self.in_p = True
            self._pbuf = []
        if tag in ("br", "li", "h1", "h2", "h3", "section", "tr", "article") and not self.hidden:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag == "p":
            self.in_p = False
            para = re.sub(r"\s+", " ", "".join(self._pbuf)).strip()
            if len(para) >= 60:
                self.paragraphs.append(para)
            self._pbuf = []
        if tag in self.hidden:
            index = len(self.hidden) - 1 - self.hidden[::-1].index(tag)
            del self.hidden[index:]
        if tag in ("p", "li", "h1", "h2", "h3", "section", "tr", "article") and not self.hidden:
            self.parts.append(" ")

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)
        elif not self.hidden:
            self.parts.append(data)
            if self.in_p:
                self._pbuf.append(data)

    def result(self) -> tuple[str, str]:
        title = re.sub(r"\s+", " ", " ".join(self.title_parts)).strip()[:300]
        # Prefer real paragraphs over chrome soup.
        if self.paragraphs:
            text = " ".join(self.paragraphs[:8])
        else:
            text = re.sub(r"\s+", " ", "".join(self.parts)).strip()
            for junk in (
                "Jump to content", "Main menu", "move to sidebar", "Personal tools",
                "Create account", "Log in", "Donate", "Contents hide", "Navigation",
            ):
                text = text.replace(junk, " ")
            text = re.sub(r"\s+", " ", text).strip()
        return title, text


@dataclass
class ResearchBroker:
    supervisor: ResourceSupervisor
    allow_network: bool = False
    sources: list[SourceRecord] = field(default_factory=list)

    def _validate_url(self, url: str) -> None:
        _target(url)

    def _fixture(self, query: str) -> dict[str, Any] | None:
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", query.lower())[:80]
        fixture = FIXTURES / f"{safe}.json"
        if not fixture.is_file():
            return None
        if fixture.stat().st_size > MAX_WEB_RESPONSE_BYTES:
            raise ValueError("fixture exceeds source size limit")
        raw = fixture.read_bytes()
        self.supervisor.guard_allocation(len(raw), label="fixture")
        data = json.loads(raw.decode("utf-8"))
        text = str(data.get("text") or "")
        record = SourceRecord(str(data.get("url") or f"fixture://{safe}"),
            str(data.get("title") or safe), str(data.get("retrieval_date") or "local"),
            data.get("publication_date"), data.get("author"), content_hash(raw), text,
            str(data.get("passage") or text[:400]), str(data.get("license") or "fixture"),
            "source_reported_claim")
        self.sources.append(record)
        return {"status": "ok", "mode": "fixture", "record": record.__dict__,
                "note": "Local fixture, not a live network read. Source claims are unverified."}

    def _public(self, url: str) -> dict[str, Any]:
        deadline = time.monotonic() + min(10.0, float(self.supervisor.max_action_s))
        current = url
        for redirect_count in range(MAX_REDIRECTS + 1):
            _remaining(deadline)
            if not self.supervisor.check(label="research"):
                raise RuntimeError(str(self.supervisor.stop_reason))
            remaining_bytes = self.supervisor.network_budget - self.supervisor.network_bytes
            if remaining_bytes <= 0:
                raise PermissionError("network byte budget is exhausted")
            target = _target(current)
            addresses = _resolve(target, deadline)
            # One attempt, no retries, no environment proxies or second DNS lookup.
            connection = _PinnedConnection(target, addresses[0], deadline)
            watchdog = threading.Timer(_remaining(deadline), connection.abort)
            watchdog.daemon = True
            watchdog.start()
            try:
                connection.request("GET", target.path, headers={
                    "Host": target.authority, "User-Agent": "Genesis-SourceReader/1.0",
                    "Accept": "text/html, text/plain, application/json",
                    "Accept-Encoding": "identity", "Connection": "close"})
                response = connection.getresponse()
                _remaining(deadline)
                if response.status in (301, 302, 303, 307, 308):
                    if redirect_count >= MAX_REDIRECTS:
                        raise PermissionError("source exceeded the three-redirect limit")
                    location = response.getheader("Location")
                    if not location:
                        raise ValueError("source redirect has no destination")
                    current = urllib.parse.urljoin(target.url, location)
                    continue
                if response.status != 200:
                    raise ValueError(f"source returned HTTP {response.status}")
                media_type = (response.getheader("Content-Type") or "").split(";", 1)[0].strip().lower()
                if media_type not in ("text/plain", "text/html", "application/json"):
                    raise PermissionError("source must be HTML, plain text or JSON")
                if (response.getheader("Content-Encoding") or "identity").lower().strip() not in ("", "identity"):
                    raise PermissionError("compressed sources are not accepted")
                limit = min(MAX_WEB_RESPONSE_BYTES, remaining_bytes)
                declared = response.getheader("Content-Length")
                if declared is not None and (not declared.isdecimal() or int(declared) > limit):
                    raise PermissionError("source exceeds the response or network byte limit")
                parts, used = [], 0
                while True:
                    _remaining(deadline)
                    if used >= limit:
                        if response.length == 0:
                            break
                        raise PermissionError("source reached the response or network byte limit")
                    chunk = response.read1(min(READ_CHUNK, limit - used))
                    _remaining(deadline)
                    if not chunk:
                        break
                    used += len(chunk)
                    self.supervisor.record_network(len(chunk))
                    self.supervisor.guard_allocation(used, label="source_read")
                    parts.append(chunk)
                raw = b"".join(parts)
                if declared is not None and len(raw) != int(declared):
                    raise ValueError("source body was incomplete")
                charset = response.headers.get_content_charset() or "utf-8"
                try:
                    decoded = raw.decode(charset, errors="replace")
                except LookupError:
                    decoded = raw.decode("utf-8", errors="replace")
                title = target.host
                if media_type == "text/html":
                    parser = _VisibleHTML()
                    for offset in range(0, len(decoded), READ_CHUNK):
                        _remaining(deadline)
                        parser.feed(decoded[offset:offset + READ_CHUNK])
                    parser.close()
                    extracted_title, text = parser.result()
                    title = extracted_title or title
                else:
                    text = decoded.strip()
                _remaining(deadline)
                if not text:
                    raise ValueError("source contained no readable text")
                record = SourceRecord(target.url, title, datetime.now(timezone.utc).isoformat(),
                    None, None, content_hash(raw), text, text[:2000],
                    "Source rights retained; retrieval does not grant republication rights.",
                    "source_reported_claim")
                self.sources.append(record)
                return {"status": "ok", "mode": "public_url", "record": record.__dict__,
                        "bytes_read": used, "redirects": redirect_count,
                        "note": "Source-reported text; not independently verified. No page scripts were run."}
            finally:
                watchdog.cancel()
                connection.close()
        raise PermissionError("source redirect limit exceeded")

    def retrieve(self, query_or_url: str) -> dict[str, Any]:
        if not self.supervisor.check(label="research"):
            return {"status": "stopped", "reason": self.supervisor.stop_reason}
        if not isinstance(query_or_url, str) or not query_or_url.strip() or len(query_or_url) > MAX_URL_LENGTH:
            return {"status": "error", "reason": "provide a public URL or a known fixture query, at most 4096 characters"}
        query_or_url = query_or_url.strip()
        try:
            fixture = self._fixture(query_or_url)
            if fixture is not None:
                return fixture
            if not urllib.parse.urlsplit(query_or_url).scheme:
                return {"status": "not_found", "query": query_or_url,
                        "hint": "Provide one public http(s) source URL; general web search is not configured."}
            self._validate_url(query_or_url)
            if not self.allow_network:
                return {"status": "blocked", "reason": "public network reading is disabled for this request"}
            return self._public(query_or_url)
        except PermissionError as exc:
            return {"status": "blocked", "mode": "public_url", "reason": str(exc)}
        except (ValueError, OSError, TimeoutError, http.client.HTTPException, RuntimeError, MemoryError) as exc:
            return {"status": "error", "mode": "public_url", "reason": str(exc)[:300] or type(exc).__name__}
