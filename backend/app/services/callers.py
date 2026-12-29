"""
services/callers.py — who a request comes from: the visitor's address, and
whom the request counts against.

The limits on sign-ups, requests and free credits are only as good as that
answer. Two ways it used to be wrong:

  - any Authorization header counted as a caller of its own, so a new
    made-up one on every request was never limited;
  - behind more than one proxy (Render's own, with Cloudflare in front) the
    nearest proxy's address was taken for the visitor's, so every visitor
    was one caller, sharing one sign-up limit and one pool of free credits.
"""
from __future__ import annotations

import ipaddress
import logging
import os
from typing import Optional, Union

from app.config import config

logger = logging.getLogger(__name__)

IP = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


def _networks(*ranges: str) -> tuple:
    return tuple(ipaddress.ip_network(r) for r in ranges)


# Addresses that exist only inside a machine, an office or a host's own
# network: a proxy in front of the app, never a visitor from the internet.
_INTERNAL = _networks(
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "127.0.0.0/8",
    "169.254.0.0/16", "::1/128", "fc00::/7", "fe80::/10")

# Cloudflare's servers (https://www.cloudflare.com/ips/), which stand in
# front of Render and of many domains.
_CLOUDFLARE = _networks(
    "173.245.48.0/20", "103.21.244.0/22", "103.22.200.0/22", "103.31.4.0/22",
    "141.101.64.0/18", "108.162.192.0/18", "190.93.240.0/20", "188.114.96.0/20",
    "197.234.240.0/22", "198.41.128.0/17", "162.158.0.0/15", "104.16.0.0/13",
    "104.24.0.0/14", "172.64.0.0/13", "131.0.72.0/22",
    "2400:cb00::/32", "2606:4700::/32", "2803:f800::/32", "2405:b500::/32",
    "2405:8100::/32", "2a06:98c0::/29", "2c0f:f248::/32")


def _within(ip: IP, networks: tuple) -> bool:
    return any(ip in n for n in networks)


def _address(text: str) -> Optional[IP]:
    """The address in a header as proxies write it: bare, with a port, in
    brackets, or IPv4 in IPv6 form. None if there is none."""
    text = text.strip().strip('"')
    if text.startswith("["):
        text = text[1:].split("]", 1)[0]
    elif text.count(":") == 1:
        text = text.split(":", 1)[0]
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return None
    return getattr(ip, "ipv4_mapped", None) or ip


def _on_railway() -> bool:
    return bool(os.environ.get("RAILWAY_PROJECT_ID") or os.environ.get("RAILWAY_ENVIRONMENT_ID"))


def client_ip(request) -> str:
    """The visitor's address.

    Straight from the internet, it is the connecting address, and nothing
    the caller writes changes that. Behind a proxy the connecting address is
    the proxy's, and X-Forwarded-For lists who each proxy was talking to,
    the nearest last; what the caller made up is at its start. So the list
    is read from the end, past the host's own network and one server of
    Cloudflare's. The first address that is neither is the visitor.

    CLIENT_IP_HEADER names the header to use instead, for a host this does
    not fit; the admin screen shows what the app makes of your own address.
    """
    headers = request.headers
    if config.client_ip_header:
        named = _address(headers.get(config.client_ip_header, "").split(",")[0])
        if named is not None:
            return str(named)

    forwarded = [h for h in headers.get("x-forwarded-for", "").split(",") if h.strip()]
    if _on_railway():
        # Railway's edge puts the address it was connected from here,
        # whatever the caller sent under that name.
        real = headers.get("x-real-ip", "").strip()
        if real and forwarded[-1:] != [real]:
            forwarded.append(real)
    # No address at all: a proxy on this machine, over a local socket.
    peer = _address(request.client.host if request.client else "")
    hops = [peer] if peer is not None else []
    for entry in reversed(forwarded):
        ip = _address(entry)
        if ip is None:
            break              # not written by a proxy that says who it saw
        hops.append(ip)

    cloudflare = None
    for ip in hops:
        if _within(ip, _INTERNAL):
            continue
        if cloudflare is None and _within(ip, _CLOUDFLARE):
            cloudflare = ip
            told = _address(headers.get("cf-connecting-ip", ""))
            if told is not None and not _within(told, _INTERNAL):
                return str(told)
            continue
        return str(ip)
    if cloudflare is not None:
        return str(cloudflare)
    # Everybody is on the inside (an office server): the nearest proxy's word.
    nearest = hops[1:2] or hops[:1]
    return str(nearest[0]) if nearest else (request.client.host if request.client else "unknown")


def proxy_problem(ip: str) -> str:
    """What is wrong when `client_ip` gives this for a visitor from the
    internet: the address is a proxy's, so all of them count as one."""
    addr = _address(ip)
    if addr is not None and _within(addr, _CLOUDFLARE):
        return ("This is one of Cloudflare's servers, not you: visitors are counted together. "
                "Set CLIENT_IP_HEADER=CF-Connecting-IP.")
    if addr is None or _within(addr, _INTERNAL):
        return ("This is an address inside a network. If you are not on the same network as the "
                "server, it is a proxy's and every visitor is counted as one: set "
                "CLIENT_IP_HEADER to the header your host puts the visitor's address in.")
    return ""


def network_of(ip: str) -> str:
    """The network an address belongs to: its /24 (IPv4) or /64 (IPv6).
    A home or office gets new addresses within these, not outside them."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    prefix = 24 if addr.version == 4 else 64
    return str(ipaddress.ip_network(f"{addr}/{prefix}", strict=False))


def address_key(request) -> str:
    """The visitor as limits count them: an IPv4 address, or an IPv6 /64,
    since one connection is given that many and can use a new one each time."""
    ip = client_ip(request)
    return "ip:" + (network_of(ip) if ":" in ip else ip)


def caller_key(request) -> str:
    """Whom a request counts against: the account its token or connector key
    proves, else the visitor's address."""
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if token:
        try:
            who = _proven(token, request.scope["path"])
        except Exception:
            # The shared database is away: count by address until it is back.
            logger.warning("a token could not be checked for the request rate", exc_info=True)
            who = ""
        if who:
            return who
    return address_key(request)


def _proven(token: str, path: str) -> str:
    from app.services.auth import check_admin_key
    from app.services.tokens import verify_token_claims
    claims = verify_token_claims(token)
    if claims:
        return "u:" + claims["u"]
    if check_admin_key(token):
        return "admin"
    if path.startswith("/mcp"):
        from app.services.user_store import user_store
        user = user_store.user_for_connector_key(token)
        if user is not None:
            return "u:" + user.username
    return ""
