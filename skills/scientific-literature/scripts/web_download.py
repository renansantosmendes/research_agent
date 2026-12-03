"""Download bytes over HTTPS with a size limit, for the skill's scripts."""

import ssl
import urllib.request

import certifi

USER_AGENT = "research-agent/0.1"
REQUEST_TIMEOUT_SECONDS = 25


def download_https(
    url: str,
    max_bytes: int,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
) -> bytes:
    """Download a file over HTTPS, refusing files larger than max_bytes.

    Parameters
    ----------
    url : str
        An HTTPS URL.
    max_bytes : int
        Largest file accepted, in bytes.
    timeout : float
        Seconds to wait for the server before giving up.

    Returns
    -------
    bytes
        The file content.

    Raises
    ------
    ValueError
        If the URL does not use HTTPS, or the file is larger than max_bytes.
    OSError
        If the network request fails or times out.
    """
    if not url.startswith("https://"):
        raise ValueError("only HTTPS URLs are allowed")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        content = response.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError(f"the file is larger than {max_bytes // (1024 * 1024)} MB")
    return content
