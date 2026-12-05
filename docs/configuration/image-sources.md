# Image sources

A request names an image as a `data:` URL, `http(s)` URL, `file:` URL or path. What the server reads depends on whether
the request is from this machine. A [document](documents.md) named by URL or path follows the same rules.

| Source | From this machine | From anywhere else |
|---|---|---|
| `data:` URL | yes | yes |
| `http(s)` URL | yes, any host | only a host named with `--image-url-host` |
| path or `file:` URL | yes, any file the server's user can read | only under a directory named with `--image-dir` |

Limits for every source: 32 MiB and 64 megapixels per image, 60 s per read, regular files only, 1 GiB of image bytes
per request. Videos follow the same rules, with 1 GiB per video and per request.

**This machine** means a loopback peer with no forwarding header, one loopback `Host`, and no `Origin` or
`Sec-Fetch-Site` other than `none` (any web page counts as remote, including the server's own page).
`--image-remote-only` makes every request remote.

- `--image-url-host HOST[:PORT]`: exactly that host; without a port, 80 and 443. A name must resolve only to public
  addresses. An IP address is taken as written, so a machine on your own network can be named by its address and port.
- `--image-dir DIR`: the resolved path must stay under `DIR`, after symlinks and `..`.

**Forwarders:** a reverse proxy that adds no forwarding header (an nginx without `proxy_set_header X-Forwarded-For`,
`ssh -L`, `socat`, LiteLLM and similar) makes other people's requests look local. Set `--image-remote-only` there.
Caddy, Apache, Traefik and `tailscale serve` add forwarding headers.

**Shared machines:** local requests read files as the server's user. Set `--api-key` there.

**Forwarded ports:** a client that reaches the server through a published or forwarded port (a virtual machine, a
container) looks remote. Use `data:` URLs, or the two flags.
