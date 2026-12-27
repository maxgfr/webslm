//! Downloads of the images and videos that `webslm serve` requests name by
//! URL (`image_url` / `video_url` parts with `http(s):` URLs).
//!
//! A server that fetches URLs chosen by its clients can be turned against
//! the network it runs in (server-side request forgery). Media fetches
//! therefore only connect to public addresses: the host is resolved once,
//! addresses that are loopback, private, link-local (cloud metadata
//! services included), unspecified, CGNAT or otherwise reserved are
//! dropped, and the connection goes to one of the addresses that remain.
//! Redirects go through the same resolver, so every hop is checked; no
//! proxy is used, since a proxy would resolve the host itself.

use std::fmt;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::time::Duration;

use ureq::config::Config;
use ureq::http::Uri;
use ureq::unversioned::resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{DefaultConnector, NextTimeout};

use crate::{HubError, Result};

/// Redirect hops followed by a media download (each one checked).
const MAX_MEDIA_REDIRECTS: u32 = 5;

/// Requests `url` (`http:` or `https:`) from a public address only (see the
/// module documentation) and returns the body to read. No token is sent.
/// The whole download, reading the body included, ends in an error after
/// `time_limit`. Fails in offline mode.
pub fn open_public_url(url: &str, time_limit: Duration) -> Result<impl io::Read + Send + 'static> {
    if crate::offline_mode() {
        return Err(HubError::Offline(url.to_owned()));
    }
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(HubError::Network {
            url: url.to_owned(),
            reason: "only http and https URLs are fetched".to_owned(),
        });
    }
    open_with(PublicResolver, url, time_limit)
}

fn open_with(
    resolver: impl Resolver,
    url: &str,
    time_limit: Duration,
) -> Result<impl io::Read + Send + 'static> {
    let config = ureq::Agent::config_builder()
        .max_redirects(MAX_MEDIA_REDIRECTS)
        .proxy(None)
        .http_status_as_error(false)
        .user_agent(format!("webslm/{}", env!("CARGO_PKG_VERSION")))
        .timeout_global(Some(time_limit))
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build();
    let agent = ureq::Agent::with_parts(config, DefaultConnector::default(), resolver);
    let response = agent.get(url).call().map_err(|e| HubError::Network {
        url: url.to_owned(),
        reason: e.to_string(),
    })?;
    if !response.status().is_success() {
        return Err(HubError::Http {
            url: url.to_owned(),
            status: response.status().as_u16(),
            message: None,
        });
    }
    Ok(response.into_body().into_reader())
}

/// Resolves like ureq's default resolver, then keeps the public addresses
/// only.
struct PublicResolver;

impl fmt::Debug for PublicResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PublicResolver")
    }
}

impl Resolver for PublicResolver {
    fn resolve(
        &self,
        uri: &Uri,
        config: &Config,
        timeout: NextTimeout,
    ) -> std::result::Result<ResolvedSocketAddrs, ureq::Error> {
        let resolved = DefaultResolver::default().resolve(uri, config, timeout)?;
        let mut kept = self.empty();
        for addr in resolved.iter().filter(|a| is_public_address(a.ip())) {
            kept.push(*addr);
        }
        if kept.is_empty() {
            return Err(ureq::Error::Io(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "{} resolves only to non-public addresses, which media URLs may not reach",
                    uri.host().unwrap_or("the host")
                ),
            )));
        }
        Ok(kept)
    }
}

/// Whether a media download may connect to `ip`: not loopback, private
/// (RFC 1918, fc00::/7), link-local (169.254.0.0/16, fe80::/10),
/// unspecified, CGNAT (100.64.0.0/10), multicast, broadcast, documentation,
/// benchmarking or reserved. IPv6 addresses that embed an IPv4 address
/// (mapped, NAT64, 6to4) are judged by it; Teredo tunnels are refused.
pub fn is_public_address(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_v4(v4),
        IpAddr::V6(v6) => is_public_v6(v6),
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    !(ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_multicast()
        || ip.is_documentation()
        // 0.0.0.0/8: "this network".
        || a == 0
        // 100.64.0.0/10: carrier-grade NAT.
        || (a == 100 && (64..128).contains(&b))
        // 192.0.0.0/24: IETF protocol assignments.
        || (a == 192 && b == 0 && c == 0)
        // 198.18.0.0/15: benchmarking.
        || (a == 198 && (b == 18 || b == 19))
        // 240.0.0.0/4: reserved.
        || a >= 240)
}

fn is_public_v6(ip: Ipv6Addr) -> bool {
    let s = ip.segments();
    let embedded = |hi: u16, lo: u16| Ipv4Addr::from((u32::from(hi) << 16) | u32::from(lo));
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_v4(v4);
    }
    // 64:ff9b::/96: NAT64.
    if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
        return is_public_v4(embedded(s[6], s[7]));
    }
    // 2002::/16: 6to4, the IPv4 address in the next 32 bits.
    if s[0] == 0x2002 {
        return is_public_v4(embedded(s[1], s[2]));
    }
    !(ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_multicast()
        // ::/96: IPv4-compatible (deprecated) and other reserved forms.
        || s[..6] == [0; 6]
        // fc00::/7: unique local.
        || (s[0] & 0xfe00) == 0xfc00
        // fe80::/10: link-local; fec0::/10: site-local (deprecated).
        || (s[0] & 0xffc0) == 0xfe80
        || (s[0] & 0xffc0) == 0xfec0
        // 2001:db8::/32: documentation; 2001::/32: Teredo.
        || (s[0] == 0x2001 && (s[1] == 0x0db8 || s[1] == 0))
        // 100::/64: discard-only.
        || s[..4] == [0x100, 0, 0, 0])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn public(text: &str) -> bool {
        is_public_address(text.parse().unwrap())
    }

    #[test]
    fn refuses_internal_addresses() {
        for text in [
            "127.0.0.1",
            "127.1.2.3",
            "10.0.0.1",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.1.1",
            "169.254.169.254",
            "0.0.0.0",
            "0.1.2.3",
            "100.64.0.1",
            "100.127.255.255",
            "255.255.255.255",
            "224.0.0.1",
            "192.0.2.1",
            "198.18.0.1",
            "240.0.0.1",
            "::",
            "::1",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "fec0::1",
            "ff02::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:10.1.2.3",
            "64:ff9b::a00:1",
            "2002:c0a8:101::1",
            "2001:db8::1",
            "2001::1",
            "::127.0.0.1",
        ] {
            assert!(!public(text), "{text} must be refused");
        }
    }

    #[test]
    fn allows_public_addresses() {
        for text in [
            "1.1.1.1",
            "8.8.8.8",
            "93.184.216.34",
            "100.63.255.255",
            "100.128.0.1",
            "172.32.0.1",
            "2606:4700:4700::1111",
            "2a00:1450:4007:80c::200e",
            "::ffff:8.8.8.8",
            "64:ff9b::808:808",
            "2002:808:808::1",
        ] {
            assert!(public(text), "{text} must be allowed");
        }
    }

    /// Each byte comes well within the limit of one read.
    #[test]
    fn a_trickling_download_ends() {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/a.png", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let mut socket = listener.accept().unwrap().0;
            let _ = socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n");
            for _ in 0..200 {
                if socket.write_all(b"a").is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let started = std::time::Instant::now();
        let limit = Duration::from_millis(500);
        let mut body = open_with(DefaultResolver::default(), &url, limit).unwrap();
        let error = body.read_to_end(&mut Vec::new()).unwrap_err();
        assert!(error.to_string().contains("timeout"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(5));
        drop(body);
        server.join().unwrap();
    }

    #[test]
    fn internal_hosts_are_not_fetched() {
        // Resolution happens before any connection: these fail at once.
        for url in [
            "http://127.0.0.1:9/image.png",
            "http://[::1]:9/image.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://localhost:9/image.png",
        ] {
            let error = open_public_url(url, Duration::from_secs(20))
                .err()
                .expect("refused")
                .to_string();
            assert!(error.contains("non-public"), "{url}: {error}");
        }
    }
}
