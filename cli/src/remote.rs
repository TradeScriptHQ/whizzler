//! Read-only HTTP/HTTPS upstream store client and `whizzler store serve`.
//!
//! Lets any fresh machine, agent container, or CI microVM pull prebuilt crate
//! units from a shared HTTP store or static CDN (`WHIZZLER_UPSTREAM_STORE=http://...`
//! or `https://...`) with zero extra crate dependencies. Every downloaded blob is
//! SHA-256 verified by [`crate::store::Store`] before it is accepted or cached.

use crate::store::valid_blob_id;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const IO_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_MANIFEST_BYTES: usize = 16 << 20;
const MAX_BLOB_BYTES: usize = 512 << 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteStore {
    kind: RemoteKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum RemoteKind {
    Http { host: String, port: u16, prefix: String },
    Https { base: String },
}

impl RemoteStore {
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim().trim_end_matches('/');
        if let Some(rest) = trimmed.strip_prefix("http://") {
            let (authority, prefix) = match rest.find('/') {
                Some(i) => (&rest[..i], rest[i..].trim_end_matches('/').to_string()),
                None => (rest, String::new()),
            };
            if authority.is_empty() {
                return None;
            }
            let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
                let end = after_bracket.find(']')?;
                let host = &after_bracket[..end];
                let rem = &after_bracket[end + 1..];
                let port = match rem.strip_prefix(':') {
                    Some(p) => p.parse::<u16>().ok()?,
                    None if rem.is_empty() => 80,
                    None => return None,
                };
                (format!("[{host}]"), port)
            } else if let Some((h, p)) = authority.rsplit_once(':') {
                if h.is_empty() {
                    return None;
                }
                (h.to_string(), p.parse::<u16>().ok()?)
            } else {
                (authority.to_string(), 80)
            };
            Some(Self { kind: RemoteKind::Http { host, port, prefix } })
        } else if trimmed.starts_with("https://") && trimmed.len() > "https://".len() {
            Some(Self { kind: RemoteKind::Https { base: trimmed.to_string() } })
        } else {
            None
        }
    }

    /// List manifest (`k2`) IDs available for unit key `k1`.
    pub fn list_manifests(&self, k1: &str) -> Vec<String> {
        if !valid_blob_id(k1) {
            return Vec::new();
        }
        let shard = &k1[..2];
        let body = self
            .get(&format!("/v1/units/{shard}/{k1}"), MAX_MANIFEST_BYTES)
            .or_else(|_| self.get(&format!("/v1/units/{shard}/{k1}/index"), MAX_MANIFEST_BYTES));
        let Ok(bytes) = body else { return Vec::new() };
        String::from_utf8_lossy(&bytes)
            .lines()
            .map(str::trim)
            .filter(|id| valid_blob_id(id))
            .map(ToOwned::to_owned)
            .collect()
    }

    /// Fetch manifest text for `(k1, k2)`.
    pub fn fetch_manifest(&self, k1: &str, k2: &str) -> io::Result<String> {
        if !valid_blob_id(k1) || !valid_blob_id(k2) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad store key"));
        }
        let bytes = self.get(&format!("/v1/units/{}/{k1}/{k2}", &k1[..2]), MAX_MANIFEST_BYTES)?;
        String::from_utf8(bytes).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 remote manifest"))
    }

    /// Fetch raw blob bytes (`blobs` or `packed`) by content hash.
    pub fn fetch_blob(&self, sha: &str, packed: bool) -> io::Result<Vec<u8>> {
        if !valid_blob_id(sha) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad blob name"));
        }
        let kind = if packed { "packed" } else { "blobs" };
        self.get(&format!("/v1/{kind}/{}/{sha}", &sha[..2]), MAX_BLOB_BYTES)
    }

    fn get(&self, rel: &str, max_bytes: usize) -> io::Result<Vec<u8>> {
        match &self.kind {
            RemoteKind::Http { host, port, prefix } => http_get(host, *port, &format!("{prefix}{rel}"), max_bytes),
            RemoteKind::Https { base } => https_get(&format!("{base}{rel}"), max_bytes),
        }
    }
}

fn http_get(host: &str, port: u16, path: &str, max_bytes: usize) -> io::Result<Vec<u8>> {
    let connect_host = host.trim_start_matches('[').trim_end_matches(']');
    let addr = (connect_host, port)
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "could not resolve upstream host"))?;
    let mut stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)?;
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;

    let host_hdr = if port == 80 { host.to_string() } else { format!("{host}:{port}") };
    write!(stream, "GET {path} HTTP/1.1\r\nHost: {host_hdr}\r\nConnection: close\r\nUser-Agent: whizzler\r\n\r\n")?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    if reader.read_line(&mut status_line)? == 0 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty HTTP response"));
    }
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed HTTP status"))?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().ok();
            } else if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
        }
    }

    if status == 404 {
        return Err(io::Error::new(io::ErrorKind::NotFound, "remote object not found"));
    }
    if status != 200 {
        return Err(io::Error::other(format!("upstream HTTP {status}")));
    }

    if chunked {
        read_chunked(&mut reader, max_bytes)
    } else if let Some(len) = content_length {
        if len > max_bytes {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "remote object exceeds size limit"));
        }
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        Ok(buf)
    } else {
        let mut buf = Vec::new();
        reader.take(max_bytes as u64 + 1).read_to_end(&mut buf)?;
        if buf.len() > max_bytes {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "remote object exceeds size limit"));
        }
        Ok(buf)
    }
}

fn read_chunked(reader: &mut impl BufRead, max_bytes: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated chunked body"));
        }
        let hex = line.trim().split(';').next().unwrap_or("");
        let n = usize::from_str_radix(hex, 16).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size"))?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_bytes {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "remote object exceeds size limit"));
        }
        let start = out.len();
        out.resize(start + n, 0);
        reader.read_exact(&mut out[start..])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
    }
    Ok(out)
}

fn https_get(url: &str, max_bytes: usize) -> io::Result<Vec<u8>> {
    let out = Command::new("curl")
        .args(["-fsSL", "--connect-timeout", "2", "--max-time", "15", url])
        .stdin(Stdio::null())
        .stderr(Stdio::piped())
        .output()?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        if err.contains("404") {
            return Err(io::Error::new(io::ErrorKind::NotFound, "remote object not found"));
        }
        return Err(io::Error::other(format!("upstream fetch failed: {}", err.trim())));
    }
    if out.stdout.len() > max_bytes {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "remote object exceeds size limit"));
    }
    Ok(out.stdout)
}

/// Serve a local whizzler store read-only over HTTP/1.1 (`whizzler store serve`).
pub fn serve(store_root: &Path, addr: &str) -> io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let bound = listener.local_addr()?;
    eprintln!("whizzler: serving store {} on http://{bound}", store_root.display());
    serve_listener(store_root.join("v1"), listener)
}

fn serve_listener(v1_root: PathBuf, listener: TcpListener) -> io::Result<()> {
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let root = v1_root.clone();
        thread::spawn(move || {
            let _ = handle_connection(&root, stream);
        });
    }
    Ok(())
}

fn handle_connection(v1_root: &Path, mut stream: TcpStream) -> io::Result<()> {
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    let mut req_line = String::new();
    {
        let mut reader = BufReader::new(&stream);
        if reader.read_line(&mut req_line)? == 0 {
            return Ok(());
        }
        // Drain request headers.
        loop {
            let mut h = String::new();
            if reader.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
                break;
            }
        }
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("");
    let target = raw_target.split('?').next().unwrap_or(raw_target);
    if method != "GET" && method != "HEAD" {
        return write_status(&mut stream, "405 Method Not Allowed", b"method not allowed\n", method == "HEAD");
    }
    if target == "/healthz" {
        return write_status(&mut stream, "200 OK", b"ok\n", method == "HEAD");
    }
    let segs: Vec<&str> = target.trim_start_matches('/').split('/').collect();
    match segs.as_slice() {
        // List manifest k2 ids for unit k1: GET /v1/units/<shard>/<k1>
        ["v1", "units", shard, k1] | ["v1", "units", shard, k1, "index"]
            if valid_blob_id(k1) && *shard == &k1[..2] =>
        {
            let dir = v1_root.join("units").join(shard).join(k1);
            let Ok(rd) = fs::read_dir(&dir) else {
                return write_status(&mut stream, "404 Not Found", b"not found\n", method == "HEAD");
            };
            let mut ids: Vec<String> = rd
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    (valid_blob_id(&name) && e.file_type().ok()?.is_file()).then_some(name)
                })
                .collect();
            ids.sort();
            let mut body = ids.join("\n");
            if !body.is_empty() {
                body.push('\n');
            }
            write_status(&mut stream, "200 OK", body.as_bytes(), method == "HEAD")
        }
        // Single manifest: GET /v1/units/<shard>/<k1>/<k2>
        ["v1", "units", shard, k1, k2] if valid_blob_id(k1) && valid_blob_id(k2) && *shard == &k1[..2] => {
            serve_file(&mut stream, &v1_root.join("units").join(shard).join(k1).join(k2), method == "HEAD")
        }
        // Plain or packed blob: GET /v1/blobs/<shard>/<sha> or /v1/packed/<shard>/<sha>
        ["v1", kind @ ("blobs" | "packed"), shard, sha] if valid_blob_id(sha) && *shard == &sha[..2] => {
            serve_file(&mut stream, &v1_root.join(kind).join(shard).join(sha), method == "HEAD")
        }
        _ => write_status(&mut stream, "404 Not Found", b"not found\n", method == "HEAD"),
    }
}

fn serve_file(stream: &mut TcpStream, path: &Path, head_only: bool) -> io::Result<()> {
    let Ok(mut f) = fs::File::open(path) else {
        return write_status(stream, "404 Not Found", b"not found\n", head_only);
    };
    let Ok(md) = f.metadata() else {
        return write_status(stream, "404 Not Found", b"not found\n", head_only);
    };
    if !md.is_file() {
        return write_status(stream, "404 Not Found", b"not found\n", head_only);
    }
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n",
        md.len()
    )?;
    if !head_only {
        io::copy(&mut f, stream)?;
    }
    stream.flush()
}

fn write_status(stream: &mut TcpStream, status: &str, body: &[u8], head_only: bool) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    if !head_only {
        stream.write_all(body)?;
    }
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256;
    use crate::store::{Manifest, Output, Store};

    #[test]
    fn parse_http_and_https_urls() {
        assert_eq!(
            RemoteStore::parse("http://127.0.0.1:7878/"),
            Some(RemoteStore {
                kind: RemoteKind::Http { host: "127.0.0.1".into(), port: 7878, prefix: String::new() }
            })
        );
        assert_eq!(
            RemoteStore::parse("http://cache.internal/whizzler/"),
            Some(RemoteStore {
                kind: RemoteKind::Http { host: "cache.internal".into(), port: 80, prefix: "/whizzler".into() }
            })
        );
        assert_eq!(
            RemoteStore::parse("https://cdn.example.com/whizzler/"),
            Some(RemoteStore {
                kind: RemoteKind::Https { base: "https://cdn.example.com/whizzler".into() }
            })
        );
        assert_eq!(RemoteStore::parse("/local/path"), None);
    }

    #[test]
    fn http_remote_store_serves_manifests_blobs_and_rejects_tampering() {
        let dir = std::env::temp_dir().join(format!("whizzler-remote-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let up_root = dir.join("up");
        let local_root = dir.join("local");
        let up = Store::open(&up_root).unwrap();

        let payload = b"remote prebuilt crate artifact bytes";
        let sha = up.ingest_bytes(payload).unwrap();
        let empty = up.ingest_bytes(b"").unwrap();
        let k1 = sha256::hex_of(b"remote-unit-k1");
        let k2 = sha256::hex_of(b"remote-unit-k2");
        let manifest = Manifest {
            crate_name: "serde".into(),
            outputs: vec![Output { rel: "libserde.rlib".into(), sha: sha.clone(), size: payload.len() as u64, exec: false }],
            stderr: empty.clone(),
            stdout: empty,
            ..Manifest::default()
        };
        up.write_manifest(&k1, &k2, &manifest).unwrap();

        let listener = match TcpListener::bind("127.0.0.1:0") {
            Ok(l) => l,
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => return, // restricted sandbox
            Err(e) => panic!("bind failed: {e}"),
        };
        let addr = listener.local_addr().unwrap();
        let v1_root = up_root.join("v1");
        thread::spawn(move || {
            let _ = serve_listener(v1_root, listener);
        });

        let local = Store::open(&local_root).unwrap().with_upstream_url(&format!("http://{addr}"));
        let found: Vec<_> = local.manifests(&k1).collect();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].1.crate_name, "serde");

        let dest = dir.join("out").join("libserde.rlib");
        let mut scratch = Vec::new();
        let staged = local.stage_output(&manifest.outputs[0], dest.clone(), &mut scratch).unwrap();
        staged.publish().unwrap();
        assert_eq!(fs::read(&dest).unwrap(), payload);
        assert!(local.blob_path(&sha).exists());

        // Tamper on the server side: client must reject via SHA-256 and never ingest.
        let bad_payload = b"server-side artifact";
        let bad_sha = up.ingest_bytes(bad_payload).unwrap();
        let up_blob = up.blob_path(&bad_sha);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&up_blob, fs::Permissions::from_mode(0o600));
        }
        fs::write(&up_blob, b"CORRUPTED HTTP BODY!").unwrap();
        let bad_out = Output { rel: "libbad.rlib".into(), sha: bad_sha.clone(), size: bad_payload.len() as u64, exec: false };
        let Err(err) = local.stage_output(&bad_out, dir.join("out").join("libbad.rlib"), &mut scratch) else {
            panic!("tampered HTTP blob must be rejected");
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(!local.blob_path(&bad_sha).exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
