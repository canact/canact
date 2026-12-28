//! `canact proxy` probes tools, then binds the wiremux loopback proxy.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const SENTINEL: &str = "canact-proxy-sentinel-526";

#[derive(Clone, Copy)]
enum MockMode {
    Strong,
    Fail,
    Skipped,
}

fn isolated_home() -> &'static std::path::Path {
    static HOME: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    HOME.get_or_init(|| {
        let dir = tempfile::tempdir().expect("isolated HOME");
        let path = dir.path().to_path_buf();
        std::mem::forget(dir);
        path
    })
}

fn canact() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_canact"));
    cmd.env("NO_COLOR", "1");
    cmd.env_remove("CLICOLOR_FORCE");
    cmd.env_remove("GROK_API_KEY");
    cmd.env_remove("GROQ_API_KEY");
    cmd.env_remove("AWS_BEARER_TOKEN_BEDROCK");
    cmd.env_remove("OPENAI_API_KEY");
    cmd.env_remove("OPENROUTER_API_KEY");
    cmd.env_remove("XAI_API_KEY");
    cmd.env_remove("ANTHROPIC_API_KEY");
    cmd.env_remove("ANTHROPIC_AUTH_TOKEN");
    cmd.env_remove("XDG_CONFIG_HOME");
    cmd.env_remove("WIREMUX_PROFILE_DIR");
    cmd.env("WIREMUX_NO_SHIPPED_PRESETS", "1");
    cmd.env("HOME", isolated_home());
    #[cfg(windows)]
    cmd.env("USERPROFILE", isolated_home());
    cmd
}

fn start_mock(mode: MockMode) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock");
    let port = listener.local_addr().expect("mock addr").port();
    thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut stream) = conn else {
                continue;
            };
            thread::spawn(move || {
                let _ = answer(&mut stream, mode);
            });
        }
    });
    port
}

fn answer(stream: &mut TcpStream, mode: MockMode) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let (head, body) = read_request(stream)?;
    let first = head.lines().next().unwrap_or("");
    let body_text = String::from_utf8_lossy(&body);
    if first.starts_with("GET") && first.contains("/models") {
        return write_json(stream, 200, "OK", r#"{"data":[{"id":"mock-model"}]}"#);
    }
    if matches!(mode, MockMode::Skipped) && body_text.contains("\"tools\":") {
        return write_json(
            stream,
            500,
            "Internal Server Error",
            r#"{"error":{"message":"probe blew up","type":"server_error"}}"#,
        );
    }
    if matches!(mode, MockMode::Strong) && body_text.contains("\"tools\":") {
        return write_json(
            stream,
            200,
            "OK",
            r#"{"id":"chatcmpl-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"/tmp/test.txt\"}"}}]},"finish_reason":"tool_calls"}]}"#,
        );
    }
    write_json(
        stream,
        200,
        "OK",
        r#"{"id":"chatcmpl-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}"#,
    )
}

fn write_json(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())
}

fn read_request(stream: &mut TcpStream) -> std::io::Result<(String, Vec<u8>)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() > 1024 * 1024 {
            return Err(std::io::Error::other("headers too large"));
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "eof before headers",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut body = buf[header_end + 4..].to_vec();
    let len = content_length(&head).unwrap_or(0);
    while body.len() < len {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(len);
    Ok((head, body))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn content_length(head: &str) -> Option<usize> {
    for line in head.lines() {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.eq_ignore_ascii_case("content-length") {
            return value.trim().parse().ok();
        }
    }
    None
}

fn write_profile(upstream: u16) -> std::path::PathBuf {
    let dir = tempfile::tempdir().expect("profile dir");
    let path = dir.path().join("mock.toml");
    let toml = format!(
        "schema_version = 1\nid = \"canact-proxy-mock\"\nwire = \"chat-completions\"\nbase_url = \"http://127.0.0.1:{upstream}\"\nchat_path = \"/v1/chat/completions\"\nauth_scheme = \"none\"\n\n[headers]\nX-Profile-Token = \"{SENTINEL}\"\n"
    );
    std::fs::write(&path, toml).expect("write profile");
    std::mem::forget(dir);
    path
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("reserve");
    let port = listener.local_addr().expect("addr").port();
    drop(listener);
    port
}

fn assert_no_sentinel(stdout: &str, stderr: &str) {
    assert!(!stdout.contains(SENTINEL), "stdout leaked token:\n{stdout}");
    assert!(!stderr.contains(SENTINEL), "stderr leaked token:\n{stderr}");
}

fn assert_not_listening(addr: &str) {
    let parsed: std::net::SocketAddr = addr.parse().expect("addr");
    if TcpStream::connect_timeout(&parsed, Duration::from_millis(300)).is_ok() {
        panic!("{addr} accepted a connection");
    }
}

struct Running {
    child: Child,
    stdout: Arc<Mutex<String>>,
    stderr: Arc<Mutex<String>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_proxy(profile: &std::path::Path, listen: &str) -> Running {
    let mut child = canact()
        .args([
            "proxy",
            "--profile",
            &profile.to_string_lossy(),
            "--listen",
            listen,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn canact proxy");
    let stdout = Arc::new(Mutex::new(String::new()));
    let stderr = Arc::new(Mutex::new(String::new()));
    let out_buf = Arc::clone(&stdout);
    let err_buf = Arc::clone(&stderr);
    let mut out = child.stdout.take().expect("stdout");
    let mut err = child.stderr.take().expect("stderr");
    thread::spawn(move || {
        let mut tmp = [0u8; 1024];
        loop {
            match out.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => out_buf
                    .lock()
                    .expect("stdout lock")
                    .push_str(&String::from_utf8_lossy(&tmp[..n])),
            }
        }
    });
    thread::spawn(move || {
        let mut tmp = [0u8; 1024];
        loop {
            match err.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => err_buf
                    .lock()
                    .expect("stderr lock")
                    .push_str(&String::from_utf8_lossy(&tmp[..n])),
            }
        }
    });
    Running {
        child,
        stdout,
        stderr,
    }
}

fn snapshot(buf: &Arc<Mutex<String>>) -> String {
    buf.lock().expect("lock").clone()
}

fn post_chat(addr: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap_or_else(|err| panic!("connect {addr}: {err}"));
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("write timeout");
    let body = r#"{"model":"mock-model","messages":[{"role":"user","content":"ping"}]}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).expect("write post");
    let mut buf = Vec::new();
    let mut tmp = [0u8; 2048];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(err) => panic!("read proxy response: {err}"),
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn proxy_strong_tools_prints_card_then_accepts_chat() {
    let upstream = start_mock(MockMode::Strong);
    let profile = write_profile(upstream);
    let listen_port = free_port();
    let listen = format!("127.0.0.1:{listen_port}");
    let mut running = spawn_proxy(&profile, &listen);
    let deadline = Instant::now() + Duration::from_secs(120);
    let (stdout, stderr) = loop {
        let stdout = snapshot(&running.stdout);
        let stderr = snapshot(&running.stderr);
        if stdout.contains("listening on ") && stderr.contains("tools: pass\n") {
            break (stdout, stderr);
        }
        if running.child.try_wait().expect("wait").is_some() {
            panic!("proxy exited early\nstdout:\n{stdout}\nstderr:\n{stderr}");
        }
        if Instant::now() > deadline {
            panic!("timed out waiting for the proxy\nstdout:\n{stdout}\nstderr:\n{stderr}");
        }
        thread::sleep(Duration::from_millis(50));
    };
    assert!(stderr.contains("vision: skipped\n"), "{stderr}");
    assert!(stderr.contains("context: "), "{stderr}");
    assert!(stderr.contains("prompt cache: skipped\n"), "{stderr}");
    assert_no_sentinel(&stdout, &stderr);
    let bound = stdout
        .lines()
        .find_map(|line| line.strip_prefix("listening on "))
        .expect("listen line")
        .trim();
    assert!(bound.starts_with("127.0.0.1:"), "{bound}");
    let response = post_chat(bound);
    assert!(response.contains("200"), "{response}");
    assert!(response.contains("pong"), "{response}");
    assert!(!response.contains(SENTINEL), "{response}");
}

#[test]
fn proxy_tools_fail_exits_before_bind() {
    assert_tools_block(MockMode::Fail, "tools: fail\n");
}

#[test]
fn proxy_tools_skipped_exits_before_bind() {
    assert_tools_block(MockMode::Skipped, "tools: skipped\n");
}

fn assert_tools_block(mode: MockMode, tools_line: &str) {
    let upstream = start_mock(mode);
    let profile = write_profile(upstream);
    let port = free_port();
    let listen = format!("127.0.0.1:{port}");
    let out = canact()
        .args([
            "proxy",
            "--profile",
            &profile.to_string_lossy(),
            "--listen",
            &listen,
        ])
        .output()
        .expect("spawn");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "tools block must exit non-zero\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stderr.contains(tools_line), "{stderr}");
    assert!(
        !stdout.contains("listening on") && !stderr.contains("listening on"),
        "bound before the tools check\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_no_sentinel(&stdout, &stderr);
    assert_not_listening(&listen);
}

#[test]
fn proxy_rejects_non_loopback_before_bind() {
    for listen in ["0.0.0.0:9", "[::1]:8787", "8.8.8.8:80"] {
        let out = canact()
            .args([
                "proxy",
                "--profile",
                "canact-proxy-mock",
                "--listen",
                listen,
            ])
            .output()
            .expect("spawn");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{listen} should fail\n{stderr}");
        assert!(
            stderr.contains("127.0.0.1"),
            "{listen} stderr should name the loopback rule:\n{stderr}"
        );
        assert!(!stdout.contains("listening on"), "{stdout}");
        assert!(!stderr.contains("listening on"), "{stderr}");
    }
}
