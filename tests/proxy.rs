//! `canact proxy` probes tools, then binds the wiremux loopback proxy.

use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

const SENTINEL: &str = "canact-proxy-sentinel-526";
const HEADER_SENTINEL: &str = "canact-header-sentinel-not-sk";
const SK_SENTINEL: &str = "sk-live-should-not-print";
const PROBED_MODEL: &str = "mock-model";

#[derive(Clone, Copy)]
enum MockMode {
    Strong,
    Fail,
    Skipped,
}

#[derive(Clone, Copy)]
enum ModelList {
    One,
    Vision,
    Empty,
    Two,
}

struct MockObs {
    saw_vision: AtomicBool,
    models: Mutex<Vec<String>>,
}

fn live_proxy_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Thread mutex plus a file lock. nextest runs each test in its own process,
/// so the mutex alone does not keep two children off the same port.
struct LiveProxyGuard {
    _thread: std::sync::MutexGuard<'static, ()>,
    _file: std::fs::File,
}

fn acquire_live_proxy_lock() -> LiveProxyGuard {
    let thread = live_proxy_lock().lock().expect("proxy lock");
    let path = std::env::temp_dir().join("canact-proxy-live.lock");
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&path)
        .expect("open proxy test lock");
    file.lock().expect("lock proxy test file");
    LiveProxyGuard {
        _thread: thread,
        _file: file,
    }
}

fn private_cache_env(cmd: &mut Command, home: &std::path::Path) {
    // A bare USERPROFILE makes the known-folder cache lookup fail. The CLI
    // then uses temp_dir(), so TMP and TEMP must be this home too.
    cmd.env("HOME", home);
    cmd.env("USERPROFILE", home);
    cmd.env("LOCALAPPDATA", home);
    cmd.env("XDG_CACHE_HOME", home);
    cmd.env("TMP", home);
    cmd.env("TEMP", home);
    cmd.env("TMPDIR", home);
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

fn start_mock(mode: MockMode, list: ModelList) -> (u16, Arc<MockObs>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock");
    let port = listener.local_addr().expect("mock addr").port();
    let obs = Arc::new(MockObs {
        saw_vision: AtomicBool::new(false),
        models: Mutex::new(Vec::new()),
    });
    let shared = Arc::clone(&obs);
    thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut stream) = conn else {
                continue;
            };
            let shared = Arc::clone(&shared);
            thread::spawn(move || {
                let _ = answer(&mut stream, mode, list, &shared);
            });
        }
    });
    (port, obs)
}

fn answer(
    stream: &mut TcpStream,
    mode: MockMode,
    list: ModelList,
    obs: &MockObs,
) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let (head, body) = read_request(stream)?;
    let first = head.lines().next().unwrap_or("");
    let body_text = String::from_utf8_lossy(&body);
    if body_text.contains("Look at the image") {
        obs.saw_vision.store(true, Ordering::Relaxed);
    }
    if let Some(model) = json_model(&body_text) {
        obs.models.lock().expect("models").push(model);
    }
    if first.starts_with("GET") && first.contains("/models") {
        let body = match list {
            ModelList::One => r#"{"data":[{"id":"mock-model"}]}"#,
            ModelList::Vision => {
                r#"{"data":[{"id":"mock-model","architecture":{"input_modalities":["text","image"]}}]}"#
            }
            ModelList::Empty => r#"{"data":[]}"#,
            ModelList::Two => r#"{"data":[{"id":"alpha"},{"id":"beta"}]}"#,
        };
        return write_json(stream, 200, "OK", body);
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

fn json_model(body: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()?
        .get("model")?
        .as_str()
        .map(str::to_owned)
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

fn http_exchange(addr: &str, req: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap_or_else(|err| panic!("connect {addr}: {err}"));
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("write timeout");
    stream.write_all(req.as_bytes()).expect("write request");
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

fn post_chat(addr: &str, model: &str) -> String {
    let body = format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":"ping"}}]}}"#);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    http_exchange(addr, &req)
}

fn get_models(addr: &str) -> String {
    let req = format!("GET /v1/models HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    http_exchange(addr, &req)
}

fn assert_context_word(stderr: &str) {
    assert!(
        stderr.contains("context: pass\n")
            || stderr.contains("context: fail\n")
            || stderr.contains("context: skipped\n"),
        "{stderr}"
    );
    let context_lines = stderr
        .lines()
        .filter(|line| line.starts_with("context:"))
        .count();
    assert_eq!(context_lines, 1, "{stderr}");
}

#[test]
fn proxy_strong_tools_prints_card_then_accepts_chat() {
    let _guard = acquire_live_proxy_lock();
    let (upstream, obs) = start_mock(MockMode::Strong, ModelList::Vision);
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
    assert!(
        stderr.contains("vision: pass\n") || stderr.contains("vision: fail\n"),
        "vision probe should run when the listing advertises images:\n{stderr}"
    );
    assert!(
        obs.saw_vision.load(Ordering::Relaxed),
        "vision request was not sent\n{stderr}"
    );
    assert!(stderr.contains("context: fail\n"), "{stderr}");
    assert_context_word(&stderr);
    assert!(stderr.contains("prompt cache: skipped\n"), "{stderr}");
    assert!(!stderr.contains("encode loss:"), "{stderr}");
    assert_no_sentinel(&stdout, &stderr);
    let bound = stdout
        .lines()
        .find_map(|line| line.strip_prefix("listening on "))
        .expect("listen line")
        .trim();
    assert_eq!(bound, listen, "proxy ignored --listen: {bound}");
    let listed = get_models(bound);
    assert!(
        listed.contains("\"id\":\"mock-model\""),
        "GET /v1/models should advertise the probed id:\n{listed}"
    );
    assert!(
        !listed.contains("canact-proxy-mock"),
        "profile id must not be the advertised model:\n{listed}"
    );
    let response = post_chat(bound, "other-model");
    assert!(response.contains("200"), "{response}");
    assert!(response.contains("pong"), "{response}");
    assert!(!response.contains(SENTINEL), "{response}");
    let seen = obs.models.lock().expect("models").clone();
    assert!(
        seen.iter().all(|model| model == PROBED_MODEL),
        "upstream saw a model other than the probed id: {seen:?}"
    );
    assert!(
        !seen.iter().any(|model| model == "other-model"),
        "client model was forwarded: {seen:?}"
    );
    let stdout = snapshot(&running.stdout);
    let stderr = snapshot(&running.stderr);
    assert_no_sentinel(&stdout, &stderr);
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
    let _guard = acquire_live_proxy_lock();
    let (upstream, _) = start_mock(mode, ModelList::One);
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
    assert!(stderr.contains("vision: skipped\n"), "{stderr}");
    assert!(stderr.contains("context: fail\n"), "{stderr}");
    assert_context_word(&stderr);
    assert!(stderr.contains("prompt cache: skipped\n"), "{stderr}");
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

fn write_profile_text(text: &str) -> std::path::PathBuf {
    let dir = tempfile::tempdir().expect("profile dir");
    let path = dir.path().join("mock.toml");
    std::fs::write(&path, text).expect("write profile");
    std::mem::forget(dir);
    path
}

fn assert_refuses_before_bind(profile: &std::path::Path, stderr_has: &str) -> String {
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
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        !out.status.success(),
        "expected non-zero\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stderr.contains(stderr_has), "{stderr}");
    assert!(!stderr.contains("--model"), "{stderr}");
    assert!(
        !stdout.contains("listening on") && !stderr.contains("listening on"),
        "{stdout}\n{stderr}"
    );
    assert_no_sentinel(&stdout, &stderr);
    assert!(
        !stdout.contains(HEADER_SENTINEL) && !stderr.contains(HEADER_SENTINEL),
        "{stderr}"
    );
    assert!(
        !stdout.contains(SK_SENTINEL) && !stderr.contains(SK_SENTINEL),
        "{stderr}"
    );
    assert_not_listening(&listen);
    stderr
}

#[test]
fn proxy_empty_model_list_does_not_listen() {
    let _guard = acquire_live_proxy_lock();
    let (upstream, _) = start_mock(MockMode::Strong, ModelList::Empty);
    let profile = write_profile(upstream);
    let path = profile.to_string_lossy().into_owned();
    let stderr = assert_refuses_before_bind(&profile, "profile canact-proxy-mock listed 0 models");
    assert!(
        !stderr.contains(&path),
        "catalog error named the file path:\n{stderr}"
    );
}

#[test]
fn proxy_two_model_list_does_not_listen() {
    let _guard = acquire_live_proxy_lock();
    let (upstream, _) = start_mock(MockMode::Strong, ModelList::Two);
    let profile = write_profile(upstream);
    let path = profile.to_string_lossy().into_owned();
    let stderr = assert_refuses_before_bind(&profile, "profile canact-proxy-mock listed 2 models");
    assert!(
        !stderr.contains(&path),
        "catalog error named the file path:\n{stderr}"
    );
}

#[test]
fn proxy_broken_profile_does_not_print_the_credential_line() {
    let _guard = acquire_live_proxy_lock();
    let profile = write_profile_text(&format!(
        "schema_version = 1\nid = \"broken\"\nwire = \"chat-completions\"\nbase_url = \"http://127.0.0.1:9\"\nAuthorization = \"Bearer {SK_SENTINEL}\nX-Profile-Token = \"{HEADER_SENTINEL}\n"
    ));
    assert_refuses_before_bind(&profile, "could not parse the profile");
}

#[test]
fn proxy_connect_error_hides_base_url_query() {
    let _guard = acquire_live_proxy_lock();
    let profile = write_profile_text(&format!(
        "schema_version = 1\nid = \"canact-proxy-mock\"\nwire = \"chat-completions\"\nbase_url = \"http://127.0.0.1:1/?token={SENTINEL}\"\nchat_path = \"/v1/chat/completions\"\nauth_scheme = \"none\"\n"
    ));
    assert_refuses_before_bind(&profile, "error:");
}

fn path_is_under(path: &std::path::Path, root: &std::path::Path) -> bool {
    let path = path.to_string_lossy().to_ascii_lowercase();
    let root = root.to_string_lossy().to_ascii_lowercase();
    let path = path.trim_end_matches(['\\', '/']);
    let root = root.trim_end_matches(['\\', '/']);
    path == root || path.starts_with(&format!("{root}\\")) || path.starts_with(&format!("{root}/"))
}

#[test]
fn proxy_ignores_a_cached_tools_pass() {
    let _guard = acquire_live_proxy_lock();
    let home = tempfile::tempdir().expect("home");
    let path_out = {
        let mut cmd = canact();
        private_cache_env(&mut cmd, home.path());
        cmd.args(["cache", "path"]).output().expect("cache path")
    };
    assert!(
        path_out.status.success(),
        "{}",
        String::from_utf8_lossy(&path_out.stderr)
    );
    let cache_path = std::path::PathBuf::from(
        String::from_utf8_lossy(&path_out.stdout)
            .trim()
            .trim_end_matches('\r'),
    );
    assert!(
        path_is_under(&cache_path, home.path()),
        "refusing to write a probe cache outside the private home: {}",
        cache_path.display()
    );
    let shared_temp = std::env::temp_dir().join("canact").join("probes.json");
    assert_ne!(
        cache_path,
        shared_temp,
        "refusing to write {}",
        shared_temp.display()
    );
    write_tools_pass_cache(&cache_path);
    let (upstream, _) = start_mock(MockMode::Fail, ModelList::One);
    let profile = write_profile(upstream);
    let port = free_port();
    let listen = format!("127.0.0.1:{port}");
    let out = {
        let mut cmd = canact();
        private_cache_env(&mut cmd, home.path());
        cmd.args([
            "proxy",
            "--profile",
            &profile.to_string_lossy(),
            "--listen",
            &listen,
        ])
        .output()
        .expect("spawn")
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stdout}\n{stderr}");
    assert!(stderr.contains("tools: fail\n"), "{stderr}");
    assert!(
        !stdout.contains("listening on") && !stderr.contains("listening on"),
        "{stdout}\n{stderr}"
    );
    assert_no_sentinel(&stdout, &stderr);
    assert_not_listening(&listen);
}

fn write_tools_pass_cache(path: &std::path::Path) {
    use canact::{CapabilityLevel, CapabilityProfile, ProbeCache, ProbeResult, SuiteTier};
    let mut profile = CapabilityProfile::unprobed(PROBED_MODEL, "canact-proxy-mock");
    let slot = profile
        .dimension_result_mut("tool_calling")
        .expect("tool_calling");
    *slot = ProbeResult {
        name: "tool_calling".to_string(),
        score: 1.0,
        max_score: 1.0,
        level: CapabilityLevel::Strong,
        details: "done".to_string(),
        encode_loss: Vec::new(),
    };
    let mut cache = ProbeCache::default();
    cache
        .put_with_suite(profile, SuiteTier::Policy, false, None)
        .expect("cache row");
    cache.save(path).expect("save cache");
}
