use harpocrates_rust_scanner::{
    BatchScanRequest, FileScanRequest, PROTOCOL_VERSION, model_row, model_row_patterns, scan_batch,
};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock is after epoch")
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "harpocrates-rust-{label}-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir_all(&path).expect("temporary directory is created");
    path
}

fn row(line: &str) -> bool {
    model_row(line, None).expect("model-row regexes compile")
}

fn run_model_rows(request: &serde_json::Value) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_harpocrates-rust-scanner"))
        .arg("model-rows")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("binary starts");
    child
        .stdin
        .as_mut()
        .expect("stdin is piped")
        .write_all(request.to_string().as_bytes())
        .expect("request written");
    child.wait_with_output().expect("binary exits")
}

#[test]
fn patterns_are_listed_by_name_in_order() {
    let names: Vec<_> = model_row_patterns()
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(
        names,
        [
            "assign", "cli", "scheme", "call", "pair", "jwk", "curl", "nkey", "PEM", "PEM_END"
        ]
    );
}

#[test]
fn each_line_rule_matches_and_misses_a_near_line() {
    let nkey = format!("SU{}", "A".repeat(56));
    let short_nkey = format!("SU{}", "A".repeat(40));
    let cases = [
        (
            "assign",
            r#"db_password = "fake-value-1""#,
            r#"db_password = "ab""#,
        ),
        ("cli", "mysql -p fakepass123", "mysql -x fakepass123"),
        (
            "scheme",
            "header Bearer fakeTokenValue123",
            "header Bearer short",
        ),
        (
            "call",
            "IDENTIFIED BY 'fake-value'",
            "IDENTIFIED BY fake-value",
        ),
        (
            "pair",
            r#"put("key_id", "fake-value")"#,
            r#"put("key_id", "ab")"#,
        ),
        ("jwk", r#"{"kty": "oct"}"#, r#"{"k": "abc"}"#),
        (
            "jwk",
            r#"{"d": "AAAAfakefakefakefake"}"#,
            r#"{"e": "AAAAfakefakefakefake"}"#,
        ),
        (
            "curl",
            "curl -u user:fakepass https://example.invalid",
            "curl -X user:fakepass",
        ),
        ("nkey", nkey.as_str(), short_nkey.as_str()),
        (
            "PEM_END",
            "-----END PRIVATE KEY-----",
            "-----END PUBLIC KEY-----",
        ),
    ];
    for (rule, matching, near_miss) in cases {
        assert!(row(matching), "{rule} matches {matching:?}");
        assert!(!row(near_miss), "{rule} misses {near_miss:?}");
    }
}

#[test]
fn line_after_pem_begin_header_is_a_row() {
    let begin = "-----BEGIN RSA PRIVATE KEY-----";
    assert!(!row(begin), "the header line itself needs no rule");
    assert!(model_row("MIIEfakebody", Some(begin)).expect("regexes compile"));
    assert!(row("-----END RSA PRIVATE KEY-----"));
    assert!(
        !model_row("MIIEfakebody", Some("-----BEGIN PUBLIC KEY-----")).expect("regexes compile")
    );
    assert!(!row("MIIEfakebody"));
}

#[test]
fn only_the_first_32768_characters_are_read() {
    // "pwd=abc" is the shortest `assign` match; drop its last character and nothing matches.
    let whole = format!("{}pwd=abc", "é".repeat(32_768 - 7));
    assert!(row(&whole));
    let cut = format!("{}pwd=abc", "é".repeat(32_768 - 6));
    assert!(!row(&cut));
    // The 32,768th character is three bytes long and the cut falls right after it.
    let past = format!("{}€pwd=abc", "é".repeat(32_767));
    assert!(!row(&past));
    assert!(row(&past[past.len() - 7..]));
    // The same limit applies to the BEGIN header on the line before.
    let late_header = format!("{}-----BEGIN PRIVATE KEY-----", "é".repeat(32_768 - 10));
    assert!(!model_row("body", Some(&late_header)).expect("regexes compile"));
}

#[test]
fn model_rows_binary_unions_findings_and_rule_lines() {
    let root = temp_dir("model-rows");
    let text = root.join("a.env");
    let binary = root.join("b.bin");
    fs::write(
        &text,
        "APP_NAME=Test\nAKIAIOSFODNN7EXAMPLE\nmysql -p fakepass123\n\
         -----BEGIN PRIVATE KEY-----\nMIIEfakebody\n-----END PRIVATE KEY-----\nplain\n",
    )
    .expect("file written");
    fs::write(&binary, b"\0\x01pwd=abc\n").expect("file written");

    let findings = scan_batch(BatchScanRequest {
        protocol_version: PROTOCOL_VERSION,
        files: vec![FileScanRequest {
            path: text.clone(),
            memory_cap: None,
        }],
    })
    .expect("batch succeeds");
    let finding_lines: Vec<_> = findings.files[0]
        .findings
        .iter()
        .map(|finding| finding.line)
        .collect();
    assert!(finding_lines.contains(&2), "the access key is a finding");
    assert!(
        !finding_lines.contains(&3),
        "the CLI line is a row by rule only"
    );

    let output = run_model_rows(&serde_json::json!({
        "protocol_version": PROTOCOL_VERSION,
        "files": [{"path": text, "memory_cap": null}, {"path": binary, "memory_cap": null}],
    }));
    assert!(output.status.success());
    let response: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("response is JSON");
    assert_eq!(response["protocol_version"], PROTOCOL_VERSION);
    let mut expected: Vec<usize> = finding_lines.into_iter().chain([3, 5, 6]).collect();
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(response["files"][0]["lines"], serde_json::json!(expected));
    assert_eq!(response["files"][0]["scanned"], true);
    assert_eq!(response["files"][1]["lines"], serde_json::json!([]));
    assert_eq!(response["files"][1]["scanned"], true);
    assert_eq!(response["files"][1]["error"], serde_json::Value::Null);

    fs::remove_dir_all(root).expect("temporary directory removed");
}

#[test]
fn model_rows_binary_rejects_wrong_protocol_version() {
    let output = run_model_rows(&serde_json::json!({
        "protocol_version": PROTOCOL_VERSION + 1,
        "files": [],
    }));
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unsupported protocol version"));
}

#[test]
fn ascii_letters_fold_and_other_letters_do_not() {
    // ASCII A-Z is lowercased before the keyword rules run.
    assert!(row(r#"PASSWORD = "fake-value-1""#), "assign");
    assert!(row("Bearer fakeTokenValue123"), "scheme");
    assert!(row("mysql -P fakepass1"), "cli");
    // The Kelvin sign and long s are not folded to `k` and `s`, so no keyword is left on these lines.
    assert!(!row("api_\u{212a}ey = \"fake-value-1\""));
    assert!(!row("\u{17f}ecret = \"fake-value-1\""));
    assert!(!row("ba\u{17f}ic fakeTokenValue123"));
    // The exact rules keep their case.
    assert!(!row(r#"{"KTY": "oct"}"#));
    assert!(!row(&format!("su{}", "a".repeat(56))));
}

fn finding_lines(path: &Path, memory_cap: Option<usize>) -> Vec<usize> {
    let response = scan_batch(BatchScanRequest {
        protocol_version: PROTOCOL_VERSION,
        files: vec![FileScanRequest {
            path: path.to_path_buf(),
            memory_cap,
        }],
    })
    .expect("batch succeeds");
    response.files[0]
        .findings
        .iter()
        .map(|finding| finding.line)
        .collect()
}

#[test]
fn model_rows_binary_reads_line_endings_bad_bytes_and_long_lines() {
    let root = temp_dir("model-rows-ingest");
    let text = root.join("a.txt");
    let missing = root.join("missing.txt");
    let filler = "x".repeat(140_000);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"mysql -p fakepass1\r\n"); // 1: CRLF, a row
    bytes.extend_from_slice(b"plain text\r\n"); // 2
    bytes.extend_from_slice(b"-----BEGIN PRIVATE KEY-----\r\n"); // 3
    bytes.extend_from_slice(b"\r\n"); // 4: empty, after the header, a row
    bytes.extend_from_slice(b"plain\n"); // 5
    bytes.extend_from_slice(b"\xff\xfebasic fakeTokenValue123\n"); // 6: invalid UTF-8 before the scheme, a row
    bytes.extend_from_slice(format!("mysql -p fakepass2 {filler}\n").as_bytes()); // 7: longer than a piece, a row
    bytes.extend_from_slice(
        format!("{} mysql -p fakepass3 {filler}\n", "x".repeat(40_000)).as_bytes(),
    ); // 8: match too late
    bytes.extend_from_slice(b"mysql -p fakepass4"); // 9: no final newline, a row
    fs::write(&text, bytes).expect("file written");

    // A memory cap of 1 gives the smallest pieces: 131,072 bytes, so lines 7 and 8 span two pieces.
    let findings = finding_lines(&text, Some(1));
    // Every line but the BEGIN header has no finding, so the rows below come from the rules.
    for line in [1, 2, 4, 5, 6, 7, 8, 9] {
        assert!(!findings.contains(&line), "line {line} has no finding");
    }
    let output = run_model_rows(&serde_json::json!({
        "protocol_version": PROTOCOL_VERSION,
        "files": [{"path": text, "memory_cap": 1}, {"path": missing, "memory_cap": null}],
    }));
    assert!(output.status.success());
    let response: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("response is JSON");
    let mut expected: Vec<usize> = findings.into_iter().chain([1, 4, 6, 7, 9]).collect();
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(response["files"][0]["lines"], serde_json::json!(expected));
    assert_eq!(response["files"][0]["scanned"], true);
    assert_eq!(response["files"][1]["scanned"], false);
    assert!(response["files"][1]["error"].is_string());
    assert_eq!(response["files"][1]["lines"], serde_json::json!([]));

    fs::remove_dir_all(root).expect("temporary directory removed");
}
