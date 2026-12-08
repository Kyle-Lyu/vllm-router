//! Golden-vector integration test: asserts the Rust port of the algorithm
//! reference matches the dataset generated from the Python implementation
//! (tests/gen_golden_vectors.py). The dataset itself is validated against
//! the reference by tests/crosscheck.py.

use serde_json::Value;
use std::fs;

#[test]
fn golden_vectors_match_python_reference() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden_vectors.json");
    let raw = fs::read_to_string(path).expect("dataset missing; run tests/gen_golden_vectors.py");
    let dataset: Value = serde_json::from_str(&raw).expect("dataset is not valid JSON");
    let cases = dataset["cases"].as_array().expect("dataset.cases missing");
    assert!(!cases.is_empty(), "dataset is empty");

    for case in cases {
        let note = case["note"].as_str().unwrap_or("<unnamed>");
        let system_prompt = case["system_prompt"].as_str(); // JSON null -> None

        let got_category = thinking_decision::categorize(system_prompt);
        let want_category = case["expected_category"].as_str().unwrap();
        assert_eq!(got_category, want_category, "category mismatch [{note}]");

        let got_route = if thinking_decision::think_channel(got_category) {
            "思考"
        } else {
            "非思考"
        };
        let want_route = case["expected_route"].as_str().unwrap();
        assert_eq!(got_route, want_route, "route mismatch [{note}]");
    }

    eprintln!("{} golden vectors passed", cases.len());
}
