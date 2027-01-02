use std::sync::Arc;

use halomesh_control_plane::tokenizer::HfTokenizer;

#[test]
fn real_tokenizer_matches_500_python_autotokenizer_strings() {
    let path = std::env::var("HALOMESH_TOKENIZER_PATH")
        .expect("HALOMESH_TOKENIZER_PATH must point at the published tokenizer.json");
    let tokenizer = Arc::new(HfTokenizer::from_file(&path).expect("load tokenizer.json"));
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/tokenizer_parity.json"))
            .expect("valid fixture");
    let strings = fixture["strings"].as_array().expect("strings");
    let expected = fixture["ids"].as_array().expect("ids");
    assert_eq!(strings.len(), 500);
    assert_eq!(expected.len(), 500);
    let mut mismatches = 0usize;
    for (index, (text, ids)) in strings.iter().zip(expected.iter()).enumerate() {
        let text = text.as_str().expect("string");
        let want: Vec<u32> = ids
            .as_array()
            .expect("ids array")
            .iter()
            .map(|value| value.as_u64().expect("id") as u32)
            .collect();
        let got = tokenizer.encode(text).expect("encode");
        if got != want {
            mismatches += 1;
            eprintln!("mismatch #{index}: {text:?}\n got={got:?}\nwant={want:?}");
        }
    }
    assert_eq!(mismatches, 0, "tokenizer parity mismatches");
}
