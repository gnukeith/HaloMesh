use std::sync::Arc;

use halomesh_control_plane::tokenizer::HfTokenizer;
use halomesh_control_plane::wire::build_prompt;
use serde_json::json;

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

    let adversarial = [
        "e\u{301} \u{1f9d1}\u{1f3fd}\u{200d}\u{1f4bb} 中文\r\n",
        "  \t  \n\n   ",
        "<｜begin▁of▁sentence｜>",
        "<｜User｜><｜Assistant｜>",
        "<｜DSML｜ calls>\r\n</｜DSML｜ calls>",
        "<｜User",
        "｜>",
    ];
    for (i, text) in strings
        .iter()
        .map(|v| v.as_str().unwrap())
        .chain(adversarial)
        .enumerate()
    {
        let req = serde_json::from_value(json!({
            "model":"m",
            "messages":[
                {"role":"developer","content":format!("{}{text}", "policy ".repeat(160))},
                {"role":"user","content":text},
                {"role":"assistant","content":text},
                {"role":"user","content":"continue"}
            ]
        }))
        .unwrap();
        let plan = build_prompt(&tokenizer, &req, i % 2 == 0).unwrap();
        let full = tokenizer.encode(&plan.canonical).unwrap();
        assert_eq!(&*plan.tokens, full, "prompt #{i}");
        let anchor = plan.system_tools_byte_end.unwrap();
        let prefix = tokenizer.encode(&plan.canonical[..anchor]).unwrap();
        assert!(full.starts_with(&prefix), "anchor #{i}");
        assert_eq!(
            plan.system_tools_page,
            Some((prefix.len() / 128 * 128) as u32),
            "page #{i}"
        );
        assert_eq!(
            plan.prefix_boundaries.first().copied(),
            plan.system_tools_page
        );
    }
}
