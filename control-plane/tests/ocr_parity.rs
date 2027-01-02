//! Reference-token and edit-distance parity contract primitives.
//!
//! Design/algorithm checks only: no model weights are loaded, no reference
//! outputs are fabricated, and no live/hardware results are claimed here.

use std::collections::HashSet;

/// Canonical text normalization used before any parity edit-distance metric:
/// CRLF/CR become LF and trailing ASCII spaces/tabs are stripped per line.
/// Leading whitespace and internal spacing are preserved; callers must supply
/// NFC-normalized UTF-8 (see `ocr/tests/route_parity_driver.md`).
fn canonical_text(input: &str) -> String {
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    normalized
        .split('\n')
        .map(|line| line.trim_end_matches([' ', '\t']))
        .collect::<Vec<_>>()
        .join("\n")
}

fn levenshtein_chars(reference: &[char], hypothesis: &[char]) -> usize {
    if reference.is_empty() {
        return hypothesis.len();
    }
    if hypothesis.is_empty() {
        return reference.len();
    }
    let mut previous: Vec<usize> = (0..=hypothesis.len()).collect();
    let mut current = vec![0usize; hypothesis.len() + 1];
    for (i, ref_ch) in reference.iter().enumerate() {
        current[0] = i + 1;
        for (j, hyp_ch) in hypothesis.iter().enumerate() {
            let substitution = previous[j] + usize::from(ref_ch != hyp_ch);
            current[j + 1] = (previous[j + 1] + 1).min(current[j] + 1).min(substitution);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[hypothesis.len()]
}

fn levenshtein(reference: &str, hypothesis: &str) -> usize {
    let reference: Vec<char> = canonical_text(reference).chars().collect();
    let hypothesis: Vec<char> = canonical_text(hypothesis).chars().collect();
    levenshtein_chars(&reference, &hypothesis)
}

fn cer(reference: &str, hypothesis: &str) -> f64 {
    let reference_chars: Vec<char> = canonical_text(reference).chars().collect();
    let hypothesis_chars: Vec<char> = canonical_text(hypothesis).chars().collect();
    let edits = levenshtein_chars(&reference_chars, &hypothesis_chars);
    if reference_chars.is_empty() {
        if hypothesis_chars.is_empty() {
            0.0
        } else {
            1.0
        }
    } else {
        edits as f64 / reference_chars.len() as f64
    }
}

fn wer(reference: &str, hypothesis: &str) -> f64 {
    let reference = canonical_text(reference);
    let hypothesis = canonical_text(hypothesis);
    let reference: Vec<&str> = reference.split_whitespace().collect();
    let hypothesis: Vec<&str> = hypothesis.split_whitespace().collect();
    let reference_chars: Vec<Vec<char>> = reference
        .iter()
        .map(|token| token.chars().collect())
        .collect();
    let hypothesis_chars: Vec<Vec<char>> = hypothesis
        .iter()
        .map(|token| token.chars().collect())
        .collect();
    let mut previous: Vec<usize> = (0..=hypothesis_chars.len()).collect();
    let mut current = vec![0usize; hypothesis_chars.len() + 1];
    for (i, ref_token) in reference_chars.iter().enumerate() {
        current[0] = i + 1;
        for (j, hyp_token) in hypothesis_chars.iter().enumerate() {
            let substitution = previous[j] + usize::from(ref_token != hyp_token);
            current[j + 1] = (previous[j + 1] + 1).min(current[j] + 1).min(substitution);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    let edits = previous[hypothesis_chars.len()];
    if reference_chars.is_empty() {
        if hypothesis_chars.is_empty() {
            0.0
        } else {
            1.0
        }
    } else {
        edits as f64 / reference_chars.len() as f64
    }
}

const OTSL_CELL_TOKENS: [&str; 5] = ["<ecel>", "<fcel>", "<xcel>", "<lcel>", "<ucel>"];

#[derive(Debug, Clone, PartialEq, Eq)]
enum OtslPart {
    CellStart(&'static str),
    RowEnd,
    Text(String),
}

fn tokenize_otsl(input: &str) -> Vec<OtslPart> {
    let canonical = canonical_text(input);
    let mut parts = Vec::new();
    let mut rest = canonical.as_str();
    while !rest.is_empty() {
        let mut next: Option<(usize, &'static str, OtslPart)> = None;
        for token in OTSL_CELL_TOKENS {
            if let Some(position) = rest.find(token)
                && next.as_ref().is_none_or(|(best, _, _)| position < *best)
            {
                next = Some((position, token, OtslPart::CellStart(token)));
            }
        }
        if let Some(position) = rest.find("<nl>")
            && next.as_ref().is_none_or(|(best, _, _)| position < *best)
        {
            next = Some((position, "<nl>", OtslPart::RowEnd));
        }
        match next {
            Some((position, token, part)) => {
                if position > 0 {
                    parts.push(OtslPart::Text(rest[..position].to_owned()));
                }
                parts.push(part);
                rest = &rest[position + token.len()..];
            }
            None => {
                parts.push(OtslPart::Text(rest.to_owned()));
                break;
            }
        }
    }
    parts
}

fn otsl_grid_shape(parts: &[OtslPart]) -> (usize, usize) {
    let mut rows = 0usize;
    let mut columns = 0usize;
    let mut current_columns = 0usize;
    for part in parts {
        match part {
            OtslPart::CellStart(_) => current_columns += 1,
            OtslPart::RowEnd => {
                rows += 1;
                columns = columns.max(current_columns);
                current_columns = 0;
            }
            OtslPart::Text(_) => {}
        }
    }
    if current_columns > 0 {
        rows += 1;
        columns = columns.max(current_columns);
    }
    (rows, columns)
}

fn otsl_structure_edits(reference: &str, hypothesis: &str) -> usize {
    fn shape(part: &OtslPart) -> Option<char> {
        match part {
            OtslPart::CellStart(token) => Some(match *token {
                "<ecel>" => 'e',
                "<fcel>" => 'f',
                "<xcel>" => 'x',
                "<lcel>" => 'l',
                "<ucel>" => 'u',
                _ => '?',
            }),
            OtslPart::RowEnd => Some('n'),
            OtslPart::Text(_) => None,
        }
    }
    let reference: Vec<char> = tokenize_otsl(reference).iter().filter_map(shape).collect();
    let hypothesis: Vec<char> = tokenize_otsl(hypothesis).iter().filter_map(shape).collect();
    levenshtein_chars(&reference, &hypothesis)
}

const IMAGE_PLACEHOLDER_ID: u32 = 100_295;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Task {
    Ocr,
    Table,
    Formula,
    Chart,
    Spotting,
    Seal,
}

impl Task {
    const ALL: [Task; 6] = [
        Task::Ocr,
        Task::Table,
        Task::Formula,
        Task::Chart,
        Task::Spotting,
        Task::Seal,
    ];

    fn prompt_text(self) -> &'static str {
        match self {
            Self::Ocr => "OCR:",
            Self::Table => "Table Recognition:",
            Self::Formula => "Formula Recognition:",
            Self::Chart => "Chart Recognition:",
            Self::Spotting => "Spotting:",
            Self::Seal => "Seal Recognition:",
        }
    }

    fn reference_ids(self) -> &'static [u32] {
        match self {
            Self::Ocr => &[
                100273, 2969, 93963, 93919, 101305, 100295, 101306, 93972, 2497, 93963, 23, 92267,
                93963, 23,
            ],
            Self::Table => &[
                100273, 2969, 93963, 93919, 101305, 100295, 101306, 2567, 93514, 93963, 23, 92267,
                93963, 23,
            ],
            Self::Formula => &[
                100273, 2969, 93963, 93919, 101305, 100295, 101306, 59352, 93514, 93963, 23, 92267,
                93963, 23,
            ],
            Self::Chart => &[
                100273, 2969, 93963, 93919, 101305, 100295, 101306, 17720, 93514, 93963, 23, 92267,
                93963, 23,
            ],
            Self::Spotting => &[
                100273, 2969, 93963, 93919, 101305, 100295, 101306, 4844, 31422, 93963, 23, 92267,
                93963, 23,
            ],
            Self::Seal => &[
                100273, 2969, 93963, 93919, 101305, 100295, 101306, 1244, 286, 93514, 93963, 23,
                92267, 93963, 23,
            ],
        }
    }

    fn expected_text_tokens(self) -> usize {
        match self {
            Self::Seal => 14,
            _ => 13,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct TokenMismatch {
    index: usize,
    expected: Option<u32>,
    actual: Option<u32>,
}

/// Exact reference prompt-token parity check (excluding the variable expanded
/// visual placeholder run `V x 100295`, represented here by the single
/// unexpanded placeholder ID at index 5).
fn check_prompt_tokens(task: Task, actual: &[u32]) -> Result<(), TokenMismatch> {
    let expected = task.reference_ids();
    for index in 0..expected.len().max(actual.len()) {
        let want = expected.get(index).copied();
        let got = actual.get(index).copied();
        if want != got {
            return Err(TokenMismatch {
                index,
                expected: want,
                actual: got,
            });
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Category {
    DenseText,
    Table,
    Formula,
    Chart,
    RotatedSkewed,
}

const REQUIRED_CATEGORIES: [Category; 5] = [
    Category::DenseText,
    Category::Table,
    Category::Formula,
    Category::Chart,
    Category::RotatedSkewed,
];

#[derive(Debug, Clone)]
struct CaseMeta {
    id: String,
    category: Category,
    task: Task,
    rotation_deg: f32,
    skew_deg: f32,
    source_sha256: String,
    reference_present: bool,
}

fn validate_manifest(cases: &[CaseMeta], require_references: bool) -> Result<(), String> {
    let mut ids = HashSet::new();
    let mut categories = HashSet::new();
    for case in cases {
        if require_references && !case.reference_present {
            return Err(format!("{}: reference output is pending", case.id));
        }
        if case.id.is_empty() || !ids.insert(case.id.as_str()) {
            return Err("duplicate or empty fixture id".to_owned());
        }
        if case.source_sha256.len() != 64
            || !case.source_sha256.chars().all(|ch| ch.is_ascii_hexdigit())
        {
            return Err(format!(
                "{}: source_sha256 must be 64 hex characters",
                case.id
            ));
        }
        if !case.rotation_deg.is_finite() || !case.skew_deg.is_finite() {
            return Err(format!("{}: transform angles must be finite", case.id));
        }
        if case.category == Category::RotatedSkewed
            && case.rotation_deg == 0.0
            && case.skew_deg == 0.0
        {
            return Err(format!(
                "{}: rotated_skewed case cannot have zero rotation and zero skew",
                case.id
            ));
        }
        if (case.category == Category::Table) != (case.task == Task::Table) {
            return Err(format!("{}: table category must use table task", case.id));
        }
        if case.category == Category::Formula && case.task != Task::Formula {
            return Err(format!(
                "{}: formula category must use formula task",
                case.id
            ));
        }
        categories.insert(case.category);
    }
    for required in REQUIRED_CATEGORIES {
        if !categories.contains(&required) {
            return Err(format!("missing required fixture category: {required:?}"));
        }
    }
    Ok(())
}

#[test]
fn canonical_normalization_and_edit_metrics() {
    assert_eq!(canonical_text("a  \r\nb\t\r\nc"), "a\nb\nc");
    assert_eq!(canonical_text("  keep leading  "), "  keep leading");

    assert_eq!(levenshtein("kitten", "sitting"), 3);
    assert_eq!(levenshtein("café", "cafe"), 1);
    assert_eq!(levenshtein("", ""), 0);
    assert_eq!(levenshtein("abc", ""), 3);

    assert_eq!(cer("hello world", "helo world"), 1.0 / 11.0);
    assert_eq!(cer("same", "same"), 0.0);
    assert_eq!(cer("", ""), 0.0);
    assert_eq!(cer("", "x"), 1.0);

    assert_eq!(wer("the quick brown fox", "the quik brown fox"), 0.25);
    assert_eq!(wer("one\ntwo", "one  two"), 0.0);
    assert_eq!(wer("", "extra"), 1.0);
    // Formula spacing is significant in raw text edit distance.
    assert_eq!(levenshtein("x^2 + y^2 = z^2", "x^2+y^2=z^2"), 4);
}

#[test]
fn otsl_structure_and_grid_checks() {
    let reference = "<fcel>A<fcel>B<nl><fcel>C<ecel><nl>";
    let same = "<fcel>A<fcel>B<nl><fcel>C<ecel><nl>";
    let changed = "<fcel>A<ucel>B<nl><fcel>C<ecel><nl>";
    let shape_changed = "<fcel>A<fcel>B<fcel>C<nl><fcel>C<ecel><nl>";

    let parts = tokenize_otsl(reference);
    assert_eq!(otsl_grid_shape(&parts), (2, 2));
    assert_eq!(otsl_structure_edits(reference, same), 0);
    assert_eq!(otsl_structure_edits(reference, changed), 1);
    assert_eq!(otsl_structure_edits(reference, shape_changed), 1);
    assert_eq!(otsl_grid_shape(&tokenize_otsl(shape_changed)), (2, 3));

    // Every structural token has a distinct shape character.
    let structural = tokenize_otsl("<ecel><fcel><xcel><lcel><ucel><nl>");
    let shapes: Vec<char> = structural
        .iter()
        .map(|part| match part {
            OtslPart::CellStart("<ecel>") => 'e',
            OtslPart::CellStart("<fcel>") => 'f',
            OtslPart::CellStart("<xcel>") => 'x',
            OtslPart::CellStart("<lcel>") => 'l',
            OtslPart::CellStart("<ucel>") => 'u',
            OtslPart::RowEnd => 'n',
            _ => '?',
        })
        .collect();
    assert_eq!(shapes, vec!['e', 'f', 'x', 'l', 'u', 'n']);
}

#[test]
fn reference_prompt_token_manifest_and_mismatch_reporting() {
    for task in Task::ALL {
        let ids = task.reference_ids();
        assert_eq!(check_prompt_tokens(task, ids), Ok(()));
        let non_image = ids.len() - 1;
        assert_eq!(non_image, task.expected_text_tokens(), "{task:?}");
        assert_eq!(
            ids.iter().filter(|id| **id == IMAGE_PLACEHOLDER_ID).count(),
            1
        );
        let placeholder_index = ids
            .iter()
            .position(|id| *id == IMAGE_PLACEHOLDER_ID)
            .expect("placeholder");
        assert_eq!(placeholder_index, 5);
        assert_eq!(ids[4], 101_305);
        assert_eq!(ids[6], 101_306);
        assert_eq!(ids[0], 100_273);
        assert_eq!(*ids.last().expect("last"), 23);
        assert!(!task.prompt_text().is_empty());
    }
    let mut mutated = Task::Ocr.reference_ids().to_vec();
    mutated[7] ^= 1;
    assert_eq!(
        check_prompt_tokens(Task::Ocr, &mutated),
        Err(TokenMismatch {
            index: 7,
            expected: Task::Ocr.reference_ids()[7].into(),
            actual: mutated[7].into(),
        })
    );
    let mut truncated = Task::Table.reference_ids().to_vec();
    truncated.pop();
    assert!(matches!(
        check_prompt_tokens(Task::Table, &truncated),
        Err(TokenMismatch {
            expected: Some(_),
            actual: None,
            ..
        })
    ));
    let mut extended = Task::Seal.reference_ids().to_vec();
    extended.push(5);
    assert!(matches!(
        check_prompt_tokens(Task::Seal, &extended),
        Err(TokenMismatch {
            expected: None,
            actual: Some(5),
            ..
        })
    ));
}

#[test]
fn parity_manifest_requires_all_categories_and_strict_metadata() {
    let hash = "a".repeat(64);
    let base = |id: &str, category: Category, task: Task| CaseMeta {
        id: id.to_owned(),
        category,
        task,
        rotation_deg: 0.0,
        skew_deg: 0.0,
        source_sha256: hash.clone(),
        reference_present: false,
    };
    let mut cases = vec![
        base("dense-1", Category::DenseText, Task::Ocr),
        base("table-1", Category::Table, Task::Table),
        base("formula-1", Category::Formula, Task::Formula),
        base("chart-1", Category::Chart, Task::Chart),
        CaseMeta {
            rotation_deg: -5.0,
            skew_deg: 2.0,
            ..base("skew-1", Category::RotatedSkewed, Task::Ocr)
        },
    ];
    assert_eq!(validate_manifest(&cases, false), Ok(()));
    assert!(
        validate_manifest(&cases, true)
            .expect_err("pending references")
            .contains("pending")
    );
    cases.pop();
    assert!(
        validate_manifest(&cases, false)
            .expect_err("missing rotated category")
            .contains("RotatedSkewed")
    );
    cases.push(CaseMeta {
        rotation_deg: 0.0,
        skew_deg: 0.0,
        ..base("skew-1", Category::RotatedSkewed, Task::Ocr)
    });
    assert!(
        validate_manifest(&cases, false)
            .expect_err("zero transform")
            .contains("zero rotation")
    );
    let mut missing_category = vec![
        base("dense-1", Category::DenseText, Task::Ocr),
        base("table-1", Category::Table, Task::Table),
        base("formula-1", Category::Formula, Task::Formula),
        base("chart-1", Category::Chart, Task::Chart),
    ];
    assert!(
        validate_manifest(&missing_category, false)
            .expect_err("missing category")
            .contains("RotatedSkewed")
    );
    missing_category.push(CaseMeta {
        rotation_deg: 90.0,
        ..base("skew-1", Category::RotatedSkewed, Task::Ocr)
    });
    let duplicate = CaseMeta {
        rotation_deg: 10.0,
        ..base("dense-1", Category::RotatedSkewed, Task::Ocr)
    };
    missing_category.push(duplicate);
    assert!(
        validate_manifest(&missing_category, false)
            .expect_err("duplicate id")
            .contains("duplicate")
    );
    missing_category.pop();
    missing_category[0].source_sha256 = "not-a-sha".to_owned();
    assert!(
        validate_manifest(&missing_category, false)
            .expect_err("bad sha")
            .contains("source_sha256")
    );
    missing_category[0].source_sha256 = "a".repeat(64);
    missing_category[1].task = Task::Ocr;
    assert!(
        validate_manifest(&missing_category, false)
            .expect_err("table task mismatch")
            .contains("table task")
    );
}
