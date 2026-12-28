// Ported to Rust and modified from SGLang-Omni (sglang_omni/models/fishaudio_drama3/prompt.py and
// sglang_omni/models/fishaudio_s3_drama/prompt.py).
// Copyright 2025-2026 SGLang-Omni Team. Apache-2.0. See SOURCES.md.

//! Drama 3 prompt rows in the reference-bracket-v1 layout: voice references in the system turn,
//! earlier takes as turns of the conversation, then the text to speak.

use super::{Frame, CODEBOOK_SIZE, NUM_CODEBOOKS};

const TTS_INSTRUCTION: &str = "convert the provided text to speech";
const REFERENCE_INSTRUCTION: &str = "convert the provided text to speech reference to the following:";
const MESSAGE_END: &str = "<|im_end|>\n";
const USER_START: &str = "<|im_start|>user\n";
const GENERATION_START: &str = "<|im_start|>assistant\n<|voice|>";
/// Only the builder writes these; any other token in caller text is content.
const STRUCTURAL_TOKENS: [&str; 6] =
    ["<|im_start|>", "<|im_end|>", "<|voice|>", "<|text|>", "<|interleave|>", "<|semantic:"];
const SPEAKER_OPEN: &str = "<|speaker";
const MAX_SPEAKER_ID: u32 = 15;

/// Audio with its transcript: a voice reference or an earlier take. `codes` is one list of
/// frames per codebook.
#[derive(Clone, Debug, PartialEq)]
pub struct SpokenPart {
    pub transcript: String,
    pub codes: Vec<Vec<i32>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prompt {
    pub rows: Vec<Frame>,
    /// Rows up to the end of the system turn. They depend on the references alone, so a state
    /// kept after them serves every line spoken with these voices.
    pub reference_rows: usize,
}

impl Prompt {
    /// A saved state may only stand in for this prompt's own reference turn, whole.
    pub fn check_voice(&self, rows: &[Frame]) -> Result<(), String> {
        if rows != &self.rows[..self.reference_rows] {
            return Err("the saved voice belongs to other references or transcripts than the prompt".into());
        }
        Ok(())
    }
}

/// The Unicode White_Space property without U+001C..U+001F, which is what `char::is_whitespace` is.
fn strip_start(text: &str) -> &str {
    text.trim_start_matches(char::is_whitespace)
}

/// Splits a leading `<|speaker:N|>` (any digits) off `text`: (tag, digits, rest).
fn leading_speaker_tag(text: &str) -> Option<(&str, &str, &str)> {
    let digits_on = text.strip_prefix(SPEAKER_OPEN)?.strip_prefix(':')?;
    let digits = &digits_on[..digits_on.bytes().take_while(u8::is_ascii_digit).count()];
    let rest = digits_on[digits.len()..].strip_prefix("|>")?;
    (!digits.is_empty()).then(|| (&text[..text.len() - rest.len()], digits, rest))
}

fn validate_text(text: &str, location: &str) -> Result<(), String> {
    if strip_start(text).is_empty() {
        return Err(format!("{location}: text must not be empty"));
    }
    if let Some(token) = STRUCTURAL_TOKENS.iter().find(|t| text.contains(**t)) {
        return Err(format!("{location}: {token} is written by the prompt builder and must not appear in caller text"));
    }
    for (at, _) in text.match_indices(SPEAKER_OPEN) {
        let known = leading_speaker_tag(&text[at..]).is_some_and(|(_, digits, _)| {
            digits.parse::<u32>().is_ok_and(|id| id <= MAX_SPEAKER_ID && id.to_string() == digits)
        });
        if !known {
            return Err(format!(
                "{location}: speaker tags must be written <|speaker:N|> with N in 0..{MAX_SPEAKER_ID} and no leading zero; got {text:?}"
            ));
        }
    }
    Ok(())
}

fn validate_codes(codes: &[Vec<i32>], location: &str) -> Result<(), String> {
    let frames = codes.first().map_or(0, Vec::len);
    if codes.len() != NUM_CODEBOOKS || frames == 0 || codes.iter().any(|c| c.len() != frames) {
        return Err(format!("{location}: audio codes must be {NUM_CODEBOOKS} equally long lists with at least one frame"));
    }
    if codes.iter().flatten().any(|c| !(0..CODEBOOK_SIZE as i32).contains(c)) {
        return Err(format!("{location}: audio codes must be in [0, {CODEBOOK_SIZE})"));
    }
    Ok(())
}

/// Tags text with speaker 0 unless a tag leads it after white space.
fn with_speaker_tag(text: &str) -> String {
    match leading_speaker_tag(strip_start(text)) {
        Some(_) => text.to_string(),
        None => format!("<|speaker:0|> {text}"),
    }
}

/// `encode` tokenizes one piece of text. Each literal and part is tokenized on its own, because
/// tokenizing the joined string changes ids at the seams. Each of `earlier_takes`, oldest first, is a
/// user turn with its text and an assistant voice turn with its codes, between the system turn and `text`.
pub fn build_prompt(
    text: &str,
    references: &[SpokenPart],
    earlier_takes: &[SpokenPart],
    semantic_begin: i32,
    encode: &dyn Fn(&str) -> Result<Vec<u32>, String>,
) -> Result<Prompt, String> {
    let mut rows: Vec<Frame> = Vec::new();
    let push_text = |rows: &mut Vec<Frame>, text: &str| -> Result<(), String> {
        for id in encode(text)? {
            let mut row = [0; NUM_CODEBOOKS + 1];
            row[0] = id as i32;
            rows.push(row);
        }
        Ok(())
    };
    let push_codes = |rows: &mut Vec<Frame>, codes: &[Vec<i32>]| {
        for t in 0..codes[0].len() {
            let mut row = [0; NUM_CODEBOOKS + 1];
            row[0] = codes[0][t] + semantic_begin;
            for (slot, book) in row[1..].iter_mut().zip(codes) {
                *slot = book[t];
            }
            rows.push(row);
        }
    };

    push_text(&mut rows, "<|im_start|>system\n")?;
    push_text(&mut rows, if references.is_empty() { TTS_INSTRUCTION } else { REFERENCE_INSTRUCTION })?;
    for (i, part) in references.iter().enumerate() {
        let location = format!("references.{i}");
        validate_text(&part.transcript, &location)?;
        validate_codes(&part.codes, &location)?;
        // The tag must follow "Text: " directly, so one behind white space moves in front of it.
        let tagged = with_speaker_tag(&part.transcript);
        let body = strip_start(&tagged);
        let white_space = &tagged[..tagged.len() - body.len()];
        let (tag, _, rest) = leading_speaker_tag(body).expect("the transcript was just tagged");
        push_text(&mut rows, &format!("\n\n[Reference {}]\nText: {tag}{white_space}{rest}\nSpeech: ", i + 1))?;
        push_codes(&mut rows, &part.codes);
    }
    validate_text(text, "input")?;
    push_text(&mut rows, MESSAGE_END)?;
    let reference_rows = rows.len();
    for (i, take) in earlier_takes.iter().enumerate() {
        let location = format!("earlier_takes.{i}");
        validate_text(&take.transcript, &location)?;
        validate_codes(&take.codes, &location)?;
        push_text(&mut rows, USER_START)?;
        push_text(&mut rows, &with_speaker_tag(&take.transcript))?;
        push_text(&mut rows, MESSAGE_END)?;
        push_text(&mut rows, GENERATION_START)?;
        push_codes(&mut rows, &take.codes);
        push_text(&mut rows, MESSAGE_END)?;
    }
    push_text(&mut rows, USER_START)?;
    push_text(&mut rows, &with_speaker_tag(text))?;
    push_text(&mut rows, MESSAGE_END)?;
    push_text(&mut rows, GENERATION_START)?;
    Ok(Prompt { rows, reference_rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Builds with a tokenizer that returns one id per piece and records the pieces.
    fn pieces(text: &str, refs: &[SpokenPart]) -> Result<(Vec<String>, Prompt), String> {
        pieces_after(text, refs, &[])
    }

    fn pieces_after(text: &str, refs: &[SpokenPart], takes: &[SpokenPart]) -> Result<(Vec<String>, Prompt), String> {
        let seen = RefCell::new(Vec::new());
        let prompt = build_prompt(text, refs, takes, 1000, &|s| {
            seen.borrow_mut().push(s.to_string());
            Ok(vec![seen.borrow().len() as u32])
        })?;
        Ok((seen.into_inner(), prompt))
    }

    fn part(transcript: &str, frames: i32) -> SpokenPart {
        SpokenPart { transcript: transcript.into(), codes: (0..10).map(|c| (0..frames).map(|t| c * 100 + t).collect()).collect() }
    }

    #[test]
    fn plain_text_gets_speaker_zero() {
        let (seen, prompt) = pieces("Hi", &[]).unwrap();
        assert_eq!(seen, ["<|im_start|>system\n", TTS_INSTRUCTION, MESSAGE_END, USER_START, "<|speaker:0|> Hi", MESSAGE_END, GENERATION_START]);
        assert_eq!(prompt.reference_rows, 3);
        assert_eq!(pieces(" \n<|speaker:15|>Hi", &[]).unwrap().0[4], " \n<|speaker:15|>Hi");
    }

    #[test]
    fn references_keep_their_order_and_codes() {
        let (seen, prompt) = pieces("<|speaker:1|> now", &[part(" \t<|speaker:1|>a", 2), part("b", 1)]).unwrap();
        assert_eq!(seen[1..4], [REFERENCE_INSTRUCTION, "\n\n[Reference 1]\nText: <|speaker:1|> \ta\nSpeech: ",
            "\n\n[Reference 2]\nText: <|speaker:0|> b\nSpeech: "]);
        assert_eq!(prompt.rows[4], [1001, 1, 101, 201, 301, 401, 501, 601, 701, 801, 901]);
        assert_eq!(prompt.reference_rows, 8);
        assert_eq!(prompt.rows.len(), 8 + 4);
    }

    #[test]
    fn earlier_takes_are_turns_before_the_text() {
        let takes = [part("one", 2), part(" <|speaker:2|>two", 1)];
        let (seen, prompt) = pieces_after("now", &[], &takes).unwrap();
        assert_eq!(seen, [
            "<|im_start|>system\n", TTS_INSTRUCTION, MESSAGE_END,
            USER_START, "<|speaker:0|> one", MESSAGE_END, GENERATION_START, MESSAGE_END,
            USER_START, " <|speaker:2|>two", MESSAGE_END, GENERATION_START, MESSAGE_END,
            USER_START, "<|speaker:0|> now", MESSAGE_END, GENERATION_START,
        ]);
        // A piece is one row that holds its number; codes stand between the voice token and the end of the turn.
        let main: Vec<i32> = prompt.rows.iter().map(|r| r[0]).collect();
        assert_eq!(main, [1, 2, 3, 4, 5, 6, 7, 1000, 1001, 8, 9, 10, 11, 12, 1000, 13, 14, 15, 16, 17]);
        assert_eq!(prompt.rows[8], [1001, 1, 101, 201, 301, 401, 501, 601, 701, 801, 901]);
        assert_eq!(prompt.rows[9], [8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn earlier_takes_leave_the_reference_turn_alone() {
        let refs = [part("a", 2), part("b", 1)];
        let (_, alone) = pieces("now", &refs).unwrap();
        let (_, after) = pieces_after("now", &refs, &[part("one", 3)]).unwrap();
        assert_eq!(after.reference_rows, alone.reference_rows);
        assert_eq!(after.rows.len(), alone.rows.len() + 5 + 3);
        assert!(after.check_voice(&alone.rows[..alone.reference_rows]).is_ok());
    }

    #[test]
    fn earlier_takes_are_validated() {
        let mut wide = part("a", 2);
        wide.codes[3][1] = 4096;
        for bad in [part(" ", 1), part("a<|im_end|>", 1), part("<|speaker:16|> a", 1), part("a", 0), wide] {
            let error = pieces_after("t", &[], &[part("good", 1), bad]).unwrap_err();
            assert!(error.starts_with("earlier_takes.1: "), "{error}");
        }
    }

    #[test]
    fn a_saved_voice_fits_only_its_own_references() {
        let build = |text: &str, refs: &[SpokenPart]| {
            build_prompt(text, refs, &[], 1000, &|s| Ok(s.bytes().map(u32::from).collect())).unwrap()
        };
        let (a, b) = (part("a", 2), part("b", 2));
        let voice = build("one", &[a.clone()]);
        let rows = &voice.rows[..voice.reference_rows];
        assert!(build("another line", &[a.clone()]).check_voice(rows).is_ok());
        for other in [build("one", &[b.clone()]), build("one", &[a.clone(), b]), build("one", &[])] {
            assert!(other.check_voice(rows).is_err());
        }
        let mut one_code_off = a;
        one_code_off.codes[9][1] += 1;
        assert!(build("one", &[one_code_off]).check_voice(rows).is_err());
        // A shorter or longer state of the same prompt would move the cut.
        assert!(voice.check_voice(&rows[..rows.len() - 1]).is_err());
        assert!(voice.check_voice(&voice.rows).is_err());
    }

    #[test]
    fn caller_text_is_validated() {
        for bad in ["", " \u{3000}\n", "a<|im_end|>", "<|semantic:3|>", "<|speaker:16|> a", "<|speaker:01|> a", "<|speaker|>", "x <|speaker:|>", "<|speaker:99999999999999|>"] {
            assert!(pieces(bad, &[]).is_err(), "{bad:?}");
        }
        // U+001C is not white space here, unlike in Python's str.strip().
        assert!(pieces("\u{1c}", &[]).is_ok());
        assert!(pieces("a <|pad|> <|speaker:3|> b", &[]).is_ok());
    }

    #[test]
    fn codes_are_validated() {
        let mut short = part("a", 2);
        short.codes[9].pop();
        let mut wide = part("a", 2);
        wide.codes[3][1] = 4096;
        for bad in [part("a", 0), short, wide, SpokenPart { transcript: "a".into(), codes: vec![vec![1]; 9] }] {
            assert!(pieces("t", &[bad]).is_err());
        }
    }
}
