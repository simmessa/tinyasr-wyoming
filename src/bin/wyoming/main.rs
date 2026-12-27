//! tinyasr as a Wyoming ASR server: speech-to-text for Home Assistant voice satellites and any other
//! Wyoming client, over TCP.
//!
//! The wire protocol is the one of rhasspy/wyoming (JSONL header + optional data blob + optional PCM payload):
//! `describe` -> `info`, `transcribe` + `audio-start` / `audio-chunk`* / `audio-stop` -> `transcript`.
//! With a known language the audio runs through a live [`tinyasr::Session`], so partial text streams out as
//! `transcript-start` / `transcript-chunk` events while the speaker talks, and the final `transcript` +
//! `transcript-stop` close the utterance. Without one, tinylid (`--lid`) picks it from the first seconds of
//! speech; with neither, the utterance is refused with an `error` event.
//!
//! Run it with:
//!
//! ```text
//! wyoming --model models/en-es-it-pt.tzf.gz --vad models/silero_vad.onnx.gz \
//!         [--lid models/tinylid.bin.gz] [--para models/tinypar.tpar.gz] [--listen 0.0.0.0:10300]
//! ```

mod audio;
mod gunzip;
mod json;
mod wire;

use json::Json;
use std::io::{BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tinyasr::lid::Model as Lid;
use tinyasr::{DEFAULT_BEAM, DEFAULT_CONTEXT_SCORE, Event, Models, Options, Session, Transcription, Word};

/// What every connection shares: the loaded models and the server's settings.
struct Ctx {
    models: Models,
    lid: Option<Lid>,
    /// The prebuilt `info` event (header line + data), answered to every `describe`.
    info_event: Vec<u8>,
    /// The language to use when the client does not ask for one.
    lang_default: Option<String>,
    beam: usize,
}

/// One utterance in flight (between `audio-start` and `audio-stop`).
struct Utter<'m> {
    conv: audio::Converter,
    /// The live session, once the language is known (given at `audio-start`, or found by tinylid mid-utterance).
    session: Option<Session<'m>>,
    /// Words frozen so far (`Commit` / `Replace` events).
    committed: Vec<Word>,
    /// The not-final words of the last `Partial` (the re-decoded open sentence + the streaming tail).
    open: Vec<Word>,
    tail: Vec<Word>,
    /// The text of the last `transcript-chunk` sent (chunks replace each other; send only on change).
    last_text: String,
    /// Whether `transcript-start` went out.
    started: bool,
    /// An `error` was already reported for this utterance: drop its audio and answer nothing at its end.
    broken: bool,
    /// Audio heard before the session existed (for tinylid and the batch pass at the end).
    buf: Vec<f32>,
    /// How much of `buf` tinylid has already been asked about.
    lid_checked: usize,
    /// `transcript_names` + `transcript_terms` of the `transcribe` that started this utterance.
    terms: Vec<String>,
}

/// Samples of new audio between two tinylid attempts while the language is unknown.
const LID_STEP: usize = 16_000; // 1 s
/// Audio heard before the first tinylid attempt (less is too little to trust).
const LID_FIRST: usize = 32_000; // 2 s

fn main() {
    if let Err(e) = run() {
        eprintln!("wyoming: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model: Option<PathBuf> = None;
    let mut vad: Option<PathBuf> = None;
    let mut lid_path: Option<PathBuf> = None;
    let mut para_path: Option<PathBuf> = None;
    let mut listen = "0.0.0.0:10300".to_string();
    let mut lang_default: Option<String> = None;
    let mut threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
    let mut beam = DEFAULT_BEAM;
    let mut name = "tinyasr".to_string();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let v = |i: &mut usize, flag: &str| -> Result<String, String> {
            // --flag value or --flag=value
            if let Some((f, val)) = args[*i].split_once('=') {
                if f == flag {
                    return Ok(val.to_string());
                }
            }
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| format!("{flag} needs a value"))
        };
        match a {
            "-h" | "--help" => {
                print!("{}", usage());
                return Ok(());
            }
            "--model" => model = Some(v(&mut i, "--model")?.into()),
            "--vad" => vad = Some(v(&mut i, "--vad")?.into()),
            "--lid" => lid_path = Some(v(&mut i, "--lid")?.into()),
            "--para" => para_path = Some(v(&mut i, "--para")?.into()),
            "--listen" => listen = v(&mut i, "--listen")?,
            "--uri" => listen = v(&mut i, "--uri")?.trim_start_matches("tcp://").to_string(),
            "--lang" => lang_default = Some(v(&mut i, "--lang")?),
            "--threads" => threads = v(&mut i, "--threads")?.parse().map_err(|_| "--threads: not a number")?,
            "--beam" => beam = v(&mut i, "--beam")?.parse().map_err(|_| "--beam: not a number")?,
            "--name" => name = v(&mut i, "--name")?,
            other => return Err(format!("unknown argument {other} (see --help)")),
        }
        i += 1;
    }
    let model = model.ok_or("--model is required (the recognizer .tzf or .tzf.gz)")?;
    let vad = vad.ok_or("--vad is required (silero_vad.onnx or .onnx.gz)")?;

    // The models, .gz or not.
    let asr_bytes = read_model(&model)?;
    let vad_bytes = read_model(&vad)?;
    let mut models = Models::load(tinyasr::Files { asr: &asr_bytes, vad: &vad_bytes }).map_err(str_err)?;
    models.set_threads(threads);
    if let Some(p) = &para_path {
        models.set_para(Some(&read_model(p)?)).map_err(str_err)?;
    }
    let lid = match &lid_path {
        Some(p) => {
            let mut m = Lid::from_bytes(&read_model(p)?).map_err(str_err)?;
            m.set_vad(&vad_bytes).map_err(str_err)?;
            Some(m)
        }
        None => None,
    };

    let langs_str = models.langs().join(", ");
    let info_event = info_event(&name, &model, &models.langs());
    let ctx = Arc::new(Ctx { models, lid, info_event, lang_default, beam });

    let listener = TcpListener::bind(&listen).map_err(|e| format!("{listen}: {e}"))?;
    eprintln!("tinyasr wyoming asr on {listen}");
    eprintln!("  model: {} ({langs_str})", model.display());
    if ctx.lid.is_some() {
        eprintln!("  language detection: on (a client that gives no language: tinylid picks it)");
    }
    eprintln!("  threads: {threads}, beam: {beam}");

    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                stream.set_nodelay(true).ok();
                let ctx = Arc::clone(&ctx);
                std::thread::spawn(move || handle_conn(stream, ctx));
            }
            Err(e) => eprintln!("wyoming: accept: {e}"),
        }
    }
    Ok(())
}

fn usage() -> String {
    format!(
        "\
tinyasr v{} - a Wyoming speech-to-text server (protocol {}, see rhasspy/wyoming)

usage: wyoming --model MODEL --vad VAD [options]

required:
  --model PATH    recognizer model (.tzf or .tzf.gz)
  --vad PATH      Silero VAD model (.onnx or .onnx.gz)
options:
  --lid PATH      tinylid model (.bin or .bin.gz): detect the language when the
                  client does not give one (no language in transcribe, or auto)
  --para PATH     tinypar model (.tpar or .tpar.gz): paragraph formatting
  --listen ADDR   address to listen on (default 0.0.0.0:10300)
  --uri URI       same as --listen; tcp://host:port is accepted
  --lang CODE     language to use when the client does not ask for one
  --threads N     decoder threads (default: CPU threads, at most 8)
  --beam N        beam width of the decoding (default {DEFAULT_BEAM}, 1: fastest)
  --name NAME     program name reported in info (default tinyasr)
  -h, --help      this help

The models may be given as they ship (.gz): they are inflated in memory at start.
",
        tinyasr::version(),
        wire::PROTOCOL_VERSION
    )
}

/// Read a model file, inflating it when it is gzip (the models ship as .tzf.gz and friends).
fn read_model(path: &Path) -> Result<Vec<u8>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if gunzip::is_gzip(&bytes) {
        gunzip::gunzip(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    } else {
        Ok(bytes)
    }
}

fn str_err(e: &'static str) -> String {
    e.to_string()
}

/// The `info` event answering `describe`: one ASR program with the loaded model and its languages.
fn info_event(program: &str, model: &Path, langs: &[&str]) -> Vec<u8> {
    let stem = model
        .file_stem()
        .map_or_else(|| model.display().to_string(), |s| s.to_string_lossy().into_owned());
    let attribution = Json::Obj(vec![
        ("name".into(), Json::Str("tinyasr".into())),
        ("url".into(), Json::Str("https://github.com/dkaraush/tinyasr".into())),
    ]);
    let model_json = Json::Obj(vec![
        ("name".into(), Json::Str(stem)),
        ("attribution".into(), attribution.clone()),
        ("installed".into(), Json::Bool(true)),
        (
            "languages".into(),
            Json::Arr(langs.iter().map(|l| Json::Str(l.to_string())).collect()),
        ),
    ]);
    let asr = Json::Obj(vec![
        ("name".into(), Json::Str(program.to_string())),
        ("attribution".into(), attribution),
        ("installed".into(), Json::Bool(true)),
        (
            "description".into(),
            Json::Str(format!("On-device multilingual speech recognition (tinyasr v{})", tinyasr::version())),
        ),
        ("version".into(), Json::Str(tinyasr::version().to_string())),
        ("models".into(), Json::Arr(vec![model_json])),
        // tinyasr streams partial text, and ends sentences with its own end-of-turn head + Silero VAD
        ("supports_transcript_streaming".into(), Json::Bool(true)),
        ("requires_external_vad".into(), Json::Bool(false)),
    ]);
    let data = Json::Obj(vec![
        ("asr".into(), Json::Arr(vec![asr])),
        ("tts".into(), Json::Arr(vec![])),
        ("handle".into(), Json::Arr(vec![])),
        ("intent".into(), Json::Arr(vec![])),
        ("wake".into(), Json::Arr(vec![])),
        ("mic".into(), Json::Arr(vec![])),
        ("snd".into(), Json::Arr(vec![])),
    ]);
    let mut out = Vec::new();
    wire::send(&mut out, "info", Some(&data), &[]).expect("write to Vec");
    out
}

// ---------------------------------------------------------------- one connection

fn handle_conn(stream: TcpStream, ctx: Arc<Ctx>) {
    let Ok(dup) = stream.try_clone() else { return };
    let mut r = BufReader::new(dup);
    let mut w = stream;
    let mut utt: Option<Utter> = None;
    // The language and biasing terms of the last `transcribe` (they apply to the utterances after it).
    let mut want: Option<String> = None;
    let mut terms: Vec<String> = Vec::new();

    while let Some(ev) = wire::read_event(&mut r) {
        match ev.ty.as_str() {
            "describe" => {
                if w.write_all(&ctx.info_event).is_err() || w.flush().is_err() {
                    break;
                }
            }
            "ping" => {
                let text = ev.str("text").map_or(Json::Null, |s| Json::Str(s.to_string()));
                let _ = wire::send_kv(&mut w, "pong", vec![("text", text)]);
            }
            "transcribe" => {
                // "auto" asks for detection: no default, tinylid (or nothing) decides
                want = match ev.str("language").map(str::trim) {
                    Some(s) if s.is_empty() => ctx.lang_default.clone(),
                    Some(s) if s.eq_ignore_ascii_case("auto") => None,
                    Some(s) => Some(s.to_string()),
                    None => ctx.lang_default.clone(),
                };
                let mut t = ev.strs("transcript_names");
                t.extend(ev.strs("transcript_terms"));
                terms = t;
                // vad_sensitivity and context are accepted and ignored: tinyasr's VAD and end-of-turn
                // detection are built in and tuned by the model, and the context object is free-form.
            }
            "audio-start" => {
                let (rate, width, channels) = match (ev.int("rate"), ev.int("width"), ev.int("channels")) {
                    (Some(rate), Some(width), Some(ch)) => (rate as u32, width as u32, ch as u32),
                    _ => {
                        error(&mut w, "audio-start: rate, width and channels are required");
                        continue;
                    }
                };
                match audio::Converter::new(rate, width, channels) {
                    Ok(conv) => utt = Some(new_utt(&ctx, conv, &want, &terms, &mut w)),
                    Err(e) => {
                        error(&mut w, &e);
                        utt = None;
                    }
                }
            }
            "audio-chunk" => {
                // A client may send audio without audio-start (faster-whisper tolerates it too): start one
                // from the chunk's own format.
                if utt.is_none() {
                    let (rate, width, channels) = match (ev.int("rate"), ev.int("width"), ev.int("channels")) {
                        (Some(rate), Some(width), Some(ch)) => (rate as u32, width as u32, ch as u32),
                        _ => (16_000, 2, 1),
                    };
                    if let Ok(conv) = audio::Converter::new(rate, width, channels) {
                        utt = Some(new_utt(&ctx, conv, &want, &terms, &mut w));
                    }
                }
                let Some(u) = utt.as_mut() else { continue };
                if u.broken || ev.payload.is_empty() {
                    continue;
                }
                let x = u.conv.convert(&ev.payload);
                if x.is_empty() {
                    continue;
                }
                if let Some(s) = u.session.as_mut() {
                    if !u.started {
                        u.started = true;
                        let lang = s.lang().to_string();
                        let _ = wire::send_kv(&mut w, "transcript-start", vec![("language", Json::Str(lang))]);
                    }
                    let evs = s.push(&x);
                    apply(u, evs);
                    maybe_chunk(u, &mut w);
                } else {
                    // language unknown yet: keep the audio, and ask tinylid about it now and then
                    u.buf.extend_from_slice(&x);
                    let enough = (u.lid_checked == 0 && u.buf.len() >= LID_FIRST)
                        || (u.lid_checked != 0 && u.buf.len() >= u.lid_checked + LID_STEP);
                    if ctx.lid.is_some() && enough {
                        u.lid_checked = u.buf.len();
                        try_lid(&ctx, u, &mut w);
                    }
                }
            }
            "audio-stop" => {
                let Some(mut u) = utt.take() else { continue };
                if u.broken {
                    continue;
                }
                let mut s = u.session.take();
                if let Some(sess) = s.as_mut() {
                    // freeze everything, then the final text and the end of the stream
                    let evs = sess.finish();
                    apply(&mut u, evs);
                    let text = current_text(&u);
                    let lang = sess.lang().to_string();
                    if !u.started {
                        let _ = wire::send_kv(&mut w, "transcript-start", vec![("language", Json::Str(lang.clone()))]);
                    }
                    // the protocol wants the (backwards compatible) transcript before transcript-stop
                    let _ = wire::send_kv(
                        &mut w,
                        "transcript",
                        vec![("text", Json::Str(text)), ("language", Json::Str(lang))],
                    );
                    let _ = wire::send(&mut w, "transcript-stop", None, &[]);
                } else if !u.buf.is_empty() {
                    // no session: tinylid's last chance, then one batch pass over everything heard
                    let lang = ctx.lid.as_ref().and_then(|lid| {
                        let langs = ctx.models.langs();
                        lid.detect(&u.buf, &langs).map(|(l, _)| l)
                    });
                    match lang {
                        Some(lang) => match batch_text(&ctx, &lang, &u.buf) {
                            Ok(text) => {
                                let _ = wire::send_kv(
                                    &mut w,
                                    "transcript",
                                    vec![("text", Json::Str(text)), ("language", Json::Str(lang))],
                                );
                            }
                            Err(e) => error(&mut w, &e),
                        },
                        None => error(
                            &mut w,
                            "no language: give one in transcribe, pass --lang, or load a tinylid model with --lid",
                        ),
                    }
                } else {
                    let _ = wire::send_kv(&mut w, "transcript", vec![("text", Json::Str(String::new()))]);
                }
            }
            // Everything else (select-program, unknown events) is dropped, as the protocol asks servers to.
            _ => {}
        }
    }
}

/// A fresh utterance: the session starts at once when the language is known.
fn new_utt<'m>(ctx: &'m Ctx, conv: audio::Converter, want: &Option<String>, terms: &[String], w: &mut TcpStream) -> Utter<'m> {
    let mut u = Utter {
        conv,
        session: None,
        committed: Vec::new(),
        open: Vec::new(),
        tail: Vec::new(),
        last_text: String::new(),
        started: false,
        broken: false,
        buf: Vec::new(),
        lid_checked: 0,
        terms: terms.to_vec(),
    };
    let lang = want.clone().or_else(|| ctx.lang_default.clone());
    if let Some(lang) = &lang {
        match start_session(ctx, &lang, terms) {
            Ok(s) => u.session = Some(s),
            Err(e) => {
                error(w, &format!("language {lang:?}: {e}"));
                u.broken = true;
            }
        }
    } else if ctx.lid.is_none() {
        // no language at all: nothing here can recognize the audio
        error(w, "no language: give one in transcribe, pass --lang, or load a tinylid model with --lid");
        u.broken = true;
    }
    u
}

fn start_session<'m>(ctx: &'m Ctx, lang: &str, terms: &[String]) -> Result<Session<'m>, String> {
    let opt = Options { beam: ctx.beam.max(1), ..Default::default() };
    let mut s = Session::new(&ctx.models, lang, opt)?;
    if !terms.is_empty() {
        let phrases: Vec<&str> = terms.iter().map(String::as_str).collect();
        s.set_context_phrases(&phrases, DEFAULT_CONTEXT_SCORE);
    }
    Ok(s)
}

/// Tinylid heard enough of the utterance: pick the language and start the session on everything heard so far.
fn try_lid<'m>(ctx: &'m Ctx, u: &mut Utter<'m>, w: &mut TcpStream) {
    let Some(lid) = &ctx.lid else { return };
    let langs = ctx.models.langs();
    let Some((lang, _p)) = lid.detect(&u.buf, &langs) else { return };
    let Ok(mut s) = start_session(ctx, &lang, &u.terms) else { return };
    let evs = s.push(&u.buf); // replay what was heard while the language was unknown
    u.session = Some(s);
    u.started = true;
    let _ = wire::send_kv(w, "transcript-start", vec![("language", Json::Str(lang))]);
    apply(u, evs);
    maybe_chunk(u, w);
}

/// Fold session events into the utterance's words (as the web demo does).
fn apply(u: &mut Utter, evs: Vec<Event>) {
    for e in evs {
        match e {
            Event::Commit(ws) => {
                u.committed.extend(ws);
                u.open.clear();
                u.tail.clear();
            }
            Event::Replace(ws) => {
                u.committed = ws;
                u.open.clear();
                u.tail.clear();
            }
            Event::Partial { open, tail } => {
                u.open = open;
                u.tail = tail;
            }
            Event::Eou { .. } => {}
        }
    }
}

/// The text shown so far: frozen words, then the not-final ones. A space before each word unless it is
/// joined to the one before (Khmer syllables, Chinese characters).
fn current_text(u: &Utter) -> String {
    let mut s = String::new();
    let mut first = true;
    for w in u.committed.iter().chain(u.open.iter()).chain(u.tail.iter()) {
        if !first && !w.join {
            s.push(' ');
        }
        s.push_str(&w.text);
        first = false;
    }
    s
}

/// Send a `transcript-chunk` when the text changed (chunks replace each other; empty ones are not worth it).
fn maybe_chunk(u: &mut Utter, w: &mut TcpStream) {
    let t = current_text(u);
    if !t.is_empty() && t != u.last_text {
        u.last_text = t.clone();
        let _ = wire::send_kv(w, "transcript-chunk", vec![("text", Json::Str(t))]);
    }
}

/// One batch pass (no live session): the whole audio at once, sentence pieces as they come out.
fn batch_text(ctx: &Ctx, lang: &str, audio: &[f32]) -> Result<String, String> {
    let mut tr = Transcription::new(&ctx.models, lang, ctx.beam.max(1))?;
    tr.push(audio);
    tr.finish();
    let mut s = String::new();
    let mut first = true;
    for words in tr {
        for word in &words {
            if !first && !word.join {
                s.push(' ');
            }
            s.push_str(&word.text);
            first = false;
        }
    }
    Ok(s)
}

fn error(w: &mut TcpStream, text: &str) {
    let _ = wire::send_kv(w, "error", vec![("text", Json::Str(text.to_string()))]);
}
