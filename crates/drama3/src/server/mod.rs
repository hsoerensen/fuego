//! `fuego-drama3 serve`: speech over HTTP.
//!
//! A request is checked completely before it may wait. One thread owns the engine (`worker`) and
//! requests send it lines. Beside it one thread reads clips and one makes sound (`sound`), which goes straight to the
//! request. Logs name no text, clip or voice.
//!
//! What a client can make the server hold is bounded:
//! - connections, and how long they may be idle (`connection`);
//! - bodies on their way, by their bytes together;
//! - requests that are read at the same time (`PARSERS`);
//! - lines, by `slots + queue` places. A complete request takes one, a scene one for each line, and gives it back
//!   when its answer is sent and all work for it has ended, also if the client has left.

mod clips;
mod connection;
mod gather;
mod request;
mod sound;
mod takes;
#[cfg(test)]
mod tests;
mod worker;

use crate::commands::{load_tokenizer, MAX_NEW_FRAMES};
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, StatusCode, Version};
use axum::middleware::{from_fn, from_fn_with_state, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use fuego_drama3::codec::{limited_codes, pcm16, wav_header, wav_pcm16, Clip, ClipEncoder, ClipMode, ClipSamples, Codec, StreamState, SAMPLE_RATE};
use fuego_drama3::{build_prompt, SpokenPart, BatchError, Drama3Batch, Drama3Config, Drama3Runner, Frame, JoinedPrompts, LineId, Prompt, SamplerParams, Snapshot, StepOut, MAX_LINES, NUM_CODEBOOKS};
use fuego_drama3::record::codebooks;
use clips::Clips;
use connection::{pieces, whole, Conn, Connections, Piece};
use request::{Context, Cutting, Delivery, Line};
use serde_json::json;
use sound::{Codes, Decoder};
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use takes::Takes;
use tokio::sync::{mpsc as channel, oneshot, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;
use worker::{Ask, Engine, Finished, Job, Load, Reply, Waits};

/// For a client that sends nothing of its request, or takes nothing of its answer.
const IDLE: Duration = Duration::from_secs(30);
/// Requests read at the same time: each may need several times the memory of its body for a moment.
const PARSERS: usize = 4;
/// What a place needs at most, in bytes: four clips of 30 s, or 95 s of sound in one form while the next is made.
#[cfg(test)]
const PLACE_BYTES: usize = 32 << 20;
/// Saved voices leave after this many minutes without use.
const VOICE_MINUTES: usize = 15;
/// Lines that speak at once while one of them is a stream. More fall behind playback.
const BESIDE_STREAMS: usize = 4;
const RETRY_AFTER_SECONDS: &str = "2";

#[derive(Clone, Debug)]
pub struct ApiError { status: StatusCode, code: &'static str, message: String }

impl ApiError {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self { status, code, message: message.into() }
    }

    fn busy(message: &str) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, "busy", message)
    }

    fn stopped() -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "engine_error", "the engine has stopped")
    }

    fn json(&self) -> serde_json::Value {
        json!({"code": self.code, "message": self.message})
    }

    /// A line without its end is an error, so that nobody takes it for the whole line.
    fn cut(frames: usize) -> Self {
        Self::new(StatusCode::UNPROCESSABLE_ENTITY, "cut", format!("the line was cut at its limit of {frames} frames before the speech ended"))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut r = (self.status, Json(json!({"error": self.json()}))).into_response();
        if self.status == StatusCode::SERVICE_UNAVAILABLE {
            r.headers_mut().insert(header::RETRY_AFTER, header::HeaderValue::from_static(RETRY_AFTER_SECONDS));
        }
        r
    }
}

#[derive(Clone)]
struct Server {
    asks: mpsc::Sender<Ask>,
    places: Arc<Semaphore>,
    all_places: usize,
    bodies: Arc<Semaphore>,
    parsers: Arc<Semaphore>,
    idle: Duration,
    /// Bound to this machine only.
    is_local: bool,
    cx: Arc<Context>,
    load: Arc<Load>,
    slots: usize,
    beside_streams: usize,
    takes: Option<Arc<Takes>>,
}

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1e3
}

/// One accepted request until its answer is complete.
struct Open {
    line: Line,
    streamed: bool,
    from: channel::UnboundedReceiver<Reply>,
    /// Name in the folder of --takes, and the sound so far for it.
    take: Option<(Arc<Takes>, String)>,
    sound: Vec<f32>,
    /// What the model made, once the line is complete.
    frames: Vec<Frame>,
    started: Instant,
    /// After `started`, which is when the engine was asked.
    first_sound: Option<Duration>,
    /// For a place, before the engine began.
    waited: Duration,
    place: Arc<OwnedSemaphorePermit>,
}

impl Open {
    /// The whole sound of a complete line.
    async fn all(&mut self) -> Result<Vec<f32>, ApiError> {
        let mut sound = Vec::new();
        while let Some(piece) = self.next().await? {
            // There is only one, unless the line is streamed.
            if sound.is_empty() { sound = piece } else { sound.extend(piece) }
        }
        Ok(sound)
    }

    /// The next piece of sound, or None when the line is complete.
    async fn next(&mut self) -> Result<Option<Vec<f32>>, ApiError> {
        let mut reply = self.from.recv().await;
        if let Some(Reply::Begins(waited)) = reply {
            self.waited = waited;
            reply = self.from.recv().await;
        }
        match reply {
            Some(Reply::Begins(_)) => unreachable!("a line begins once"),
            Some(Reply::Sound(sound)) => {
                self.first_sound.get_or_insert(self.started.elapsed());
                if self.take.is_some() {
                    self.sound.extend(&sound);
                }
                Ok(Some(sound))
            }
            Some(Reply::Done(made)) => self.complete(*made).await.map(|_| None),
            Some(Reply::Failed(e)) => {
                eprintln!("serve: a line failed after {:.2} s: {}", self.started.elapsed().as_secs_f64(), e.message);
                Err(e)
            }
            None => Err(ApiError::stopped()),
        }
    }

    async fn complete(&mut self, made: Finished) -> Result<(), ApiError> {
        let (frames, ended) = (made.frames.len(), made.ended);
        self.frames.clone_from(&made.frames);
        eprintln!(
            "serve: {frames} frames in {:.2} s, {}, up to {} lines together; waited {:.0} ms, clips {:.0}, voice {:.0}, first frame {:.0}, first sound {:.0}{}",
            self.started.elapsed().as_secs_f64(), if ended { "complete" } else { "cut" }, made.largest_batch,
            ms(made.times.waited), ms(made.times.encoder), ms(made.times.voice), ms(made.times.first_frame), ms(self.first_sound.unwrap_or_default()),
            match limited_codes(&made.frames) { 0 => String::new(), 1 => "; 1 code beyond its codebook".into(), n => format!("; {n} codes beyond their codebook") }
        );
        // Nobody may take a line without its end for a complete one, so it leaves no take.
        if !ended {
            return Err(ApiError::cut(frames));
        }
        if let Some((takes, name)) = self.take.take() {
            let (sound, streamed) = (std::mem::take(&mut self.sound), self.streamed);
            // The line is needed for the record only.
            let line = std::mem::replace(&mut self.line, Line { text: String::new(), clips: Default::default(), voice: [0; 32], earlier: Vec::new(), params: SamplerParams::with_seed(0), limit: 0 });
            let place = self.place.clone();
            let written = tokio::task::spawn_blocking(move || {
                let _place = place;
                takes.write(&name, &line, streamed, &made, &sound)
            }).await;
            written.map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "take_not_written", "the take could not be written to the folder of --takes"))??;
        }
        Ok(())
    }
}

/// The places of one request.
struct Places { all: Arc<Semaphore>, most: usize, held: OwnedSemaphorePermit }

impl Places {
    fn first(server: &Server) -> Result<Self, ApiError> {
        let held = Self::take(&server.places, 1)?;
        Ok(Self { all: server.places.clone(), most: server.all_places, held })
    }

    fn take(all: &Arc<Semaphore>, n: usize) -> Result<OwnedSemaphorePermit, ApiError> {
        all.clone().try_acquire_many_owned(n as u32).map_err(|_| ApiError::busy("too few places are free; try again later"))
    }

    /// Makes them `n` together.
    fn grow(&mut self, n: usize) -> Result<(), ApiError> {
        if n > self.most {
            return Err(ApiError::new(StatusCode::BAD_REQUEST, "invalid_request", format!("{n} lines; this server takes at most {} at once", self.most)));
        }
        self.held.merge(Self::take(&self.all, n - self.held.num_permits())?);
        Ok(())
    }

    fn one(&mut self) -> Arc<OwnedSemaphorePermit> {
        Arc::new(self.held.split(1).expect("one place for each line"))
    }
}

impl Server {
    /// Gives a line to the engine.
    fn open(&self, line: Line, streamed: bool, place: Arc<OwnedSemaphorePermit>) -> Result<Open, ApiError> {
        self.takes.as_ref().map_or(Ok(()), |t| t.has_room())?;
        let (reply, from) = channel::unbounded_channel();
        // The engine gets the clips; what stays here is for the record.
        let kept = Line { text: line.text.clone(), clips: Default::default(), earlier: line.earlier.clone(), ..line };
        let job = Job { line, stream: streamed, sent: Instant::now(), keep_voice: true, _place: place.clone(), reply, asks: self.asks.clone() };
        self.asks.send(Ask::Speak(job)).map_err(|_| ApiError::stopped())?;
        let take = self.takes.clone().map(|t| { let name = t.name(); (t, name) });
        Ok(Open { line: kept, streamed, from, take, sound: Vec::new(), frames: Vec::new(), started: Instant::now(), first_sound: None, waited: Duration::ZERO, place })
    }
}

/// Reads a request and has `parse` check it, away from the threads that serve the others. What the request holds
/// goes along, because that work goes on when the client leaves.
async fn read<T: Send + 'static>(
    server: &Server, request: Request, parse: impl FnOnce(&[u8], &Context, &mut Places) -> Result<T, ApiError> + Send + 'static,
) -> Result<(T, Places), ApiError> {
    let (body, room) = connection::read_body(request, &server.bodies, server.idle).await?;
    let mut places = Places::first(server)?;
    let turn = server.parsers.clone().acquire_owned().await.expect("never closed");
    let cx = server.cx.clone();
    tokio::task::spawn_blocking(move || {
        let _until_read = (room, turn);
        let parsed = parse(&body, &cx, &mut places);
        drop(body);
        parsed.map(|p| (p, places))
    }).await.map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", "the request could not be read"))?
}

/// A complete answer. `held` goes when it is sent.
fn answer<T: Send + Unpin + 'static>(kind: &str, mut head: Vec<(&'static str, String)>, parts: Vec<Vec<u8>>, held: T) -> Response {
    let (body, bytes) = whole(parts, held);
    head.push(("content-length", bytes.to_string()));
    respond(kind, head, body)
}

fn respond(kind: &str, head: Vec<(&'static str, String)>, body: Body) -> Response {
    let mut response = Response::new(body);
    for (name, value) in head.into_iter().chain([("content-type", kind.to_string())]) {
        response.headers_mut().insert(name, value.parse().expect("header values here are plain ASCII"));
    }
    response
}

async fn speech(State(server): State<Server>, request: Request) -> Result<Response, ApiError> {
    let version = request.version();
    let ((line, delivery), mut places) = read(&server, request, |body, cx, _| request::parse(body, cx)).await?;
    let streamed = delivery == Delivery::Stream;
    if streamed && version < Version::HTTP_11 {
        return Err(ApiError::new(StatusCode::BAD_REQUEST, "invalid_request", "stream needs HTTP/1.1: before it, a client cannot tell a complete answer from one that broke off"));
    }
    let mut open = server.open(line, streamed, places.one())?;
    let mut head = vec![("x-fuego-seed", open.line.params.seed.to_string())];
    head.extend(open.take.iter().map(|(_, name)| ("x-fuego-take", name.clone())));
    if !streamed {
        let sound = open.all().await?;
        head.push(("x-fuego-waited-ms", open.waited.as_millis().to_string()));
        return Ok(match delivery {
            Delivery::Wav => answer("audio/wav", head, vec![wav_pcm16(&sound, SAMPLE_RATE)], open.place),
            _ => answer("audio/pcm", head, vec![pcm16(&sound)], open.place),
        });
    }
    // Errors before the first sound still get their own status.
    let first = open.next().await?;
    head.push(("x-fuego-play-after-ms", worker::RESERVE.as_millis().to_string()));
    head.push(("x-fuego-waited-ms", open.waited.as_millis().to_string()));
    let (to, body) = pieces();
    tokio::spawn(send_sound(open, first, to));
    Ok(respond("audio/pcm", head, body))
}

/// Experimental: lines of several characters, spoken together, or one of them again.
async fn scene(State(server): State<Server>, request: Request) -> Result<Response, ApiError> {
    let ((lines, cutting), mut places) = read(&server, request, |body, cx, places| request::parse_scene(body, cx, |n| places.grow(n))).await?;
    let mut open = Vec::new();
    for line in lines {
        open.push(server.open(line, false, places.one())?);
    }
    let names: Option<Vec<String>> = open.iter().map(|o| o.take.as_ref().map(|t| t.1.clone())).collect();
    let seeds: Vec<_> = open.iter().map(|o| o.line.params.seed).collect();
    match cutting {
        Cutting::File { pause_ms } => {
            // All lines at once, so that the first error ends the others.
            let mut making = JoinSet::new();
            for (i, mut o) in open.into_iter().enumerate() {
                making.spawn(async move { (i, o.all().await.map(|sound| (pcm16(&sound), o.place))) });
            }
            let mut made: Vec<_> = seeds.iter().map(|_| None).collect();
            while let Some(line) = making.join_next().await {
                let (i, sound) = line.map_err(|_| ApiError::stopped())?;
                made[i] = Some(sound.map_err(|e| ApiError { message: format!("lines.{i}: {}", e.message), ..e })?);
            }
            let (sounds, held): (Vec<_>, Vec<_>) = made.into_iter().flatten().unzip();
            let pause = SAMPLE_RATE as usize * pause_ms as usize / 1000;
            let mut parts = vec![Vec::new()];
            for sound in sounds {
                if parts.len() > 1 {
                    parts.push(vec![0; pause * 2]);
                }
                parts.push(sound);
            }
            parts[0] = wav_header(parts.iter().map(Vec::len).sum::<usize>() / 2, SAMPLE_RATE);
            let mut head = vec![("x-fuego-seed", seeds.iter().map(u64::to_string).collect::<Vec<_>>().join(","))];
            head.extend(names.map(|n| ("x-fuego-take", n.join(","))));
            Ok(answer("audio/wav", head, parts, held))
        }
        Cutting::Lines => {
            let mut parts = Vec::new();
            for (i, o) in open.iter_mut().enumerate() {
                let input = o.line.text.clone();
                let mut line = match o.all().await {
                    // One form at a time.
                    Ok(sound) => {
                        let wav = wav_pcm16(&sound, SAMPLE_RATE);
                        drop(sound);
                        let audio = base64::encode(&wav);
                        drop(wav);
                        json!({"audio": audio, "take": {"input": input, "codes": codebooks(&o.frames)}})
                    }
                    // The other lines are still good.
                    Err(e) => json!({"error": e.json()}),
                };
                line["seed"] = json!(seeds[i]);
                if let Some(names) = &names {
                    line["name"] = json!(names[i]);
                }
                parts.push(if i == 0 { b"{\"lines\":[".to_vec() } else { b",".to_vec() });
                parts.push(line.to_string().into_bytes());
            }
            parts.push(b"]}".to_vec());
            Ok(answer("application/json", Vec::new(), parts, open.into_iter().map(|o| o.place).collect::<Vec<_>>()))
        }
    }
}

/// Experimental: forgets a voice. The answer does not tell whether it was saved.
async fn delete_voice(State(server): State<Server>, request: Request) -> Result<Response, ApiError> {
    let (voice, places) = read(&server, request, |body, cx, _| request::parse_voice(body, cx)).await?;
    let (done, is_done) = oneshot::channel();
    server.asks.send(Ask::Delete { voice, done, _places: places.held }).map_err(|_| ApiError::stopped())?;
    is_done.await.map_err(|_| ApiError::stopped())?;
    Ok(Json(json!({"status": "not saved"})).into_response())
}

/// Sends a stream piece by piece. Only a complete line gives `End`; without it the connection breaks off.
/// Returning early drops `open`, which frees the slot.
async fn send_sound(mut open: Open, first: Option<Vec<f32>>, to: channel::Sender<Piece>) {
    let mut sound = first;
    while let Some(piece) = sound {
        if to.send(Piece::Sound(pcm16(&piece))).await.is_err() {
            return;
        }
        sound = tokio::select! {
            next = open.next() => match next {
                Ok(next) => next,
                Err(_) => return,
            },
            _ = to.closed() => return,
        };
    }
    let _ = to.send(Piece::End).await;
}

/// A web page can have its own name lead to this machine and then read answers. A server that is bound to this
/// machine only is therefore asked for by a name of this machine, or by none.
async fn known_host(State(server): State<Server>, request: Request, next: Next) -> Response {
    let host = request.uri().authority().map(|a| a.as_str())
        .or_else(|| request.headers().get(header::HOST).map(|v| v.to_str().unwrap_or("?")));
    if server.is_local && host.is_some_and(|h| !is_this_machine(h)) {
        return ApiError::new(StatusCode::FORBIDDEN, "unknown_host", "this server is bound to this machine; ask for localhost or 127.0.0.1").into_response();
    }
    next.run(request).await
}

fn is_this_machine(host: &str) -> bool {
    let name = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap(),
        None => host.split(':').next().unwrap(),
    };
    name.eq_ignore_ascii_case("localhost") || name.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

async fn health(State(server): State<Server>) -> Response {
    if server.load.stopped.load(Ordering::Relaxed) {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"status": "failed", "message": "the engine has stopped; start the server again"}))).into_response();
    }
    let count = |n: &std::sync::atomic::AtomicUsize| n.load(Ordering::Relaxed);
    let (speaking, waiting) = (count(&server.load.speaking), count(&server.load.waiting));
    // A step takes well under a second. An engine that hangs shows here.
    let step = server.load.since_around().map(|t| t.as_secs_f64());
    Json(json!({
        "status": "ok", "model": "drama-3", "engine": fuego_drama3::record::engine_with(server.cx.prompt_products), "sample_rate": SAMPLE_RATE,
        "slots": server.slots, "slots_while_streaming": server.beside_streams, "speaking": speaking, "waiting": waiting, "seconds_in_step": step,
        "clip_codes": server.cx.clip_codes.unwrap_or(ClipMode::Exact.name()),
    })).into_response()
}

fn router(server: Server) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/audio/speech", post(speech))
        .route("/v1/experimental/drama3/scenes", post(scene))
        .route("/v1/experimental/drama3/voices/delete", post(delete_voice))
        .layer(from_fn_with_state(server.clone(), known_host))
        .layer(from_fn(connection::in_use))
        .with_state(server)
}

struct Setup { slots: usize, beside_streams: usize, queue: usize, keep_voices: Duration, waits: Waits, takes: Option<Takes> }

/// Marks the engine as stopped, however its thread ends.
struct Alive(Arc<Load>);

impl Drop for Alive {
    fn drop(&mut self) {
        self.0.stopped.store(true, Ordering::Relaxed);
    }
}

/// Serves for as long as the process lives. `load` makes the engine on the thread that will own it. If the engine
/// stops later, the server answers that it did and makes no more speech.
async fn run<E: Engine, C: Clips, D: Decoder>(
    listener: Connections, setup: Setup, cx: Context, load: impl FnOnce(&Context) -> Result<(E, C, D), String> + Send + 'static,
) -> Result<(), String> {
    let (asks, from) = mpsc::channel();
    let (cx, counts) = (Arc::new(cx), Arc::new(Load::default()));
    let (ready, is_ready) = oneshot::channel();
    std::thread::spawn({
        let (cx, alive) = (cx.clone(), Alive(counts.clone()));
        move || {
            let (engine, clips, decoder) = match load(&cx) {
                Ok(parts) => parts,
                Err(e) => return drop(ready.send(Err(e))),
            };
            let _ = ready.send(Ok(()));
            if let Err(e) = worker::run(engine, clips, decoder, &cx, from, &alive.0, setup.keep_voices, setup.beside_streams, setup.waits) {
                eprintln!("serve: the engine stopped: {e}");
            }
        }
    });
    is_ready.await.map_err(|_| "loading the engine ended in a panic")??;
    let at = listener.address().map_err(|e| e.to_string())?;
    println!("fuego-drama3: listening on http://{at}");
    let all_places = setup.slots + setup.queue;
    let server = Server {
        asks, cx, load: counts, slots: setup.slots, beside_streams: setup.beside_streams, places: Arc::new(Semaphore::new(all_places)), all_places, bodies: connection::room_for_bodies(),
        parsers: Arc::new(Semaphore::new(PARSERS)), idle: listener.idle(), is_local: at.ip().is_loopback(), takes: setup.takes.map(Arc::new),
    };
    axum::serve(listener, router(server).into_make_service_with_connect_info::<Conn>()).await.map_err(|e| e.to_string())
}

/// The real engine and codec. All calls into them are here.
struct Native(Drama3Batch);

impl Engine for Native {
    type Voice = Arc<Snapshot>;
    type Id = LineId;

    fn admit_voice(&mut self, prompt: &Prompt) -> Result<LineId, BatchError> {
        self.0.admit_voice(prompt)
    }

    fn voice(&mut self, id: LineId) -> Result<Arc<Snapshot>, BatchError> {
        self.0.snapshot(id).map(Arc::new)
    }

    fn admit_new_voice(&mut self, prompt: &Prompt, params: SamplerParams, limit: usize) -> Result<LineId, BatchError> {
        self.0.admit_new_voice(prompt, params, limit)
    }

    fn take_voice(&mut self, id: LineId) -> Option<Arc<Snapshot>> {
        self.0.take_voice(id)
    }

    fn free_slots(&self) -> usize {
        self.0.free_slots()
    }

    fn admit(&mut self, voice: &Arc<Snapshot>, prompt: &Prompt, params: SamplerParams, limit: usize) -> Result<LineId, BatchError> {
        self.0.admit(voice, prompt, params, limit)
    }

    fn step(&mut self, prompts: Duration) -> Result<Vec<(LineId, StepOut)>, String> {
        Ok(self.0.step(prompts)?)
    }

    fn drop_line(&mut self, id: LineId) {
        self.0.drop_line(id);
    }
}

impl Clips for ClipEncoder {
    fn encode(&self, samples: ClipSamples, done: impl FnOnce(Result<Vec<Codes>, String>) + Send + 'static) -> Result<(), String> {
        ClipEncoder::encode(self, samples, done)
    }
}

impl Decoder for Codec {
    type Stream = StreamState;

    fn decode(&mut self, frames: &[Codes], between: &mut dyn FnMut(&mut Self)) -> Result<Vec<f32>, String> {
        self.decode_with(frames, between)
    }

    fn decode_next(&mut self, lines: &mut [(&mut StreamState, &[Codes])]) -> Result<Vec<Vec<f32>>, String> {
        self.decode_together(lines)
    }
}

/// Makes a short line with a new voice in every way there is, because each kernel, the encoder and the tokenizer
/// load when they are first used. The first request then finds everything as later ones do.
fn warm_up<D: Decoder>(engine: &mut impl Engine, clips: &impl Clips, decoder: &mut D, cx: &Context) -> Result<(), String> {
    // Quiet noise, as long as a usual clip.
    let mut x = 1u32;
    let samples = (0..4 * SAMPLE_RATE).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x as f32 / u32::MAX as f32 * 0.02 - 0.01 }).collect();
    let (done, codes) = mpsc::channel();
    let clip = Clip { rate: SAMPLE_RATE, channels: 1, samples };
    clips.encode((cx.samples)(&clip)?, move |codes| drop(done.send(codes)))?;
    let codes = codes.recv().map_err(|_| "the first clip was not read")??;
    let spoken = SpokenPart { transcript: "One, two, three.".into(), codes: (0..NUM_CODEBOOKS).map(|b| codes.iter().map(|f| f[b] as i32).collect()).collect() };
    let prompt = build_prompt("Four, five, six.", &[spoken], &[], cx.semantic_begin, &*cx.encode)?;
    let slots = engine.free_slots();
    let id = engine.admit_voice(&prompt)?;
    while !engine.step(Duration::MAX)?.iter().any(|(_, out)| *out == StepOut::VoiceRead) {
        if engine.free_slots() == slots {
            return Err("the first voice was not read".into());
        }
    }
    let voice = engine.voice(id)?;
    engine.drop_line(id);
    // All slots, since every number of lines has its own graphs.
    let lines = (0..slots).map(|i| engine.admit(&voice, &prompt, SamplerParams::with_seed(i as u64), 100)).collect::<Result<Vec<_>, _>>()?;
    for id in lines.into_iter().rev() {
        engine.step(Duration::MAX)?;
        engine.drop_line(id);
    }
    for n in (1..=slots).rev() {
        let mut streams: Vec<D::Stream> = (0..n).map(|_| Default::default()).collect();
        for frames in [1, 4] {
            decoder.decode_next(&mut streams.iter_mut().map(|s| (s, &codes[..frames])).collect::<Vec<_>>())?;
        }
    }
    // As long as a line can be, so that no later one needs more memory, for which all streams would have to wait.
    let longest: Vec<Codes> = codes.iter().copied().cycle().take(MAX_NEW_FRAMES).collect();
    decoder.decode(&longest, &mut |_| ()).map(|_| ())
}

/// The value of `--prompt-products`.
pub fn joined_products(value: &str) -> Result<bool, String> {
    match value {
        "joined" => Ok(true),
        "per-piece" => Ok(false),
        _ => Err("--prompt-products must be per-piece or joined".into()),
    }
}

#[derive(Debug)]
struct Options { model_dir: String, codec_dir: String, bind: String, slots: usize, beside_streams: usize, queue: usize, max_seq: usize, voice_minutes: usize, takes: Option<String>, bf16_encoder: Option<String>, joined: bool }

impl Options {
    fn read(args: &[String]) -> Result<Self, String> {
        let (mut model_dir, mut codec_dir, mut takes, mut bf16_encoder, mut joined) = (None, None, None, None, false);
        let (mut bind, mut slots, mut beside_streams, mut queue, mut max_seq, mut voice_minutes) = ("127.0.0.1:8080".to_string(), MAX_LINES, BESIDE_STREAMS, 24, 4096, VOICE_MINUTES);
        for pair in args.chunks(2) {
            let [option, value] = pair else { return Err(format!("{} needs a value", pair[0])) };
            let number = || value.parse::<usize>().map_err(|_| format!("{option} needs a number"));
            match option.as_str() {
                "--model-dir" => model_dir = Some(value.clone()),
                "--codec-dir" => codec_dir = Some(value.clone()),
                "--bf16-encoder" => bf16_encoder = Some(value.clone()),
                "--prompt-products" => joined = joined_products(value)?,
                "--takes" => takes = Some(value.clone()),
                "--bind" => bind = value.clone(),
                "--slots" => slots = number()?,
                "--slots-while-streaming" => beside_streams = number()?,
                "--queue" => queue = number()?,
                "--max-seq" => max_seq = number()?,
                "--voice-minutes" => voice_minutes = number()?,
                _ => return Err(format!("unknown option {option}")),
            }
        }
        let (Some(model_dir), Some(codec_dir)) = (model_dir, codec_dir) else { return Err("needs --model-dir and --codec-dir".into()) };
        if !(1..=MAX_LINES).contains(&slots) || !(1..=MAX_LINES).contains(&beside_streams) || queue > 1024 || voice_minutes > 7 * 24 * 60 {
            return Err(format!("--slots and --slots-while-streaming must be 1 to {MAX_LINES}, --queue at most 1024 and --voice-minutes at most a week"));
        }
        Ok(Self { model_dir, codec_dir, bind, slots, beside_streams, queue, max_seq, voice_minutes, takes, bf16_encoder, joined })
    }
}

/// `serve --model-dir DIR --codec-dir DIR [--bind 127.0.0.1:8080] [--slots 12] [--slots-while-streaming 4] [--queue 24] [--max-seq 4096] [--voice-minutes 15] [--takes DIR] [--bf16-encoder DIR] [--prompt-products per-piece]`
pub fn serve(args: &[String]) -> Result<(), String> {
    let Options { model_dir, codec_dir, bind, slots, beside_streams, queue, max_seq, voice_minutes, takes, bf16_encoder, joined } = Options::read(args)?;
    // First, so that a missing part of the mode ends the start at once. Nothing falls back to the exact mode.
    let mode = ClipMode::open(bf16_encoder.as_deref().map(std::path::Path::new))?;
    let clip_codes = (!mode.is_exact()).then(|| mode.name());
    let prompt_products = joined.then_some(JoinedPrompts::NAME);
    let takes = takes.map(|dir| Takes::new(&dir, max_seq, clip_codes, prompt_products)).transpose()?;
    let tokenizer = load_tokenizer(&model_dir)?;
    let cx = Context {
        semantic_begin: Drama3Config::load(&model_dir)?.semantic_begin, max_seq,
        encode: Box::new(move |s| Ok(tokenizer.encode(s, true).map_err(|e| format!("tokenize: {e}"))?.get_ids().to_vec())),
        samples: Box::new({ let mode = mode.clone(); move |clip| mode.samples(clip) }), clip_codes, prompt_products,
    };
    println!("fuego-drama3: clip codes: {}", mode.name());
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| e.to_string())?;
    runtime.block_on(async {
        // Before the weights are read, so that a taken port fails at once.
        let listener = Connections::bind(&bind, IDLE).await.map_err(|e| format!("--bind {bind}: {e}"))?;
        run(listener, Setup { slots, beside_streams, queue, keep_voices: Duration::from_secs(voice_minutes as u64 * 60), waits: worker::WAITS, takes }, cx, move |cx| {
            let joined = joined.then(JoinedPrompts::prepare).transpose()?;
            let mut runner = Drama3Runner::load(&model_dir, max_seq)?;
            if let Some(joined) = joined { runner.join_prompts(joined) }
            let batch = Drama3Batch::new(runner, slots)?;
            let (mut engine, clips, mut decoder) = (Native(batch), ClipEncoder::start(&codec_dir, &mode)?, Codec::load(&codec_dir)?);
            warm_up(&mut engine, &clips, &mut decoder, cx)?;
            Ok((engine, clips, decoder))
        }).await
    })
}
