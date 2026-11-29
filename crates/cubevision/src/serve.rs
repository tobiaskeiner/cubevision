//! `cubevision serve`: a localhost API a speedcubing timer drives. The timer arms it with the scramble shown,
//! tells it when the solve starts and stops, and gets the solve's moves and CFOP splits back.
//!
//! The camera is read here, not by the browser: its frames go to the models as they come, during the solve
//! (a GPU reads them far faster than the camera gives them), so the result is ready a moment after the stop.
//!
//! - `POST /arm {"scramble"}`: the camera opens (if it is not open yet) and waits for this scramble's solve
//! - `POST /start`: the solve started now; the frames from a moment before on are read
//! - `POST /stop`: the solve stopped now; answers, once read and decoded, with the result
//! - `POST /cancel`: the solve under way is dropped
//! - `GET /status`, `GET /frame.jpg` (the camera's latest frame, to frame the cube), `GET /stream.mjpg` (the
//!   camera live, as an MJPEG stream an `<img>` shows, at half size)

use std::collections::VecDeque;
use std::io::Read as _;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use cube_capture::Image;
use cube_decode::pipeline::{AnalyzeOptions, VisionResult, analyze_readings};
use cube_infer::models::Models;
use serde_json::{Value, json};

use crate::colours::{colour, hold};
use crate::read::FrameLoop;

/// Frames read from this long before the start: the timer is started a moment after the hands leave it
const PREROLL: Duration = Duration::from_millis(500);
/// And until this long after the stop: the camera shows a frame later than it happened
const POSTROLL: Duration = Duration::from_millis(400);
/// A solve longer than this is dropped (a stop that never came)
const LONGEST: Duration = Duration::from_secs(300);
/// The camera closes after this long without a word from the timer
const IDLE: Duration = Duration::from_secs(600);
/// An open camera that gives no frame for this long is reopened
const STALLED: Duration = Duration::from_secs(3);

#[derive(Clone, Debug)]
pub struct CameraConfig {
    /// /dev/video<index>
    pub index: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// The part of the frame read, W:H:X:Y (None: all of it)
    pub crop: Option<(u32, u32, u32, u32)>,
    /// Set with v4l2-ctl before the camera opens (`name=value,name=value`): the camera forgets them unplugged
    pub controls: Option<String>,
    /// A video played at its own pace in place of the camera, to try it without one
    pub source: Option<std::path::PathBuf>,
}

pub struct ServeOptions {
    pub port: u16,
    /// The pages that may drive it (their Origin); requests from others are refused
    pub origins: Vec<String>,
    pub camera: CameraConfig,
}

/// Parses W:H:X:Y
pub fn parse_crop(text: &str) -> Result<(u32, u32, u32, u32)> {
    let parts: Vec<u32> = text.split(':').map(str::parse).collect::<std::result::Result<_, _>>().context("--crop is W:H:X:Y")?;
    match parts[..] {
        [w, h, x, y] if w > 0 && h > 0 => Ok((w, h, x, y)),
        _ => bail!("--crop is W:H:X:Y, four numbers, the size not 0"),
    }
}

impl CameraConfig {
    /// The size of the frames read: the crop, then at most 1280 wide as a video is read
    fn output(&self) -> (u32, u32) {
        let (w, h) = self.crop.map_or((self.width, self.height), |(w, h, _, _)| (w, h));
        if w <= 1280 {
            return (w, h);
        }
        (1280, ((h as f64 * 1280.0 / w as f64 / 2.0).round() as u32) * 2)
    }

    fn arguments(&self) -> Vec<String> {
        let (out_w, out_h) = self.output();
        let mut filters = Vec::new();
        if let Some((w, h, x, y)) = self.crop {
            filters.push(format!("crop={w}:{h}:{x}:{y}"));
        }
        filters.push(format!("scale={out_w}:{out_h}"));
        let input: Vec<String> = match &self.source {
            Some(video) => vec!["-re".into(), "-i".into(), video.display().to_string()],
            None => [
                "-f",
                "v4l2",
                "-input_format",
                "mjpeg",
                "-video_size",
                &format!("{}x{}", self.width, self.height),
                "-framerate",
                &self.fps.to_string(),
                "-i",
                &format!("/dev/video{}", self.index),
            ]
            .map(String::from)
            .to_vec(),
        };
        let mut arguments: Vec<String> = ["-nostdin", "-v", "error"].map(String::from).to_vec();
        arguments.extend(input);
        arguments
            .extend(["-vf", &filters.join(","), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgba", "-"].map(String::from));
        arguments
    }
}

enum Msg {
    Frame(Instant, Image),
    CameraEnded(u64, String),
    Arm(String, Sender<Result<Value>>),
    Start(Instant, Sender<Result<Value>>),
    Stop(Instant, Sender<Result<Value>>),
    Cancel(Sender<Result<Value>>),
    Status(Sender<Result<Value>>),
}

/// The camera's latest frame, for the preview
type Latest = Arc<Mutex<Option<Image>>>;

struct Camera {
    child: Child,
    /// Which opening this is: an ending told by an earlier one is not this one's
    generation: u64,
}

impl Drop for Camera {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn open_camera(config: &CameraConfig, generation: u64, to: Sender<Msg>, latest: Latest) -> Result<Camera> {
    let device = format!("/dev/video{}", config.index);
    if let Some(controls) = config.controls.as_ref().filter(|_| config.source.is_none()) {
        let done = Command::new("v4l2-ctl").args(["-d", &device, &format!("--set-ctrl={controls}")]).status();
        match done {
            Ok(s) if s.success() => {}
            Ok(s) => eprintln!("note: v4l2-ctl --set-ctrl={controls} failed ({s})"),
            Err(e) => eprintln!("note: cannot run v4l2-ctl ({e}): the camera's controls are left as they are"),
        }
    }
    let mut child = Command::new("ffmpeg")
        .args(config.arguments())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("cannot run ffmpeg, which reads the camera: is it installed?")?;
    let mut stdout = child.stdout.take().expect("piped");
    let stderr = child.stderr.take().expect("piped");
    let (width, height) = config.output();
    let (width, height) = (width as usize, height as usize);
    // ffmpeg's messages read as they come: a pipe left full stops it (it warns of every repeated timestamp),
    // the last one kept to say why it ended
    let said = Arc::new(Mutex::new(String::new()));
    let noted = said.clone();
    let messages = std::thread::spawn(move || {
        use std::io::BufRead as _;
        for line in std::io::BufReader::new(stderr).split(b'\n').map_while(|line| line.ok()) {
            let line = String::from_utf8_lossy(&line).trim().chars().take(300).collect::<String>();
            if !line.is_empty() {
                *noted.lock().unwrap() = line;
            }
        }
    });
    std::thread::spawn(move || {
        let mut data = vec![0; width * height * 4];
        loop {
            if stdout.read_exact(&mut data).is_err() {
                let _ = messages.join();
                let said = said.lock().unwrap();
                let said = if said.is_empty() { "no message" } else { said.as_str() };
                let _ = to.send(Msg::CameraEnded(generation, format!("the camera stopped ({said})")));
                return;
            }
            let image = Image { data: data.clone(), width, height, t: 0.0 };
            *latest.lock().unwrap() = Some(image.clone());
            if to.send(Msg::Frame(Instant::now(), image)).is_err() {
                return;
            }
        }
    });
    eprintln!("camera {device} open, read at {width}×{height}");
    Ok(Camera { child, generation })
}

/// The JSON the timer gets: the moves and splits, times in ms from the timer's start
fn result(r: &VisionResult, mismatch: bool, start_at: f64, device: &str, seconds: f64, frames: usize, found: usize) -> Value {
    let full = crate::json::result(r, mismatch);
    let rec = &r.reconstruction;
    // The clock of the moves counts from the first frame read, PREROLL before the timer's start
    let first = rec.start - start_at;
    let steps: Vec<Value> = rec
        .splits
        .iter()
        .map(|s| {
            json!({
                "step": s.phase.name(), "end": first + s.end, "duration": s.duration,
                "recognition": s.recognition, "moves": s.moves, "alg": s.alg,
            })
        })
        .collect();
    let warning = if mismatch {
        Some("the scramble does not seem to be this solve's")
    } else if !r.solved {
        Some("some turns could not be followed: the moves found do not end on a solved cube")
    } else {
        None
    };
    json!({
        "solved": r.solved && !mismatch,
        "warning": warning,
        "agreement": full["agreement"],
        "firstMove": first,
        "time": rec.time,
        "moves": rec.moves,
        "tps": full["reconstruction"]["tps"],
        "pause": rec.pause,
        "solution": if mismatch { Value::Null } else { json!(rec.solution) },
        "steps": if mismatch { json!([]) } else { json!(steps) },
        "gaps": r.gaps.iter().map(|g| g - start_at).collect::<Vec<_>>(),
        "frames": frames,
        "cubeFound": found,
        "device": device,
        "seconds": seconds,
    })
}

struct Armed {
    scramble: String,
    hold: &'static str,
}

/// The models and the camera, driven by the messages: the frames, and the timer's words
fn work(mut models: Models, config: CameraConfig, inbox: Receiver<Msg>, to_self: Sender<Msg>, latest: Latest) {
    let device = models.device.name().to_owned();
    let mut camera: Option<Camera> = None;
    let mut camera_error: Option<String> = None;
    let mut armed: Option<Armed> = None;
    let mut ring: VecDeque<(Instant, Image)> = VecDeque::new();
    let mut heard = Instant::now();
    // When the camera last gave a frame (or opened), and how many times it was opened
    let mut last_frame = Instant::now();
    let mut generation = 0u64;
    let open = |generation: &mut u64, last_frame: &mut Instant| -> Result<Camera> {
        *generation += 1;
        *last_frame = Instant::now();
        open_camera(&config, *generation, to_self.clone(), latest.clone())
    };
    let (detector, reader) = (&mut models.detector, &mut models.reader);

    struct Solve<'m> {
        frames: FrameLoop<&'m mut cube_infer::models::OnnxDetector, &'m mut cube_infer::models::OnnxReader>,
        scramble: String,
        hold: &'static str,
        origin: Instant,
        stop: Option<(Instant, Sender<Result<Value>>)>,
        error: Option<anyhow::Error>,
    }
    let mut solve: Option<Solve> = None;

    loop {
        let message = match inbox.recv_timeout(Duration::from_millis(250)) {
            Ok(m) => Some(m),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let now = Instant::now();
        // The solve ends once the frames after the stop are in, or the camera went quiet
        let ended = match (&solve, &message) {
            (Some(Solve { stop: Some((at, _)), .. }), Some(Msg::Frame(t, _))) => *t > *at + POSTROLL,
            (Some(Solve { stop: Some((at, _)), .. }), _) => now > *at + POSTROLL + Duration::from_secs(1),
            _ => false,
        };
        if ended {
            let s = solve.take().expect("a solve");
            let (_, reply) = s.stop.expect("stopped");
            let answer = match s.error {
                Some(e) => Err(e),
                None => {
                    let decoding = Instant::now();
                    let read = s.frames.finish();
                    let options = AnalyzeOptions { hold: Some(s.hold.to_string()), ..AnalyzeOptions::default() };
                    match analyze_readings(&read.frames, &s.scramble, &options) {
                        None => Err(anyhow::anyhow!(
                            "no face of the cube could be read ({} frames, the cube found in {})",
                            read.frames.len(),
                            read.found
                        )),
                        Some(r) => {
                            let mismatch = crate::json::mismatch(&r);
                            let start_at = PREROLL.as_secs_f64() * 1000.0;
                            let seconds = decoding.elapsed().as_secs_f64();
                            eprintln!(
                                "solve read: {} frames, solved {}, {} moves, decoded in {seconds:.1} s",
                                read.frames.len(),
                                r.solved,
                                r.reconstruction.moves
                            );
                            Ok(result(&r, mismatch, start_at, &device, seconds, read.frames.len(), read.found))
                        }
                    }
                }
            };
            let _ = reply.send(answer);
        }
        if let Some(s) = &solve
            && s.stop.is_none()
            && now.duration_since(s.origin) > LONGEST
        {
            eprintln!("a solve ran past {} s without a stop: dropped", LONGEST.as_secs());
            solve = None;
        }
        if camera.is_some() && last_frame.elapsed() > STALLED {
            eprintln!("the camera gave no frame for {} s: reopened", STALLED.as_secs());
            camera = None;
            ring.clear();
            *latest.lock().unwrap() = None;
            match open(&mut generation, &mut last_frame) {
                Ok(c) => camera = Some(c),
                Err(e) => camera_error = Some(format!("{e:#}")),
            }
        }
        if camera.is_some() && solve.is_none() && heard.elapsed() > IDLE {
            eprintln!("camera closed: nothing heard for {} s", IDLE.as_secs());
            camera = None;
            ring.clear();
            *latest.lock().unwrap() = None;
        }
        let Some(message) = message else { continue };
        if let Msg::Frame(at, _) = &message {
            last_frame = *at;
        }
        if !matches!(message, Msg::Frame(..) | Msg::CameraEnded(..) | Msg::Status(_)) {
            heard = now;
        }
        match message {
            Msg::Frame(at, mut image) => match &mut solve {
                _ if camera.is_none() => {}
                Some(s) if s.stop.as_ref().is_none_or(|(stop, _)| at <= *stop + POSTROLL) => {
                    image.t = at.duration_since(s.origin).as_secs_f64() * 1000.0;
                    if s.error.is_none()
                        && let Err(e) = s.frames.push(&image)
                    {
                        s.error = Some(e);
                    }
                }
                _ => {
                    ring.push_back((at, image));
                    while ring.front().is_some_and(|(t, _)| at.duration_since(*t) > PREROLL * 2) {
                        ring.pop_front();
                    }
                }
            },
            Msg::CameraEnded(ended, _) if camera.as_ref().is_none_or(|c| c.generation != ended) => {}
            Msg::CameraEnded(_, why) => {
                eprintln!("{why}");
                camera = None;
                camera_error = Some(why);
                ring.clear();
                *latest.lock().unwrap() = None;
            }
            Msg::Arm(scramble, reply) => {
                let answer = (|| -> Result<Value> {
                    crate::colours::scramble(&scramble)?;
                    if camera.is_none() {
                        camera = Some(open(&mut generation, &mut last_frame)?);
                        camera_error = None;
                    }
                    armed = Some(Armed { scramble, hold: hold(colour("white")?, colour("green")?)? });
                    Ok(json!({ "armed": true }))
                })();
                let _ = reply.send(answer);
            }
            Msg::Start(at, reply) => {
                let answer = match (&armed, &camera) {
                    (None, _) => Err(anyhow::anyhow!("no scramble armed: POST /arm first")),
                    (_, None) => Err(anyhow::anyhow!("the camera is not open ({})", camera_error.as_deref().unwrap_or("arm again"))),
                    _ if last_frame.elapsed() > Duration::from_secs(1) => {
                        Err(anyhow::anyhow!("the camera gives no frames at the moment: it is being reopened"))
                    }
                    (Some(a), Some(_)) => {
                        // A solve under way is dropped: its stop never came
                        drop(solve.take());
                        let origin = at.checked_sub(PREROLL).unwrap_or(at);
                        let mut s = Solve {
                            frames: FrameLoop::new(&mut *detector, &mut *reader, &a.scramble, Some(a.hold), 1),
                            scramble: a.scramble.clone(),
                            hold: a.hold,
                            origin,
                            stop: None,
                            error: None,
                        };
                        for (t, mut image) in ring.drain(..) {
                            if t < origin {
                                continue;
                            }
                            image.t = t.duration_since(origin).as_secs_f64() * 1000.0;
                            if let Err(e) = s.frames.push(&image) {
                                s.error = Some(e);
                                break;
                            }
                        }
                        solve = Some(s);
                        Ok(json!({ "started": true }))
                    }
                };
                let _ = reply.send(answer);
            }
            Msg::Stop(at, reply) => match &mut solve {
                Some(s) if s.stop.is_none() => s.stop = Some((at, reply)),
                _ => {
                    let _ = reply.send(Err(anyhow::anyhow!("no solve under way: POST /start first")));
                }
            },
            Msg::Cancel(reply) => {
                solve = None;
                let _ = reply.send(Ok(json!({ "cancelled": true })));
            }
            Msg::Status(reply) => {
                let _ = reply.send(Ok(json!({
                    "device": device,
                    "camera": camera.is_some(),
                    "cameraError": camera_error,
                    "armed": armed.as_ref().map(|a| a.scramble.clone()),
                    "solving": solve.is_some(),
                })));
            }
        }
    }
}

fn allowed_origin(request: &tiny_http::Request, origins: &[String]) -> Result<Option<String>, ()> {
    let origin = request.headers().iter().find(|h| h.field.equiv("Origin")).map(|h| h.value.as_str().to_owned());
    match origin {
        None => Ok(None),
        Some(o) if origins.iter().any(|allowed| allowed == "*" || *allowed == o) => Ok(Some(o)),
        Some(_) => Err(()),
    }
}

fn header(name: &str, value: &str) -> tiny_http::Header {
    tiny_http::Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("a valid header")
}

fn respond(request: tiny_http::Request, origin: Option<String>, status: u16, body: Vec<u8>, kind: &str) {
    let mut response = tiny_http::Response::from_data(body).with_status_code(status).with_header(header("Content-Type", kind));
    response.add_header(header("Cache-Control", "no-store"));
    if let Some(origin) = origin {
        response.add_header(header("Access-Control-Allow-Origin", &origin));
        response.add_header(header("Vary", "Origin"));
    }
    let _ = request.respond(response);
}

fn reply_json(request: tiny_http::Request, origin: Option<String>, answer: Result<Value>) {
    match answer {
        Ok(value) => respond(request, origin, 200, value.to_string().into_bytes(), "application/json"),
        Err(e) => respond(request, origin, 409, json!({ "error": format!("{e:#}") }).to_string().into_bytes(), "application/json"),
    }
}

fn ask(to: &Sender<Msg>, make: impl FnOnce(Sender<Result<Value>>) -> Msg, wait: Duration) -> Result<Value> {
    let (tx, rx) = channel();
    to.send(make(tx)).map_err(|_| anyhow::anyhow!("the reader stopped"))?;
    rx.recv_timeout(wait).map_err(|_| anyhow::anyhow!("no answer within {} s", wait.as_secs()))?
}

fn jpeg(image: &Image) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    jpeg_encoder::Encoder::new(&mut out, 80).encode(&image.data, image.width as u16, image.height as u16, jpeg_encoder::ColorType::Rgba)?;
    Ok(out)
}

/// The image at half its size (every other pixel of every other row): enough to frame the cube
fn half(image: &Image) -> Image {
    let (width, height) = (image.width / 2, image.height / 2);
    let mut data = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        let row = &image.data[(y * 2 * image.width) * 4..][..image.width * 4];
        for x in 0..width {
            data.extend_from_slice(&row[x * 8..x * 8 + 4]);
        }
    }
    Image { data, width, height, t: image.t }
}

/// The camera's frames as a multipart MJPEG body, about ten a second; it ends once the camera has given no frame
/// for a while (the page then asks again)
struct Mjpeg {
    latest: Latest,
    part: Vec<u8>,
    at: usize,
    sent: Instant,
    /// When a frame was last sent, or the stream began
    shown: Instant,
}

const MJPEG_EVERY: Duration = Duration::from_millis(100);
const BOUNDARY: &str = "cubevisionframe";

impl std::io::Read for Mjpeg {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.at == self.part.len() {
            let wait = MJPEG_EVERY.saturating_sub(self.sent.elapsed());
            std::thread::sleep(wait);
            self.sent = Instant::now();
            let image = self.latest.lock().unwrap().clone();
            let Some(image) = image else {
                if self.shown.elapsed() > Duration::from_secs(5) {
                    return Ok(0);
                }
                continue;
            };
            self.shown = Instant::now();
            let Ok(bytes) = jpeg(&half(&image)) else { continue };
            self.part = format!("--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", bytes.len()).into_bytes();
            self.part.extend_from_slice(&bytes);
            self.part.extend_from_slice(b"\r\n");
            self.at = 0;
        }
        let n = out.len().min(self.part.len() - self.at);
        out[..n].copy_from_slice(&self.part[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

fn handle(mut request: tiny_http::Request, origins: &[String], to: &Sender<Msg>, latest: &Latest) {
    // The moment of a start or stop is when it came, before anything else is done
    let at = Instant::now();
    let Ok(origin) = allowed_origin(&request, origins) else {
        respond(request, None, 403, b"{\"error\":\"this origin may not drive the camera\"}".to_vec(), "application/json");
        return;
    };
    let method = request.method().clone();
    let path = request.url().split('?').next().unwrap_or("").to_owned();
    if method == tiny_http::Method::Options {
        let mut response = tiny_http::Response::empty(204);
        if let Some(origin) = origin {
            response.add_header(header("Access-Control-Allow-Origin", &origin));
            response.add_header(header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"));
            response.add_header(header("Access-Control-Allow-Headers", "content-type"));
            response.add_header(header("Access-Control-Allow-Private-Network", "true"));
            response.add_header(header("Access-Control-Max-Age", "600"));
            response.add_header(header("Vary", "Origin"));
        }
        let _ = request.respond(response);
        return;
    }
    let quick = Duration::from_secs(20);
    match (method, path.as_str()) {
        (tiny_http::Method::Get, "/status") => reply_json(request, origin, ask(to, Msg::Status, quick)),
        (tiny_http::Method::Get, "/frame.jpg") => {
            let image = latest.lock().unwrap().clone();
            match image.map(|i| jpeg(&i)) {
                Some(Ok(bytes)) => respond(request, origin, 200, bytes, "image/jpeg"),
                _ => respond(request, origin, 404, b"{\"error\":\"the camera is not open\"}".to_vec(), "application/json"),
            }
        }
        (tiny_http::Method::Get, "/stream.mjpg") => {
            let mut headers = vec![
                header("Content-Type", &format!("multipart/x-mixed-replace; boundary={BOUNDARY}")),
                header("Cache-Control", "no-store"),
            ];
            if let Some(origin) = origin {
                headers.push(header("Access-Control-Allow-Origin", &origin));
            }
            let body = Mjpeg { latest: latest.clone(), part: Vec::new(), at: 0, sent: Instant::now() - MJPEG_EVERY, shown: Instant::now() };
            let _ = request.respond(tiny_http::Response::new(tiny_http::StatusCode(200), headers, body, None, None));
        }
        (tiny_http::Method::Post, "/arm") => {
            let mut body = String::new();
            let scramble = request
                .as_reader()
                .take(4096)
                .read_to_string(&mut body)
                .ok()
                .and_then(|_| serde_json::from_str::<Value>(&body).ok())
                .and_then(|v| v["scramble"].as_str().map(str::to_owned));
            match scramble {
                Some(scramble) => reply_json(request, origin, ask(to, |r| Msg::Arm(scramble, r), quick)),
                None => reply_json(request, origin, Err(anyhow::anyhow!("the body is {{\"scramble\": \"…\"}}"))),
            }
        }
        (tiny_http::Method::Post, "/start") => reply_json(request, origin, ask(to, |r| Msg::Start(at, r), quick)),
        (tiny_http::Method::Post, "/stop") => reply_json(request, origin, ask(to, |r| Msg::Stop(at, r), Duration::from_secs(120))),
        (tiny_http::Method::Post, "/cancel") => reply_json(request, origin, ask(to, Msg::Cancel, quick)),
        _ => respond(request, origin, 404, b"{\"error\":\"not found\"}".to_vec(), "application/json"),
    }
}

pub fn serve(models: Models, options: ServeOptions) -> Result<()> {
    let address = format!("127.0.0.1:{}", options.port);
    let server = tiny_http::Server::http(&address).map_err(|e| anyhow::anyhow!("cannot listen on {address}: {e}"))?;
    eprintln!("cubevision serve: http://{address} (models on {}), for {}", models.device.name(), options.origins.join(", "));
    let (to, inbox) = channel();
    let latest: Latest = Arc::new(Mutex::new(None));
    {
        let (to, latest, camera) = (to.clone(), latest.clone(), options.camera.clone());
        std::thread::spawn(move || work(models, camera, inbox, to, latest));
    }
    let origins = Arc::new(options.origins);
    for request in server.incoming_requests() {
        let (origins, to, latest) = (origins.clone(), to.clone(), latest.clone());
        std::thread::spawn(move || handle(request, &origins, &to, &latest));
    }
    Ok(())
}
