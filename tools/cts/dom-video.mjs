// Decode actual video frames for the jsdom conformance harness. Configure the
// ffmpeg/ffprobe executables with CTS_FFMPEG and CTS_FFPROBE.
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
const run = promisify(execFile);

export function installVideo(window, decodeImage) {
  const ffmpeg = process.env.CTS_FFMPEG;
  const ffprobe = process.env.CTS_FFPROBE;
  if (!ffmpeg || !ffprobe) return;
  const proto = window.HTMLMediaElement.prototype;
  const event = (v, name) => v.dispatchEvent(new window.Event(name));
  const state = (v) => v.__videoState ??= { paused: true, time: 0, ready: 0, duration: NaN, source: '', pending: null };
  const loadFrame = async (v, time) => {
    const s = state(v);
    const url = v.src || [...v.querySelectorAll('source')].find((source) => !source.type || v.canPlayType(source.type))?.src;
    if (!url) throw new Error('No video source');
    const resolved = new URL(url, window.document.baseURI);
    if (resolved.protocol !== 'file:') throw new Error('Video harness requires a local media file');
    const filename = fileURLToPath(resolved);
    const changed = s.source !== filename;
    if (changed) {
      const { stdout } = await run(ffprobe, ['-v', 'error', '-show_entries', 'format=duration:stream=codec_name,codec_type', '-of', 'json', filename], { timeout: 30000 });
      const metadata = JSON.parse(stdout);
      s.duration = Number(metadata.format.duration);
      const codec = metadata.streams?.find((stream) => stream.codec_type === 'video')?.codec_name;
      // FFmpeg's native VP8/VP9 decoders discard WebM's separate alpha plane.
      s.decoder = codec === 'vp8' ? ['-c:v', 'libvpx'] : codec === 'vp9' ? ['-c:v', 'libvpx-vp9'] : [];
      s.source = filename;
    }
    const { stdout } = await run(ffmpeg, ['-v', 'error', '-threads', '1', '-ss', String(time), ...s.decoder, '-i', filename, '-frames:v', '1', '-threads', '1', '-f', 'image2pipe', '-c:v', 'png', 'pipe:1'], { encoding: 'buffer', maxBuffer: 64 * 1024 * 1024, timeout: 30000 });
    v.__rgba = decodeImage(stdout);
    s.time = time;
    s.ready = 4;
    if (changed) event(v, 'loadedmetadata');
    event(v, 'loadeddata');
    event(v, 'canplay');
    event(v, 'canplaythrough');
  };
  const prepare = (v, time = state(v).time) => {
    const s = state(v);
    const previous = s.pending ?? Promise.resolve();
    const p = previous.catch(() => {}).then(() => loadFrame(v, time));
    s.pending = p;
    p.finally(() => { if (s.pending === p) s.pending = null; }).catch(() => {});
    return p;
  };
  proto.canPlayType = function (type) {
    // HEVC auxiliary alpha tracks are not supported by this decoder.
    if (/\b(?:hvc1|hev1)\b/i.test(type)) return '';
    return /^video\/(mp4|webm|ogg)(?:;|$)/i.test(type) ? 'probably' : '';
  };
  proto.play = async function () {
    const s = state(this);
    await prepare(this);
    s.paused = false;
    event(this, 'play');
    event(this, 'playing');
    event(this, 'timeupdate');
  };
  proto.pause = function () { state(this).paused = true; event(this, 'pause'); };
  proto.load = function () { prepare(this, 0).catch((e) => { state(this).error = e; event(this, 'error'); }); };
  for (const [name, getter] of Object.entries({
    paused: (v) => state(v).paused, readyState: (v) => state(v).ready,
    duration: (v) => state(v).duration, error: (v) => state(v).error ?? null,
    currentSrc: (v) => v.src || [...v.querySelectorAll('source')].find((source) => !source.type || v.canPlayType(source.type))?.src || '',
  })) Object.defineProperty(proto, name, { configurable: true, get() { return getter(this); } });
  Object.defineProperty(proto, 'currentTime', { configurable: true, get() { return state(this).time; }, set(time) {
    const s = state(this);
    s.time = Number(time);
    event(this, 'seeking');
    prepare(this, s.time).then(() => { event(this, 'timeupdate'); event(this, 'seeked'); }, (e) => { s.error = e; event(this, 'error'); });
  } });
  for (const [name, key] of [['videoWidth', 'width'], ['videoHeight', 'height']]) {
    Object.defineProperty(window.HTMLVideoElement.prototype, name, { configurable: true, get() { return this.__rgba?.[key] ?? 0; } });
  }
  proto.requestVideoFrameCallback = function (cb) {
    const s = state(this);
    const id = window.setTimeout(() => (s.pending ?? Promise.resolve()).then(() => cb(window.performance.now(), { mediaTime: s.time, width: this.videoWidth, height: this.videoHeight, presentedFrames: 1 })), 0);
    return id;
  };
  proto.cancelVideoFrameCallback = (id) => window.clearTimeout(id);
}
