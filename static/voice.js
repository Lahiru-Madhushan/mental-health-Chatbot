/* Real-time voice client: Silero VAD (local) -> WebSocket -> streamed TTS audio -> lip-synced avatar. */
(() => {
  const $ = (id) => document.getElementById(id);
  const el = {
    avatar: $('avatar'), glow: $('glow'), pill: $('statePill'), you: $('youLine'), bot: $('botLine'),
    start: $('startBtn'), mute: $('muteBtn'), stop: $('stopBtn'), meterWrap: $('meterWrap'), meter: $('meter'),
    form: $('textForm'), input: $('textInput'), remember: $('remember'), deleteMem: $('deleteMem'),
    latency: $('latency'), crisis: $('crisis'), crisisList: $('crisisList'),
  };
  const LABELS = { idle: 'Ready when you are', connecting: 'Connecting…', listening: 'Listening…', thinking: 'Thinking…', speaking: 'Speaking' };

  const avatar = new MaleAvatar(el.avatar);
  avatar.load('/static/avatar-male.svg');

  let ws = null, audioCtx = null, gain = null, analyser = null, vad = null;
  let state = 'idle', muted = false, running = false;
  let nextTime = 0, serverDone = true, pendingAudio = null;
  const sources = new Set();
  let tSent = 0, awaitingFirstSound = false, lastClientLatency = null;
  const debug = (window.__voiceDebug = { events: [], get state() { return state; } });

  // ---------- helpers ----------
  function setState(s) {
    state = s;
    el.pill.textContent = LABELS[s] || s;
    el.pill.className = 'pill ' + s;
    avatar.setState(s);
  }
  const send = (obj) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); };
  function userId() {
    let id = localStorage.getItem('uid');
    if (!id) { id = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2)); localStorage.setItem('uid', id); }
    return id.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 64);
  }
  const floatToInt16 = (f32) => {
    const out = new Int16Array(f32.length);
    for (let i = 0; i < f32.length; i++) { const s = Math.max(-1, Math.min(1, f32[i])); out[i] = s < 0 ? s * 32768 : s * 32767; }
    return out;
  };

  // ---------- playback ----------
  function playPcm(buf, sr) {
    const i16 = new Int16Array(buf);
    if (!i16.length || !audioCtx) return;
    const f32 = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
    const ab = audioCtx.createBuffer(1, f32.length, sr);
    ab.copyToChannel(f32, 0);
    const src = audioCtx.createBufferSource();
    src.buffer = ab;
    src.connect(gain);
    const startAt = Math.max(audioCtx.currentTime + 0.02, nextTime);
    src.start(startAt);
    nextTime = startAt + ab.duration;
    sources.add(src);
    src.onended = () => {
      sources.delete(src);
      if (sources.size === 0 && serverDone) { setState('listening'); avatar.setEmotion('calm'); }
    };
    setState('speaking');
    if (awaitingFirstSound) {
      awaitingFirstSound = false;
      const wait = Math.max(0, (startAt - audioCtx.currentTime) * 1000);
      lastClientLatency = performance.now() + wait - tSent;
    }
  }

  function stopPlayback() {
    for (const s of sources) { try { s.onended = null; s.stop(); } catch (_) { /* already stopped */ } }
    sources.clear();
    nextTime = 0;
    if (gain) gain.gain.setTargetAtTime(1, audioCtx.currentTime, 0.01);
  }

  // ---------- websocket ----------
  function connect() {
    return new Promise((resolve, reject) => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      ws = new WebSocket(`${proto}://${location.host}/ws`);
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => send({ type: 'hello', user_id: userId(), remember: el.remember.checked });
      ws.onerror = () => reject(new Error('Could not reach the server'));
      ws.onclose = () => { if (running) { running = false; setState('idle'); el.bot.textContent = 'Connection closed.'; resetButtons(); } };
      ws.onmessage = (ev) => {
        if (typeof ev.data !== 'string') {
          if (pendingAudio) { playPcm(ev.data, pendingAudio.sr); pendingAudio = null; }
          return;
        }
        const msg = JSON.parse(ev.data);
        debug.events.push(msg.type + (msg.value ? ':' + msg.value : ''));
        if (msg.type === 'ready') resolve();
        handle(msg);
      };
    });
  }

  function handle(msg) {
    switch (msg.type) {
      case 'audio': pendingAudio = { sr: msg.sr }; break;
      case 'transcript': el.you.textContent = '“' + msg.text + '”'; el.bot.textContent = ''; serverDone = false; break;
      case 'reply_text': el.bot.textContent += msg.text; break;
      case 'emotion': avatar.setEmotion(msg.value); break;
      case 'state':
        if (msg.value === 'thinking') { serverDone = false; if (sources.size === 0) setState('thinking'); }
        else if (msg.value === 'speaking') { serverDone = false; }
        else if (msg.value === 'listening' && sources.size === 0) { setState('listening'); }
        break;
      case 'turn_done':
        serverDone = true;
        if (msg.empty) { awaitingFirstSound = false; }
        if (sources.size === 0 && running) { setState('listening'); }
        break;
      case 'timing': showLatency(msg); break;
      case 'crisis': showCrisis(msg.lines || []); break;
      case 'memory_deleted': el.bot.textContent = 'Your saved notes have been deleted.'; break;
      case 'error': el.bot.textContent = 'Something went wrong: ' + msg.message; break;
      default: break;
    }
  }

  function showLatency(t) {
    const s = (ms) => (ms == null ? '–' : (ms / 1000).toFixed(2) + 's');
    const heard = lastClientLatency != null ? `you stopped → first sound ${s(lastClientLatency)} · ` : '';
    el.latency.textContent = `Latency: ${heard}hear ${s(t.stt_ms)} · retrieve ${s(t.retrieve_ms)} · AI first words ${s(t.ttft_ms)} · voice ready ${s(t.first_audio_ms)}`;
    debug.lastTiming = t;
  }

  function showCrisis(lines) {
    el.crisisList.innerHTML = '';
    for (const l of lines) {
      const li = document.createElement('li');
      li.textContent = `${l.name}: ${l.number}`;
      el.crisisList.appendChild(li);
    }
    el.crisis.hidden = false;
  }

  // ---------- lip-sync loop ----------
  const tbuf = new Float32Array(1024);
  const fbuf = new Uint8Array(512);
  function loop() {
    requestAnimationFrame(loop);
    if (!analyser) return;
    let level = 0, bright = 0.5;
    if (sources.size > 0) {
      analyser.getFloatTimeDomainData(tbuf);
      let sum = 0;
      for (let i = 0; i < tbuf.length; i++) sum += tbuf[i] * tbuf[i];
      level = Math.sqrt(sum / tbuf.length);
      analyser.getByteFrequencyData(fbuf);
      const maxBin = Math.max(8, Math.floor(4000 / (audioCtx.sampleRate / analyser.fftSize)));
      let num = 0, den = 0;
      for (let i = 1; i < maxBin; i++) { num += i * fbuf[i]; den += fbuf[i]; }
      if (den > 0) bright = Math.min(1, (num / den / maxBin) * 2.4);
    }
    avatar.setAudioLevel(level * 3.2, bright);
    el.glow.style.setProperty('--level', Math.min(1, level * 4).toFixed(3));
  }
  requestAnimationFrame(loop);

  // ---------- VAD ----------
  async function startVAD() {
    vad = await window.vad.MicVAD.new({
      model: 'v5',
      baseAssetPath: '/static/vendor/vad/',
      onnxWASMBasePath: '/static/vendor/vad/',
      ortConfig: (ort) => { ort.env.wasm.numThreads = 1; },
      getStream: () => navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      }),
      positiveSpeechThreshold: 0.5,
      negativeSpeechThreshold: 0.35,
      redemptionMs: 550, // pause length that ends an utterance: lower = snappier but may cut you off mid-thought
      minSpeechMs: 300,
      preSpeechPadMs: 250,
      onFrameProcessed: (p) => { el.meter.style.width = Math.round(p.isSpeech * 100) + '%'; },
      onSpeechStart: () => { if (state === 'speaking' && gain) gain.gain.setTargetAtTime(0.25, audioCtx.currentTime, 0.02); },
      onVADMisfire: () => { if (gain) gain.gain.setTargetAtTime(1, audioCtx.currentTime, 0.05); },
      onSpeechRealStart: () => {
        if (state === 'speaking' || state === 'thinking') {
          stopPlayback();
          send({ type: 'interrupt' });
          setState('listening');
        }
      },
      onSpeechEnd: (audio) => {
        if (!ws || ws.readyState !== 1) return;
        ws.send(floatToInt16(audio).buffer);
        tSent = performance.now();
        awaitingFirstSound = true;
        serverDone = false;
        setState('thinking');
        avatar.nod();
        el.you.textContent = '…';
      },
    });
    await vad.start();
  }

  // ---------- UI actions ----------
  function resetButtons() {
    el.start.hidden = false; el.start.disabled = false;
    el.mute.hidden = true; el.stop.hidden = true; el.meterWrap.hidden = true;
  }

  async function startConversation() {
    el.start.disabled = true;
    setState('connecting');
    try {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });
      await audioCtx.resume();
      gain = audioCtx.createGain();
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      gain.connect(analyser);
      analyser.connect(audioCtx.destination);
      await connect();
      running = true;
      try { await startVAD(); el.meterWrap.hidden = false; }
      catch (e) { el.bot.textContent = 'Microphone unavailable (' + (e.message || e) + '). You can still type below.'; }
      el.start.hidden = true; el.mute.hidden = false; el.stop.hidden = false;
      serverDone = false;
      send({ type: 'start' });
    } catch (e) {
      setState('idle');
      el.bot.textContent = 'Could not start: ' + (e.message || e);
      resetButtons();
    }
  }

  async function endConversation() {
    running = false;
    stopPlayback();
    try { if (vad) await vad.destroy(); } catch (_) { /* ignore */ }
    vad = null;
    if (ws) { try { ws.close(); } catch (_) { /* ignore */ } ws = null; }
    if (audioCtx) { try { await audioCtx.close(); } catch (_) { /* ignore */ } audioCtx = null; analyser = null; }
    muted = false; el.mute.textContent = 'Mute mic'; el.mute.classList.remove('muted-on');
    setState('idle');
    resetButtons();
  }

  async function toggleMute() {
    if (!vad) return;
    muted = !muted;
    if (muted) { await vad.pause(); el.meter.style.width = '0'; } else { await vad.start(); }
    el.mute.textContent = muted ? 'Unmute mic' : 'Mute mic';
    el.mute.classList.toggle('muted-on', muted);
  }

  el.start.addEventListener('click', startConversation);
  el.stop.addEventListener('click', endConversation);
  el.mute.addEventListener('click', toggleMute);
  el.form.addEventListener('submit', (e) => {
    e.preventDefault();
    const text = el.input.value.trim();
    if (!text) return;
    if (!ws || ws.readyState !== 1) { el.bot.textContent = 'Press “Start conversation” first.'; return; }
    if (state === 'speaking' || state === 'thinking') { stopPlayback(); send({ type: 'interrupt' }); }
    el.input.value = '';
    el.you.textContent = '“' + text + '”';
    tSent = performance.now(); awaitingFirstSound = true; serverDone = false;
    setState('thinking');
    send({ type: 'text', text });
  });
  el.remember.checked = localStorage.getItem('remember') === '1';
  el.remember.addEventListener('change', () => { localStorage.setItem('remember', el.remember.checked ? '1' : '0'); send({ type: 'set_remember', remember: el.remember.checked }); });
  el.deleteMem.addEventListener('click', () => { if (ws && ws.readyState === 1) send({ type: 'delete_memory' }); else el.bot.textContent = 'Start a conversation first, then delete.'; });
  window.addEventListener('beforeunload', () => { try { if (ws) ws.close(); } catch (_) { /* ignore */ } });
})();
