/* Animated male counsellor avatar (SVG). Drives blinking, gaze, emotion, breathing, nods and
   audio-driven lip-sync. API: load(url), setState(s), setEmotion(e), setAudioLevel(level, brightness), nod().
   To swap in a 3D (VRM) avatar later, keep this same API. */
(function (global) {
  const EMOTIONS = {
    neutral:     { smile: 0.12, browRaise: 0,  browTilt: 0,  cheek: 0 },
    warm:        { smile: 0.5,  browRaise: -1, browTilt: 3,  cheek: 0.25 },
    concern:     { smile: -0.1, browRaise: -3, browTilt: 11, cheek: 0 },
    calm:        { smile: 0.25, browRaise: 1,  browTilt: -1, cheek: 0.06 },
    encouraging: { smile: 0.7,  browRaise: -4, browTilt: 4,  cheek: 0.3 },
  };
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const rand = (a, b) => a + Math.random() * (b - a);
  const ease = (dt, rate) => 1 - Math.exp(-dt * rate);

  class MaleAvatar {
    constructor(host) {
      this.host = host;
      this.state = 'idle';
      this.cur = { ...EMOTIONS.neutral };
      this.tgt = { ...EMOTIONS.neutral };
      this.level = 0;
      this.bright = 0.5;
      this.mouthOpen = 0;
      this.mouthWidth = 1;
      this.blinkAt = 1.5;
      this.blinkT = -1;
      this.gaze = { x: 0, y: 0 };
      this.gazeTgt = { x: 0, y: 0 };
      this.gazeAt = 1;
      this.nodT = -1;
      this.t = 0;
      this.last = 0;
      this.el = {};
      this.ready = false;
    }

    async load(url) {
      const res = await fetch(url);
      this.host.innerHTML = await res.text();
      this.svg = this.host.querySelector('svg');
      this.svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
      const ids = ['head', 'torso', 'browL', 'browR', 'irisL', 'irisR', 'pupilL', 'pupilR', 'glintL', 'glintR',
        'lidL', 'lidR', 'lashL', 'lashR', 'cheekL', 'cheekR', 'smileL', 'smileR', 'mouthInner',
        'mouthClipPath', 'teeth', 'tongue', 'lowerLip', 'lipLine'];
      for (const id of ids) this.el[id] = this.svg.getElementById(id);
      this.ready = true;
      requestAnimationFrame((ts) => this._tick(ts));
    }

    setState(state) {
      this.state = state;
      if (state === 'thinking') this.gazeTgt = { x: -0.55, y: -0.75 };
      else if (state === 'listening' || state === 'idle') this.gazeTgt = { x: 0, y: 0 };
    }

    setEmotion(name) {
      this.tgt = { ...(EMOTIONS[name] || EMOTIONS.neutral) };
    }

    setAudioLevel(level, brightness) {
      this.level = level;
      if (brightness != null) this.bright = brightness;
    }

    nod() { this.nodT = 0; }

    _tick(ts) {
      const now = ts / 1000;
      const dt = clamp(now - (this.last || now), 0.001, 0.05);
      this.last = now;
      this.t += dt;
      this._update(dt);
      requestAnimationFrame((t) => this._tick(t));
    }

    _update(dt) {
      const e = this.el;
      const t = this.t;
      const speaking = this.state === 'speaking';
      const thinking = this.state === 'thinking';

      // expression
      const k = ease(dt, 5);
      for (const key of Object.keys(this.cur)) this.cur[key] = lerp(this.cur[key], this.tgt[key], k);
      const smile = this.cur.smile;

      // mouth (audio-driven)
      const target = speaking ? clamp((this.level - 0.015) * 7, 0, 1) : 0;
      const rate = target > this.mouthOpen ? 38 : 16;
      this.mouthOpen = lerp(this.mouthOpen, target, ease(dt, rate));
      let width = 1 + (this.bright - 0.45) * 0.55 - this.mouthOpen * 0.16;
      if (this.bright < 0.35 && this.mouthOpen > 0.3) width *= 0.86; // rounder for low "oo/oh" sounds
      this.mouthWidth = lerp(this.mouthWidth, clamp(width, 0.78, 1.25), ease(dt, 20));
      this._drawMouth(this.mouthOpen, this.mouthWidth, smile);

      // blink
      if (this.blinkT < 0 && t > this.blinkAt) { this.blinkT = 0; this.blinkAt = t + rand(2.2, 5.5); }
      let closed = 0;
      if (this.blinkT >= 0) {
        this.blinkT += dt;
        const p = this.blinkT / 0.16;
        closed = p >= 1 ? 0 : Math.sin(Math.PI * p);
        if (p >= 1) this.blinkT = -1;
      }
      const squint = Math.max(0, smile) * 4 + (thinking ? 2 : 0);
      const lidH = clamp(closed * 30 + squint, 0, 30);
      for (const side of ['L', 'R']) {
        e['lid' + side].setAttribute('height', lidH.toFixed(2));
        e['lash' + side].setAttribute('transform', `translate(0,${(lidH * 0.3).toFixed(2)}) scale(1,${(1 - closed * 0.5).toFixed(3)})`);
      }

      // gaze
      if (t > this.gazeAt) {
        if (thinking) { this.gazeTgt = { x: rand(-0.7, -0.3), y: rand(-0.9, -0.5) }; this.gazeAt = t + rand(0.8, 1.6); }
        else {
          const away = speaking && Math.random() < 0.25;
          this.gazeTgt = away ? { x: rand(-0.6, 0.6), y: rand(-0.3, 0.3) } : { x: rand(-0.12, 0.12), y: rand(-0.08, 0.08) };
          this.gazeAt = t + (away ? rand(0.4, 0.8) : rand(1.2, 3));
        }
      }
      this.gaze.x = lerp(this.gaze.x, this.gazeTgt.x, ease(dt, 12));
      this.gaze.y = lerp(this.gaze.y, this.gazeTgt.y, ease(dt, 12));
      const ix = (this.gaze.x * 5).toFixed(2), iy = (this.gaze.y * 3).toFixed(2);
      for (const side of ['L', 'R']) {
        e['iris' + side].setAttribute('cx', ix); e['iris' + side].setAttribute('cy', iy);
        e['pupil' + side].setAttribute('cx', ix); e['pupil' + side].setAttribute('cy', iy);
        e['glint' + side].setAttribute('cx', (3 + this.gaze.x * 5).toFixed(2));
        e['glint' + side].setAttribute('cy', (-3 + this.gaze.y * 3).toFixed(2));
      }

      // brows
      const extraRaise = (thinking ? -2 : 0) + (speaking ? -this.mouthOpen * 2.5 : 0) + (this.state === 'listening' ? -1 : 0);
      const browY = 203 + this.cur.browRaise + extraRaise;
      const tilt = this.cur.browTilt + (thinking ? 3 : 0);
      e.browL.setAttribute('transform', `translate(160,${browY.toFixed(2)}) rotate(${-tilt})`);
      e.browR.setAttribute('transform', `translate(240,${(browY - (thinking ? 2 : 0)).toFixed(2)}) scale(-1,1) rotate(${-tilt})`);

      // cheeks / smile lines
      const warmth = clamp(Math.max(0, smile) * 1.1, 0, 1);
      e.cheekL.setAttribute('opacity', (this.cur.cheek).toFixed(3));
      e.cheekR.setAttribute('opacity', (this.cur.cheek).toFixed(3));
      e.smileL.setAttribute('opacity', (warmth * 0.55).toFixed(3));
      e.smileR.setAttribute('opacity', (warmth * 0.55).toFixed(3));

      // head + body motion
      let nod = 0;
      if (this.nodT >= 0) {
        this.nodT += dt;
        const p = this.nodT / 0.55;
        nod = p >= 1 ? 0 : Math.sin(Math.PI * p) * 6;
        if (p >= 1) this.nodT = -1;
      }
      const breath = Math.sin(t * 1.4);
      const rot = Math.sin(t * 0.5) * 0.9 + Math.sin(t * 0.23) * 0.6 + (thinking ? 3.2 : 0) + (this.cur.browTilt > 8 ? 2.2 : 0)
        + (speaking ? Math.sin(t * 5.1) * this.mouthOpen * 0.9 : 0);
      const x = Math.sin(t * 0.3) * 1.2;
      const y = breath * 1.0 + nod + (speaking ? this.mouthOpen * 1.6 : 0);
      e.head.setAttribute('transform', `translate(${x.toFixed(2)},${y.toFixed(2)}) rotate(${rot.toFixed(2)},200,345)`);
      e.torso.setAttribute('transform', `translate(0,${(-24 + breath * 0.7).toFixed(2)})`);
    }

    _drawMouth(open, widthF, smile) {
      const e = this.el;
      const cx = 200, cy = 322;
      const w = 34 * widthF;
      const h = open * 24;
      const yc = cy - smile * 7;
      const upper = cy - 6;
      const lower = cy + 3 + h * 1.3;
      const d = `M${(cx - w).toFixed(1)},${yc.toFixed(1)} C${(cx - w * 0.5).toFixed(1)},${upper.toFixed(1)} ${(cx + w * 0.5).toFixed(1)},${upper.toFixed(1)} ${(cx + w).toFixed(1)},${yc.toFixed(1)} `
        + `C${(cx + w * 0.55).toFixed(1)},${lower.toFixed(1)} ${(cx - w * 0.55).toFixed(1)},${lower.toFixed(1)} ${(cx - w).toFixed(1)},${yc.toFixed(1)} Z`;
      e.lipLine.setAttribute('d', d);
      e.mouthInner.setAttribute('d', d);
      e.mouthClipPath.setAttribute('d', d);
      e.mouthInner.setAttribute('opacity', clamp((h - 1.5) / 4, 0, 1).toFixed(2));
      const teethH = h > 5 ? Math.min(9, h * 0.45) : 0;
      e.teeth.setAttribute('x', (cx - w * 0.85).toFixed(1));
      e.teeth.setAttribute('width', (w * 1.7).toFixed(1));
      e.teeth.setAttribute('y', (cy - 6).toFixed(1));
      e.teeth.setAttribute('height', teethH.toFixed(1));
      e.tongue.setAttribute('cy', (cy + h * 0.8 + 4).toFixed(1));
      e.tongue.setAttribute('rx', (w * 0.42).toFixed(1));
      e.tongue.setAttribute('ry', Math.max(0, h * 0.3).toFixed(1));
      const yl = cy + h * 0.98 + 8 - smile * 1.5;
      e.lowerLip.setAttribute('d', `M${(cx - w * 0.5).toFixed(1)},${yl.toFixed(1)} C${(cx - w * 0.25).toFixed(1)},${(yl + 9).toFixed(1)} ${(cx + w * 0.25).toFixed(1)},${(yl + 9).toFixed(1)} ${(cx + w * 0.5).toFixed(1)},${yl.toFixed(1)}`);
    }
  }

  global.MaleAvatar = MaleAvatar;
})(window);
