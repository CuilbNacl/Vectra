// Vectra (拓径) v1.0 — Structured Editable Vector Document Model & Bezier Math Engine
(() => {
  "use strict";

  const KAPPA = 0.5522847498307936;
  let _uid = 1;
  const nextId = (prefix = "item") => `${prefix}_${Date.now().toString(36)}_${(_uid++).toString(36)}`;

  function fmt(n) {
    if (!Number.isFinite(n)) return "0";
    const r = Math.round(n * 100) / 100;
    return Object.is(r, -0) ? "0" : String(r);
  }

  function dist(ax, ay, bx, by) {
    return Math.hypot(bx - ax, by - ay);
  }

  function makeNode(x, y, inX = x, inY = y, outX = x, outY = y, kind = "corner") {
    return { x, y, inX, inY, outX, outY, kind };
  }

  function hasInHandle(n) {
    return Math.hypot(n.inX - n.x, n.inY - n.y) > 0.25;
  }

  function hasOutHandle(n) {
    return Math.hypot(n.outX - n.x, n.outY - n.y) > 0.25;
  }

  function isSegmentStraight(a, b) {
    return !hasOutHandle(a) && !hasInHandle(b);
  }

  function evalCubic(p0, c1, c2, p3, t) {
    const mt = 1 - t;
    const mt2 = mt * mt;
    const t2 = t * t;
    return {
      x: mt2 * mt * p0.x + 3 * mt2 * t * c1.x + 3 * mt * t2 * c2.x + t2 * t * p3.x,
      y: mt2 * mt * p0.y + 3 * mt2 * t * c1.y + 3 * mt * t2 * c2.y + t2 * t * p3.y,
    };
  }

  // Exact De Casteljau split of cubic segment (a -> b) at parameter t in (0, 1)
  function splitSegmentAt(a, b, t) {
    if (isSegmentStraight(a, b)) {
      const mx = a.x + (b.x - a.x) * t;
      const my = a.y + (b.y - a.y) * t;
      return {
        aOutX: a.x,
        aOutY: a.y,
        mid: makeNode(mx, my, mx, my, mx, my, "corner"),
        bInX: b.x,
        bInY: b.y,
      };
    }
    const p0 = { x: a.x, y: a.y };
    const p1 = { x: a.outX, y: a.outY };
    const p2 = { x: b.inX, y: b.inY };
    const p3 = { x: b.x, y: b.y };

    const lerp = (u, v) => ({ x: u.x + (v.x - u.x) * t, y: u.y + (v.y - u.y) * t });
    const q0 = lerp(p0, p1);
    const q1 = lerp(p1, p2);
    const q2 = lerp(p2, p3);
    const r0 = lerp(q0, q1);
    const r1 = lerp(q1, q2);
    const s = lerp(r0, r1);

    return {
      aOutX: q0.x,
      aOutY: q0.y,
      mid: makeNode(s.x, s.y, r0.x, r0.y, r1.x, r1.y, "smooth"),
      bInX: q2.x,
      bInY: q2.y,
    };
  }

  // Direct curve pulling solver: moves cubic segment (a -> b) so B(t) passes directly through (targetX, targetY)
  function pullSegmentDirect(a, b, t, targetX, targetY) {
    const tc = Math.max(0.15, Math.min(0.85, t));
    // If straight line, initialize smooth 1/3 & 2/3 handles first
    if (isSegmentStraight(a, b)) {
      a.outX = a.x + (b.x - a.x) / 3;
      a.outY = a.y + (b.y - a.y) / 3;
      b.inX = a.x + (2 * (b.x - a.x)) / 3;
      b.inY = a.y + (2 * (b.y - a.y)) / 3;
      if (a.kind === "corner") a.kind = "asymmetric";
      if (b.kind === "corner") b.kind = "asymmetric";
    }
    const cur = evalCubic(a, { x: a.outX, y: a.outY }, { x: b.inX, y: b.inY }, b, tc);
    const dx = targetX - cur.x;
    const dy = targetY - cur.y;

    const mt = 1 - tc;
    const b1 = 3 * mt * mt * tc;
    const b2 = 3 * mt * tc * tc;
    const denom = b1 * b1 + b2 * b2;
    if (denom < 1e-6) return;

    // Minimum-norm delta distributed proportionally to Bernstein basis weights b1 & b2
    const w1 = b1 / denom;
    const w2 = b2 / denom;
    a.outX += dx * w1;
    a.outY += dy * w1;
    b.inX += dx * w2;
    b.inY += dy * w2;
  }

  // Compute smooth Catmull-Rom Bezier handles for a node i in a subpath (Smart Curvature mode)
  function computeAutoSmoothHandles(subpath, idx, tension = 0.36) {
    const nodes = subpath.nodes;
    const n = nodes.length;
    if (n < 2) return;
    const cur = nodes[idx];
    const prev = idx > 0 ? nodes[idx - 1] : subpath.closed ? nodes[n - 1] : null;
    const next = idx < n - 1 ? nodes[idx + 1] : subpath.closed ? nodes[0] : null;

    if (!prev && !next) return;
    if (!prev && next) {
      const dx = (next.x - cur.x) * tension;
      const dy = (next.y - cur.y) * tension;
      cur.inX = cur.x;
      cur.inY = cur.y;
      cur.outX = cur.x + dx;
      cur.outY = cur.y + dy;
      return;
    }
    if (prev && !next) {
      const dx = (cur.x - prev.x) * tension;
      const dy = (cur.y - prev.y) * tension;
      cur.inX = cur.x - dx;
      cur.inY = cur.y - dy;
      cur.outX = cur.x;
      cur.outY = cur.y;
      return;
    }

    const tx = next.x - prev.x;
    const ty = next.y - prev.y;
    const tLen = Math.hypot(tx, ty);
    if (tLen < 1e-5) {
      cur.inX = cur.x;
      cur.inY = cur.y;
      cur.outX = cur.x;
      cur.outY = cur.y;
      return;
    }
    const ux = tx / tLen;
    const uy = ty / tLen;
    const dPrev = Math.hypot(cur.x - prev.x, cur.y - prev.y);
    const dNext = Math.hypot(next.x - cur.x, next.y - cur.y);
    const lIn = dPrev * tension;
    const lOut = dNext * tension;
    cur.inX = cur.x - ux * lIn;
    cur.inY = cur.y - uy * lIn;
    cur.outX = cur.x + ux * lOut;
    cur.outY = cur.y + uy * lOut;
  }

  function convertNodeKind(subpath, idx, kind) {
    const node = subpath.nodes[idx];
    if (!node) return;
    node.kind = kind;
    if (kind === "corner") {
      node.inX = node.x;
      node.inY = node.y;
      node.outX = node.x;
      node.outY = node.y;
    } else if (kind === "smooth" || kind === "symmetric") {
      const hasIn = hasInHandle(node);
      const hasOut = hasOutHandle(node);
      if (!hasIn && !hasOut) {
        computeAutoSmoothHandles(subpath, idx, 0.34);
      } else if (hasOut && !hasIn) {
        node.inX = 2 * node.x - node.outX;
        node.inY = 2 * node.y - node.outY;
      } else if (hasIn && !hasOut) {
        node.outX = 2 * node.x - node.inX;
        node.outY = 2 * node.y - node.inY;
      } else {
        // Align along average tangent
        const ax = node.outX - node.inX;
        const ay = node.outY - node.inY;
        const al = Math.hypot(ax, ay) || 1;
        const ux = ax / al;
        const uy = ay / al;
        const lIn = Math.hypot(node.inX - node.x, node.inY - node.y);
        const lOut = Math.hypot(node.outX - node.x, node.outY - node.y);
        const len = kind === "symmetric" ? (lIn + lOut) * 0.5 : null;
        node.inX = node.x - ux * (len ?? lIn);
        node.inY = node.y - uy * (len ?? lIn);
        node.outX = node.x + ux * (len ?? lOut);
        node.outY = node.y + uy * (len ?? lOut);
      }
    }
  }

  // Build exact 4-node cubic Bezier ellipse/circle
  function createEllipseSubpath(cx, cy, rx, ry) {
    const kx = rx * KAPPA;
    const ky = ry * KAPPA;
    return {
      closed: true,
      nodes: [
        makeNode(cx + rx, cy, cx + rx, cy - ky, cx + rx, cy + ky, "symmetric"),
        makeNode(cx, cy + ry, cx + kx, cy + ry, cx - kx, cy + ry, "symmetric"),
        makeNode(cx - rx, cy, cx - rx, cy + ky, cx - rx, cy - ky, "symmetric"),
        makeNode(cx, cy - ry, cx - kx, cy - ry, cx + kx, cy - ry, "symmetric"),
      ],
    };
  }

  function createRectSubpath(x, y, w, h) {
    return {
      closed: true,
      nodes: [
        makeNode(x, y, x, y, x, y, "corner"),
        makeNode(x + w, y, x + w, y, x + w, y, "corner"),
        makeNode(x + w, y + h, x + w, y + h, x + w, y + h, "corner"),
        makeNode(x, y + h, x, y + h, x, y + h, "corner"),
      ],
    };
  }

  // Parse SVG path `d` string into structured editable subpaths[]
  function parsePathDToSubpaths(d) {
    if (!d || typeof d !== "string") return [];
    const tokens = [];
    const re = /([a-zA-Z])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)/g;
    let m;
    while ((m = re.exec(d)) !== null) {
      if (m[1]) tokens.push(m[1]);
      else tokens.push(parseFloat(m[2]));
    }

    const subpaths = [];
    let curSub = null;
    let cmd = "";
    let i = 0;
    let cx = 0, cy = 0, sx = 0, sy = 0;
    let lastCtrl = null;
    let lastQuad = null;

    const finishSub = (closed) => {
      if (!curSub || curSub.nodes.length === 0) {
        curSub = null;
        return;
      }
      curSub.closed = closed;
      // Merge closing duplicate endpoint into start node while preserving incoming handle
      if (closed && curSub.nodes.length > 1) {
        const first = curSub.nodes[0];
        const last = curSub.nodes[curSub.nodes.length - 1];
        if (dist(first.x, first.y, last.x, last.y) < 0.05) {
          first.inX = last.inX;
          first.inY = last.inY;
          curSub.nodes.pop();
        }
      }
      // Infer smooth vs corner node kinds
      for (const nd of curSub.nodes) {
        const hi = hasInHandle(nd);
        const ho = hasOutHandle(nd);
        if (!hi && !ho) {
          nd.kind = "corner";
        } else if (hi && ho) {
          const v1x = nd.inX - nd.x, v1y = nd.inY - nd.y;
          const v2x = nd.outX - nd.x, v2y = nd.outY - nd.y;
          const l1 = Math.hypot(v1x, v1y), l2 = Math.hypot(v2x, v2y);
          const dot = (v1x * v2x + v1y * v2y) / (l1 * l2);
          if (dot < -0.97) {
            nd.kind = Math.abs(l1 - l2) < 0.5 ? "symmetric" : "smooth";
          } else {
            nd.kind = "asymmetric";
          }
        } else {
          nd.kind = "asymmetric";
        }
      }
      subpaths.push(curSub);
      curSub = null;
    };

    const nextNum = () => (typeof tokens[i] === "number" ? tokens[i++] : null);

    while (i < tokens.length) {
      if (typeof tokens[i] === "string") {
        cmd = tokens[i++];
      } else if (!cmd) {
        break;
      }

      if (cmd === "M" || cmd === "m") {
        const x = nextNum(), y = nextNum();
        if (x === null || y === null) break;
        if (curSub) finishSub(false);
        cx = cmd === "m" ? cx + x : x;
        cy = cmd === "m" ? cy + y : y;
        sx = cx;
        sy = cy;
        curSub = { closed: false, nodes: [makeNode(cx, cy)] };
        lastCtrl = null;
        lastQuad = null;
        cmd = cmd === "m" ? "l" : "L";
      } else if (cmd === "L" || cmd === "l") {
        const x = nextNum(), y = nextNum();
        if (x === null || y === null) break;
        if (!curSub) curSub = { closed: false, nodes: [makeNode(cx, cy)] };
        cx = cmd === "l" ? cx + x : x;
        cy = cmd === "l" ? cy + y : y;
        curSub.nodes.push(makeNode(cx, cy));
        lastCtrl = null;
        lastQuad = null;
      } else if (cmd === "H" || cmd === "h") {
        const x = nextNum();
        if (x === null) break;
        if (!curSub) curSub = { closed: false, nodes: [makeNode(cx, cy)] };
        cx = cmd === "h" ? cx + x : x;
        curSub.nodes.push(makeNode(cx, cy));
        lastCtrl = null;
        lastQuad = null;
      } else if (cmd === "V" || cmd === "v") {
        const y = nextNum();
        if (y === null) break;
        if (!curSub) curSub = { closed: false, nodes: [makeNode(cx, cy)] };
        cy = cmd === "v" ? cy + y : y;
        curSub.nodes.push(makeNode(cx, cy));
        lastCtrl = null;
        lastQuad = null;
      } else if (cmd === "C" || cmd === "c") {
        const x1 = nextNum(), y1 = nextNum(), x2 = nextNum(), y2 = nextNum(), x = nextNum(), y = nextNum();
        if (y === null) break;
        if (!curSub) curSub = { closed: false, nodes: [makeNode(cx, cy)] };
        const ax1 = cmd === "c" ? cx + x1 : x1;
        const ay1 = cmd === "c" ? cy + y1 : y1;
        const ax2 = cmd === "c" ? cx + x2 : x2;
        const ay2 = cmd === "c" ? cy + y2 : y2;
        const ax = cmd === "c" ? cx + x : x;
        const ay = cmd === "c" ? cy + y : y;
        const prev = curSub.nodes[curSub.nodes.length - 1];
        prev.outX = ax1;
        prev.outY = ay1;
        curSub.nodes.push(makeNode(ax, ay, ax2, ay2, ax, ay, "smooth"));
        lastCtrl = { x: ax2, y: ay2 };
        lastQuad = null;
        cx = ax;
        cy = ay;
      } else if (cmd === "S" || cmd === "s") {
        const x2 = nextNum(), y2 = nextNum(), x = nextNum(), y = nextNum();
        if (y === null) break;
        if (!curSub) curSub = { closed: false, nodes: [makeNode(cx, cy)] };
        const ax1 = lastCtrl ? 2 * cx - lastCtrl.x : cx;
        const ay1 = lastCtrl ? 2 * cy - lastCtrl.y : cy;
        const ax2 = cmd === "s" ? cx + x2 : x2;
        const ay2 = cmd === "s" ? cy + y2 : y2;
        const ax = cmd === "s" ? cx + x : x;
        const ay = cmd === "s" ? cy + y : y;
        const prev = curSub.nodes[curSub.nodes.length - 1];
        prev.outX = ax1;
        prev.outY = ay1;
        curSub.nodes.push(makeNode(ax, ay, ax2, ay2, ax, ay, "smooth"));
        lastCtrl = { x: ax2, y: ay2 };
        lastQuad = null;
        cx = ax;
        cy = ay;
      } else if (cmd === "Q" || cmd === "q") {
        const x1 = nextNum(), y1 = nextNum(), x = nextNum(), y = nextNum();
        if (y === null) break;
        if (!curSub) curSub = { closed: false, nodes: [makeNode(cx, cy)] };
        const qx = cmd === "q" ? cx + x1 : x1;
        const qy = cmd === "q" ? cy + y1 : y1;
        const ax = cmd === "q" ? cx + x : x;
        const ay = cmd === "q" ? cy + y : y;
        const prev = curSub.nodes[curSub.nodes.length - 1];
        prev.outX = cx + (2 / 3) * (qx - cx);
        prev.outY = cy + (2 / 3) * (qy - cy);
        const c2x = ax + (2 / 3) * (qx - ax);
        const c2y = ay + (2 / 3) * (qy - ay);
        curSub.nodes.push(makeNode(ax, ay, c2x, c2y, ax, ay, "smooth"));
        lastQuad = { x: qx, y: qy };
        lastCtrl = null;
        cx = ax;
        cy = ay;
      } else if (cmd === "T" || cmd === "t") {
        const x = nextNum(), y = nextNum();
        if (y === null) break;
        if (!curSub) curSub = { closed: false, nodes: [makeNode(cx, cy)] };
        const qx = lastQuad ? 2 * cx - lastQuad.x : cx;
        const qy = lastQuad ? 2 * cy - lastQuad.y : cy;
        const ax = cmd === "t" ? cx + x : x;
        const ay = cmd === "t" ? cy + y : y;
        const prev = curSub.nodes[curSub.nodes.length - 1];
        prev.outX = cx + (2 / 3) * (qx - cx);
        prev.outY = cy + (2 / 3) * (qy - cy);
        const c2x = ax + (2 / 3) * (qx - ax);
        const c2y = ay + (2 / 3) * (qy - ay);
        curSub.nodes.push(makeNode(ax, ay, c2x, c2y, ax, ay, "smooth"));
        lastQuad = { x: qx, y: qy };
        lastCtrl = null;
        cx = ax;
        cy = ay;
      } else if (cmd === "A" || cmd === "a") {
        const rx = nextNum(), ry = nextNum(), rot = nextNum(), laf = nextNum(), sf = nextNum(), x = nextNum(), y = nextNum();
        if (y === null) break;
        if (!curSub) curSub = { closed: false, nodes: [makeNode(cx, cy)] };
        const ax = cmd === "a" ? cx + x : x;
        const ay = cmd === "a" ? cy + y : y;
        curSub.nodes.push(makeNode(ax, ay));
        cx = ax;
        cy = ay;
        lastCtrl = null;
        lastQuad = null;
      } else if (cmd === "Z" || cmd === "z") {
        finishSub(true);
        cx = sx;
        cy = sy;
        lastCtrl = null;
        lastQuad = null;
        cmd = "";
      } else {
        cmd = "";
      }
    }
    if (curSub) finishSub(false);
    return subpaths;
  }

  function subpathsToPathD(subpaths) {
    const parts = [];
    for (const sp of subpaths) {
      const nodes = sp.nodes;
      if (!nodes || nodes.length === 0) continue;
      let s = `M ${fmt(nodes[0].x)} ${fmt(nodes[0].y)}`;
      const segCount = sp.closed ? nodes.length : nodes.length - 1;
      for (let i = 0; i < segCount; i++) {
        const a = nodes[i];
        const b = nodes[(i + 1) % nodes.length];
        if (isSegmentStraight(a, b)) {
          s += ` L ${fmt(b.x)} ${fmt(b.y)}`;
        } else {
          s += ` C ${fmt(a.outX)} ${fmt(a.outY)} ${fmt(b.inX)} ${fmt(b.inY)} ${fmt(b.x)} ${fmt(b.y)}`;
        }
      }
      if (sp.closed) s += " Z";
      parts.push(s);
    }
    return parts.join(" ");
  }

  function computeItemBBox(item) {
    if (item.type === "text") {
      const lines = (item.text || "").split("\n");
      const maxChars = Math.max(1, ...lines.map((l) => l.length));
      const estW = item.measuredW || Math.max(20, maxChars * item.fontSize * 0.65);
      const estH = item.measuredH || Math.max(item.fontSize, lines.length * item.fontSize * (item.lineHeight || 1.25));
      return { minX: item.x, minY: item.y, maxX: item.x + estW, maxY: item.y + estH, w: estW, h: estH };
    }
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const sp of item.subpaths || []) {
      const nodes = sp.nodes;
      for (let i = 0; i < nodes.length; i++) {
        const a = nodes[i];
        minX = Math.min(minX, a.x);
        minY = Math.min(minY, a.y);
        maxX = Math.max(maxX, a.x);
        maxY = Math.max(maxY, a.y);
        const hasNext = sp.closed || i < nodes.length - 1;
        if (hasNext) {
          const b = nodes[(i + 1) % nodes.length];
          if (!isSegmentStraight(a, b)) {
            for (let k = 1; k < 8; k++) {
              const p = evalCubic(a, { x: a.outX, y: a.outY }, { x: b.inX, y: b.inY }, b, k / 8);
              minX = Math.min(minX, p.x);
              minY = Math.min(minY, p.y);
              maxX = Math.max(maxX, p.x);
              maxY = Math.max(maxY, p.y);
            }
          }
        }
      }
    }
    if (!Number.isFinite(minX)) return { minX: 0, minY: 0, maxX: 0, maxY: 0, w: 0, h: 0 };
    return { minX, minY, maxX, maxY, w: maxX - minX, h: maxY - minY };
  }

  function translateItem(item, dx, dy) {
    if (item.type === "text") {
      item.x += dx;
      item.y += dy;
      return;
    }
    for (const sp of item.subpaths || []) {
      for (const n of sp.nodes) {
        n.x += dx;
        n.y += dy;
        n.inX += dx;
        n.inY += dy;
        n.outX += dx;
        n.outY += dy;
      }
    }
  }

  function scaleItemFromOrigin(item, ox, oy, sx, sy) {
    if (item.type === "text") {
      item.x = ox + (item.x - ox) * sx;
      item.y = oy + (item.y - oy) * sy;
      item.fontSize = Math.max(4, item.fontSize * ((Math.abs(sx) + Math.abs(sy)) * 0.5));
      item.measuredW = null;
      item.measuredH = null;
      return;
    }
    for (const sp of item.subpaths || []) {
      for (const n of sp.nodes) {
        n.x = ox + (n.x - ox) * sx;
        n.y = oy + (n.y - oy) * sy;
        n.inX = ox + (n.inX - ox) * sx;
        n.inY = oy + (n.inY - oy) * sy;
        n.outX = ox + (n.outX - ox) * sx;
        n.outY = oy + (n.outY - oy) * sy;
      }
    }
  }

  function scaleItemForArtboard(item, sx, sy) {
    const sizeRatio = (sx + sy) / 2;
    const fontSize = item.fontSize;
    scaleItemFromOrigin(item, 0, 0, sx, sy);
    if (item.type === "text") {
      item.fontSize = fontSize * sizeRatio;
      if (item.letterSpacing) item.letterSpacing *= sizeRatio;
    }
    if (item.stroke && item.stroke !== "none") item.strokeWidth = (item.strokeWidth || 1) * sizeRatio;
  }

  // Distance & closest t on a segment (a -> b) to point (px, py)
  function closestPointOnSegment(a, b, px, py, samples = 24) {
    if (isSegmentStraight(a, b)) {
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const l2 = dx * dx + dy * dy;
      let t = l2 > 1e-9 ? ((px - a.x) * dx + (py - a.y) * dy) / l2 : 0;
      t = Math.max(0, Math.min(1, t));
      const x = a.x + dx * t;
      const y = a.y + dy * t;
      return { t, x, y, dist: Math.hypot(px - x, py - y) };
    }
    const c1 = { x: a.outX, y: a.outY };
    const c2 = { x: b.inX, y: b.inY };
    let bestT = 0;
    let bestD = Infinity;
    let bestPt = { x: a.x, y: a.y };
    for (let k = 0; k <= samples; k++) {
      const t = k / samples;
      const pt = evalCubic(a, c1, c2, b, t);
      const d = Math.hypot(px - pt.x, py - pt.y);
      if (d < bestD) {
        bestD = d;
        bestT = t;
        bestPt = pt;
      }
    }
    // Refine locally
    let step = 1 / samples;
    for (let iter = 0; iter < 5; iter++) {
      step *= 0.5;
      for (const dt of [-step, step]) {
        const nt = Math.max(0, Math.min(1, bestT + dt));
        const pt = evalCubic(a, c1, c2, b, nt);
        const d = Math.hypot(px - pt.x, py - pt.y);
        if (d < bestD) {
          bestD = d;
          bestT = nt;
          bestPt = pt;
        }
      }
    }
    return { t: bestT, x: bestPt.x, y: bestPt.y, dist: bestD };
  }

  // Ray-casting point-in-path test (even-odd) for clicking filled shapes
  function hasVisiblePaint(paint) {
    const color = (paint || "").trim().toLowerCase();
    if (!color || color === "none" || color === "transparent") return false;
    if (/^#(?:[0-9a-f]{3}0|[0-9a-f]{6}00)$/.test(color)) return false;
    const alpha = /(?:\/\s*|^(?:rgba|hsla)\([^,]+,[^,]+,[^,]+,\s*)([\d.]+)%?\s*\)$/.exec(color);
    return !alpha || Number(alpha[1]) > 0;
  }

  function pointInItem(item, px, py, strokeTol = 4) {
    if (item.opacity <= 0) return false;
    const filled = hasVisiblePaint(item.fill);
    const stroked = hasVisiblePaint(item.stroke);
    if (!filled && !stroked) return false;

    const tol = stroked ? strokeTol + (item.strokeWidth || 1) / 2 : 0;
    const bb = computeItemBBox(item);
    if (px < bb.minX - tol || px > bb.maxX + tol || py < bb.minY - tol || py > bb.maxY + tol) {
      return false;
    }
    if (item.type === "text") return true;

    let winding = 0;
    for (const sp of item.subpaths || []) {
      const nodes = sp.nodes;
      if (nodes.length < 2) continue;
      const segCount = sp.closed || filled ? nodes.length : nodes.length - 1;
      for (let i = 0; i < segCount; i++) {
        const a = nodes[i];
        const b = nodes[(i + 1) % nodes.length];
        // SVG fills open subpaths with an implicit straight closing edge.
        const implicitClose = !sp.closed && i === nodes.length - 1;
        if (stroked && !implicitClose && closestPointOnSegment(a, b, px, py, 24).dist <= tol) {
          return true;
        }

        if (!filled) continue;
        const steps = implicitClose || isSegmentStraight(a, b) ? 1 : 24;
        let prevX = a.x, prevY = a.y;
        for (let k = 1; k <= steps; k++) {
          const p = steps === 1 ? b : evalCubic(a, { x: a.outX, y: a.outY }, { x: b.inX, y: b.inY }, b, k / steps);
          if ((prevY > py) !== (p.y > py)) {
            const xInt = prevX + ((py - prevY) * (p.x - prevX)) / (p.y - prevY);
            if (px < xInt) winding += p.y > prevY ? 1 : -1;
          }
          prevX = p.x;
          prevY = p.y;
        }
      }
    }
    return item.fillRule === "evenodd" ? winding % 2 !== 0 : winding !== 0;
  }

  // Default 4 Scheme-B layers + Custom Edit layer
  function createDefaultLayers() {
    return [
      { id: "Layer_Main_Geometry", name: "Layer_Main_Geometry", visible: true, locked: false, builtin: true },
      { id: "Layer_Halftone_Dots", name: "Layer_Halftone_Dots", visible: true, locked: false, builtin: true },
      { id: "Layer_Halftone_Holes", name: "Layer_Halftone_Holes", visible: true, locked: false, builtin: true },
      { id: "Layer_Texture_Grid", name: "Layer_Texture_Grid", visible: true, locked: false, builtin: true },
      { id: "Layer_Custom_Edit", name: "Layer_Custom_Edit", visible: true, locked: false, builtin: false },
    ];
  }

  function createDocument(width = 1024, height = 1024) {
    return {
      width,
      height,
      layers: createDefaultLayers(),
      activeLayerId: "Layer_Custom_Edit",
      items: [],
      undoStack: [],
      redoStack: [],
    };
  }

  function cloneSnapshot(doc) {
    return JSON.stringify({
      width: doc.width,
      height: doc.height,
      layers: doc.layers,
      activeLayerId: doc.activeLayerId,
      items: doc.items,
    });
  }

  function pushHistory(doc) {
    const snap = cloneSnapshot(doc);
    if (doc.undoStack.length > 0 && doc.undoStack[doc.undoStack.length - 1] === snap) return;
    doc.undoStack.push(snap);
    if (doc.undoStack.length > 60) doc.undoStack.shift();
    doc.redoStack = [];
  }

  function undoDoc(doc) {
    if (doc.undoStack.length === 0) return false;
    doc.redoStack.push(cloneSnapshot(doc));
    const prev = JSON.parse(doc.undoStack.pop());
    doc.width = prev.width;
    doc.height = prev.height;
    doc.layers = prev.layers;
    doc.activeLayerId = prev.activeLayerId;
    doc.items = prev.items;
    return true;
  }

  function redoDoc(doc) {
    if (doc.redoStack.length === 0) return false;
    doc.undoStack.push(cloneSnapshot(doc));
    const next = JSON.parse(doc.redoStack.pop());
    doc.width = next.width;
    doc.height = next.height;
    doc.layers = next.layers;
    doc.activeLayerId = next.activeLayerId;
    doc.items = next.items;
    return true;
  }

  // Parse an SVG string produced by Rust vectorizer into editable VectorItems,
  // optionally preserving manual items on custom layers!
  function importSvgIntoDoc(doc, svgStr, preserveCustomLayers = true, sx = 1, sy = sx) {
    const parser = new DOMParser();
    const xml = parser.parseFromString(svgStr, "image/svg+xml");
    const svgEl = xml.querySelector("svg");
    if (!svgEl) return;

    const vb = (svgEl.getAttribute("viewBox") || "").trim().split(/[\s,]+/).map(Number);
    if (vb.length === 4 && vb[2] > 0 && vb[3] > 0) {
      doc.width = vb[2];
      doc.height = vb[3];
    }

    const preservedItems = preserveCustomLayers
      ? doc.items.filter((it) => {
          const layer = doc.layers.find((l) => l.id === it.layerId);
          return it.manual || (layer && !layer.builtin);
        })
      : [];

    // Ensure default layers exist while keeping any extra custom layers
    const existingCustomLayers = doc.layers.filter((l) => !l.builtin);
    const baseLayers = createDefaultLayers().filter((l) => l.builtin);
    if (existingCustomLayers.length === 0) {
      existingCustomLayers.push({
        id: "Layer_Custom_Edit",
        name: "Layer_Custom_Edit",
        visible: true,
        locked: false,
        builtin: false,
      });
    }
    // Preserve visibility/lock state of builtin layers
    for (const bl of baseLayers) {
      const old = doc.layers.find((l) => l.id === bl.id);
      if (old) {
        bl.visible = old.visible;
        bl.locked = old.locked;
      }
    }
    doc.layers = [...baseLayers, ...existingCustomLayers];

    const newItems = [];
    const groups = svgEl.querySelectorAll("g[id]");
    groups.forEach((g) => {
      const layerId = g.getAttribute("id") || "Layer_Main_Geometry";
      const groupFill = g.getAttribute("fill") || "#000000";
      const groupRule = g.getAttribute("fill-rule") || "nonzero";

      for (const child of Array.from(g.children)) {
        const tag = child.tagName.toLowerCase();
        const fill = child.getAttribute("fill") || groupFill;
        const fillRule = child.getAttribute("fill-rule") || groupRule;
        const stroke = child.getAttribute("stroke") || "none";
        const strokeWidth = parseFloat(child.getAttribute("stroke-width") || "0") || 0;

        if (tag === "path") {
          const d = child.getAttribute("d") || "";
          const subpaths = parsePathDToSubpaths(d);
          if (subpaths.length > 0) {
            newItems.push({
              id: nextId("path"),
              type: "path",
              layerId,
              name: "矢量路径",
              fill,
              fillRule,
              stroke,
              strokeWidth,
              opacity: 1,
              subpaths,
              manual: false,
            });
          }
        } else if (tag === "circle") {
          const cx = parseFloat(child.getAttribute("cx") || "0");
          const cy = parseFloat(child.getAttribute("cy") || "0");
          const r = parseFloat(child.getAttribute("r") || "0");
          if (r > 0) {
            newItems.push({
              id: nextId("circle"),
              type: "path",
              primitive: "circle",
              layerId,
              name: "半调圆",
              fill,
              fillRule: "nonzero",
              stroke,
              strokeWidth,
              opacity: 1,
              subpaths: [createEllipseSubpath(cx, cy, r, r)],
              manual: false,
            });
          }
        } else if (tag === "rect") {
          const x = parseFloat(child.getAttribute("x") || "0");
          const y = parseFloat(child.getAttribute("y") || "0");
          const w = parseFloat(child.getAttribute("width") || "0");
          const h = parseFloat(child.getAttribute("height") || "0");
          const tf = child.getAttribute("transform") || "";
          let sp = createRectSubpath(x, y, w, h);
          const rotM = /rotate\(\s*([+-]?[\d.]+)(?:[\s,]+([+-]?[\d.]+)[\s,]+([+-]?[\d.]+))?\s*\)/.exec(tf);
          if (rotM) {
            const rad = (parseFloat(rotM[1]) * Math.PI) / 180;
            const rx = rotM[2] != null ? parseFloat(rotM[2]) : x + w * 0.5;
            const ry = rotM[3] != null ? parseFloat(rotM[3]) : y + h * 0.5;
            const c = Math.cos(rad), s = Math.sin(rad);
            for (const nd of sp.nodes) {
              const dx = nd.x - rx, dy = nd.y - ry;
              nd.x = nd.inX = nd.outX = rx + dx * c - dy * s;
              nd.y = nd.inY = nd.outY = ry + dx * s + dy * c;
            }
          }
          newItems.push({
            id: nextId("rect"),
            type: "path",
            primitive: "rect",
            layerId,
            name: "方形图元",
            fill,
            fillRule: "nonzero",
            stroke,
            strokeWidth,
            opacity: 1,
            subpaths: [sp],
            manual: false,
          });
        }
      }
    });

    if (sx !== 1 || sy !== 1) {
      for (const it of preservedItems) scaleItemForArtboard(it, sx, sy);
      for (const stack of [doc.undoStack, doc.redoStack]) {
        for (let i = 0; i < stack.length; i++) {
          const snapshot = JSON.parse(stack[i]);
          snapshot.width *= sx;
          snapshot.height *= sy;
          for (const it of snapshot.items) scaleItemForArtboard(it, sx, sy);
          stack[i] = JSON.stringify(snapshot);
        }
      }
    }
    doc.items = [...newItems, ...preservedItems];
  }

  function escapeXml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Render live SVG markup (both for viewport display and for clean .svg file export)
  function serializeDocToSvg(doc, opts = {}) {
    const forExport = Boolean(opts.forExport);
    const overlayTint = opts.overlayTint || null;
    const w = Math.max(1, doc.width || 1024);
    const h = Math.max(1, doc.height || 1024);

    let out = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${fmt(w)} ${fmt(h)}" width="${fmt(w)}" height="${fmt(h)}">\n`;

    for (const layer of doc.layers) {
      if (forExport && !layer.visible) continue;
      const layerItems = doc.items.filter((it) => it.layerId === layer.id);
      const dispStyle = !layer.visible && !forExport ? ' style="display:none"' : "";
      out += `  <g id="${escapeXml(layer.id)}"${dispStyle}>\n`;

      for (const it of layerItems) {
        const useTint = overlayTint && layer.id !== "Layer_Halftone_Holes";
        const fill = useTint && hasVisiblePaint(it.fill) ? overlayTint : (it.fill || "none");
        const stroke = it.stroke && it.stroke !== "none" ? it.stroke : "none";
        const sw = stroke !== "none" ? ` stroke="${escapeXml(stroke)}" stroke-width="${fmt(it.strokeWidth || 1)}"` : "";
        const op = it.opacity != null && it.opacity < 0.995 ? ` opacity="${fmt(it.opacity)}"` : "";
        const idAttr = forExport ? "" : ` data-item-id="${escapeXml(it.id)}"`;

        if (it.type === "text") {
          const fw = it.bold ? "700" : "400";
          const fs = it.italic ? "italic" : "normal";
          const ls = it.letterSpacing ? ` letter-spacing="${fmt(it.letterSpacing)}px"` : "";
          const lh = (it.lineHeight || 1.25) * it.fontSize;
          const lines = (it.text || "").split("\n");
          const baseY = it.y + it.fontSize * 0.88;
          out += `    <text${idAttr} x="${fmt(it.x)}" y="${fmt(baseY)}" fill="${escapeXml(fill)}"${sw}${op} font-family="${escapeXml(it.fontFamily || "Microsoft YaHei")}" font-size="${fmt(it.fontSize)}" font-weight="${fw}" font-style="${fs}"${ls}>`;
          lines.forEach((line, idx) => {
            if (idx === 0) {
              out += escapeXml(line);
            } else {
              out += `<tspan x="${fmt(it.x)}" dy="${fmt(lh)}">${escapeXml(line)}</tspan>`;
            }
          });
          out += `</text>\n`;
        } else {
          const d = subpathsToPathD(it.subpaths || []);
          if (!d) continue;
          const fr = it.fillRule ? ` fill-rule="${escapeXml(it.fillRule)}"` : "";
          out += `    <path${idAttr} d="${d}" fill="${escapeXml(fill)}"${fr}${sw}${op}/>\n`;
        }
      }
      out += `  </g>\n`;
    }
    out += `</svg>`;
    return out;
  }

  // Convert document to AiLayer[] payload for Rust .ai export (outlining any remaining live text items via async callback!)
  async function serializeDocToAiLayers(doc, outlineTextFn) {
    const outLayers = [];
    const failures = [];
    for (const layer of doc.layers) {
      const layerItems = doc.items.filter((it) => it.layerId === layer.id);
      const aiItems = [];
      for (const it of layerItems) {
        if (it.type === "text") {
          if (!it.text?.trim()) continue;
          try {
            if (!outlineTextFn) throw new Error("文字转曲需要桌面客户端");
            const res = await outlineTextFn(it);
            if (!res?.path_d?.trim()) throw new Error("未生成字形轮廓");
            aiItems.push({
              d: res.path_d,
              fill: it.fill || "#000000",
              fill_rule: "evenodd",
              stroke: it.stroke && it.stroke !== "none" ? it.stroke : null,
              stroke_width: it.strokeWidth || null,
              opacity: it.opacity ?? 1.0,
            });
          } catch (e) {
            failures.push(`「${it.name || it.id}」：${e?.message || e}`);
          }
        } else {
          const d = subpathsToPathD(it.subpaths || []);
          if (!d) continue;
          aiItems.push({
            d,
            fill: it.fill && it.fill !== "none" ? it.fill : null,
            fill_rule: it.fillRule || "evenodd",
            stroke: it.stroke && it.stroke !== "none" ? it.stroke : null,
            stroke_width: it.stroke && it.stroke !== "none" ? (it.strokeWidth || 1.0) : null,
            opacity: it.opacity ?? 1.0,
          });
        }
      }
      outLayers.push({
        id: layer.id,
        name: layer.name,
        visible: layer.visible,
        items: aiItems,
      });
    }
    if (failures.length) throw new Error(`文字转曲失败：${failures.join("；")}`);
    return outLayers;
  }

  function countDocStats(doc) {
    let anchors = 0;
    let lines = 0;
    let curves = 0;
    let paths = 0;
    for (const it of doc.items) {
      if (it.type === "text") continue;
      paths++;
      for (const sp of it.subpaths || []) {
        const n = sp.nodes.length;
        anchors += n;
        const segs = sp.closed ? n : Math.max(0, n - 1);
        for (let i = 0; i < segs; i++) {
          const a = sp.nodes[i];
          const b = sp.nodes[(i + 1) % n];
          if (isSegmentStraight(a, b)) lines++;
          else curves++;
        }
      }
    }
    return { anchors, lines, curves, paths };
  }

  window.VCDoc = {
    nextId,
    fmt,
    dist,
    makeNode,
    hasInHandle,
    hasOutHandle,
    isSegmentStraight,
    evalCubic,
    splitSegmentAt,
    pullSegmentDirect,
    computeAutoSmoothHandles,
    convertNodeKind,
    createEllipseSubpath,
    createRectSubpath,
    parsePathDToSubpaths,
    subpathsToPathD,
    computeItemBBox,
    translateItem,
    scaleItemFromOrigin,
    closestPointOnSegment,
    pointInItem,
    createDefaultLayers,
    createDocument,
    pushHistory,
    undoDoc,
    redoDoc,
    importSvgIntoDoc,
    serializeDocToSvg,
    serializeDocToAiLayers,
    countDocStats,
  };
})();
