// Vectra (拓径) v1.0 — HiDPI Dynamic Rulers, Draggable Guides & Smart Snapping Engine
(() => {
  "use strict";

  const RULER_SIZE = 22;

  function chooseTickStep(scale) {
    // Target ~70-120 screen pixels per major labeled tick
    const raw = 90 / Math.max(0.01, scale);
    const pow10 = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / pow10;
    let major;
    if (norm <= 1.2) major = 1 * pow10;
    else if (norm <= 2.5) major = 2 * pow10;
    else if (norm <= 5.5) major = 5 * pow10;
    else major = 10 * pow10;

    let subDiv = 5;
    if (major === 2 * pow10) subDiv = 4;
    else if (major === 5 * pow10) subDiv = 5;
    else if (major === 10 * pow10) subDiv = 5;
    else subDiv = 5;
    return { major, minor: major / subDiv };
  }

  function formatTickLabel(val) {
    const r = Math.round(val * 100) / 100;
    return Object.is(r, -0) ? "0" : String(r);
  }

  function drawRulers(topCanvas, leftCanvas, viewState, cursorDoc) {
    if (!topCanvas || !leftCanvas) return;
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    const bg = isLight ? "#f3f5f8" : "#111419";
    const border = isLight ? "#d6dce6" : "#262c36";
    const tickMajor = isLight ? "#4b5563" : "#8e9aaf";
    const tickMinor = isLight ? "#94a3b8" : "#3b4454";
    const textColor = isLight ? "#374151" : "#9aa5b8";
    const cursorColor = isLight ? "#1d4ed8" : "#3b82f6";
    const artTint = isLight ? "rgba(29, 78, 216, 0.08)" : "rgba(37, 99, 235, 0.14)";

    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const scale = Math.max(0.05, viewState.scale || 1);
    const { major, minor } = chooseTickStep(scale);

    // 1. Horizontal Top Ruler
    const tw = Math.max(1, topCanvas.clientWidth);
    const th = RULER_SIZE;
    if (topCanvas.width !== Math.round(tw * dpr) || topCanvas.height !== Math.round(th * dpr)) {
      topCanvas.width = Math.round(tw * dpr);
      topCanvas.height = Math.round(th * dpr);
    }
    const tctx = topCanvas.getContext("2d");
    tctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    tctx.fillStyle = bg;
    tctx.fillRect(0, 0, tw, th);

    // Highlight artboard span [0..imgW]
    if (viewState.imgW > 0) {
      const ax0 = viewState.tx;
      const ax1 = viewState.tx + viewState.imgW * scale;
      tctx.fillStyle = artTint;
      tctx.fillRect(ax0, 0, ax1 - ax0, th);
    }

    const startX = Math.floor((-viewState.tx / scale) / minor) * minor;
    const endX = (-viewState.tx + tw) / scale;
    tctx.font = '10px "MiSans", ui-monospace, Consolas, monospace';
    tctx.textBaseline = "top";
    tctx.textAlign = "left";

    for (let x = startX; x <= endX + minor; x += minor) {
      const sx = viewState.tx + x * scale;
      if (sx < -2 || sx > tw + 2) continue;
      const isMajor = Math.abs(Math.round(x / major) * major - x) < minor * 0.15;
      tctx.strokeStyle = isMajor ? tickMajor : tickMinor;
      tctx.lineWidth = 1;
      tctx.beginPath();
      tctx.moveTo(Math.round(sx) + 0.5, isMajor ? 2 : 13);
      tctx.lineTo(Math.round(sx) + 0.5, th);
      tctx.stroke();
      if (isMajor) {
        tctx.fillStyle = textColor;
        tctx.fillText(formatTickLabel(x), Math.round(sx) + 3, 2);
      }
    }

    if (cursorDoc && Number.isFinite(cursorDoc.x)) {
      const cx = viewState.tx + cursorDoc.x * scale;
      tctx.strokeStyle = cursorColor;
      tctx.lineWidth = 1.5;
      tctx.beginPath();
      tctx.moveTo(cx, 0);
      tctx.lineTo(cx, th);
      tctx.stroke();
    }
    tctx.strokeStyle = border;
    tctx.lineWidth = 1;
    tctx.beginPath();
    tctx.moveTo(0, th - 0.5);
    tctx.lineTo(tw, th - 0.5);
    tctx.stroke();

    // 2. Vertical Left Ruler
    const lw = RULER_SIZE;
    const lh = Math.max(1, leftCanvas.clientHeight);
    if (leftCanvas.width !== Math.round(lw * dpr) || leftCanvas.height !== Math.round(lh * dpr)) {
      leftCanvas.width = Math.round(lw * dpr);
      leftCanvas.height = Math.round(lh * dpr);
    }
    const lctx = leftCanvas.getContext("2d");
    lctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    lctx.fillStyle = bg;
    lctx.fillRect(0, 0, lw, lh);

    if (viewState.imgH > 0) {
      const ay0 = viewState.ty;
      const ay1 = viewState.ty + viewState.imgH * scale;
      lctx.fillStyle = artTint;
      lctx.fillRect(0, ay0, lw, ay1 - ay0);
    }

    const startY = Math.floor((-viewState.ty / scale) / minor) * minor;
    const endY = (-viewState.ty + lh) / scale;
    lctx.font = '10px "MiSans", ui-monospace, Consolas, monospace';
    lctx.textBaseline = "top";
    lctx.textAlign = "left";

    for (let y = startY; y <= endY + minor; y += minor) {
      const sy = viewState.ty + y * scale;
      if (sy < -2 || sy > lh + 2) continue;
      const isMajor = Math.abs(Math.round(y / major) * major - y) < minor * 0.15;
      lctx.strokeStyle = isMajor ? tickMajor : tickMinor;
      lctx.lineWidth = 1;
      lctx.beginPath();
      lctx.moveTo(isMajor ? 2 : 13, Math.round(sy) + 0.5);
      lctx.lineTo(lw, Math.round(sy) + 0.5);
      lctx.stroke();
      if (isMajor) {
        lctx.save();
        lctx.translate(2, Math.round(sy) + 3);
        lctx.rotate(Math.PI / 2);
        lctx.fillStyle = textColor;
        lctx.fillText(formatTickLabel(y), 0, -10);
        lctx.restore();
      }
    }

    if (cursorDoc && Number.isFinite(cursorDoc.y)) {
      const cy = viewState.ty + cursorDoc.y * scale;
      lctx.strokeStyle = cursorColor;
      lctx.lineWidth = 1.5;
      lctx.beginPath();
      lctx.moveTo(0, cy);
      lctx.lineTo(lw, cy);
      lctx.stroke();
    }
    lctx.strokeStyle = border;
    lctx.lineWidth = 1;
    lctx.beginPath();
    lctx.moveTo(lw - 0.5, 0);
    lctx.lineTo(lw - 0.5, lh);
    lctx.stroke();
  }

  // Smart Snapping Engine:
  // Snaps document coordinate (x, y) to anchors, ruler guides, artboard edges/center, and shape bbox edges/centers.
  function computeSnap(pt, ctx) {
    const snapCfg = ctx.snapConfig || {};
    const tol = (snapCfg.thresholdPx || 7) / Math.max(0.05, ctx.scale || 1);
    const excludeItemIds = ctx.excludeItemIds || new Set();
    const excludeNodeKey = ctx.excludeNodeKey || null;
    const doc = ctx.doc;

    let x = pt.x;
    let y = pt.y;

    // Optional Shift angle constraint relative to origin point
    if (ctx.shiftKey && ctx.originPt) {
      const dx = x - ctx.originPt.x;
      const dy = y - ctx.originPt.y;
      const len = Math.hypot(dx, dy);
      if (len > 1e-4) {
        const ang = Math.atan2(dy, dx);
        const step = Math.PI / 4; // 0°, 45°, 90°, ...
        const snappedAng = Math.round(ang / step) * step;
        x = ctx.originPt.x + Math.cos(snappedAng) * len;
        y = ctx.originPt.y + Math.sin(snappedAng) * len;
      }
    }

    if (!snapCfg.enabled) {
      return { x, y, guides: [], snappedX: false, snappedY: false, label: "" };
    }

    let bestAnchor = null;
    let bestAnchorD = tol;

    let bestX = null; // { val, dist, kind, refY0, refY1, label }
    let bestY = null; // { val, dist, kind, refX0, refX1, label }

    const considerX = (val, kind, label, refY0 = null, refY1 = null) => {
      const d = Math.abs(x - val);
      if (d <= tol && (!bestX || d < bestX.dist - 1e-6)) {
        bestX = { val, dist: d, kind, label, refY0, refY1 };
      }
    };
    const considerY = (val, kind, label, refX0 = null, refX1 = null) => {
      const d = Math.abs(y - val);
      if (d <= tol && (!bestY || d < bestY.dist - 1e-6)) {
        bestY = { val, dist: d, kind, label, refX0, refX1 };
      }
    };

    // 1. Ruler Guides
    if (snapCfg.guides !== false && Array.isArray(ctx.guides)) {
      for (const g of ctx.guides) {
        if (g.axis === "v") considerX(g.pos, "guide", "参考线");
        else considerY(g.pos, "guide", "参考线");
      }
    }

    // 2. Artboard Edges & Centers
    if (snapCfg.edges !== false && doc && doc.width > 0 && doc.height > 0) {
      considerX(0, "edge", "画板左边", 0, doc.height);
      considerX(doc.width * 0.5, "edge", "画板中线", 0, doc.height);
      considerX(doc.width, "edge", "画板右边", 0, doc.height);
      considerY(0, "edge", "画板上边", 0, doc.width);
      considerY(doc.height * 0.5, "edge", "画板中线", 0, doc.width);
      considerY(doc.height, "edge", "画板下边", 0, doc.width);
    }

    // 3. Anchors & Other Shapes' Bounding Box Edges
    if (doc && Array.isArray(doc.items)) {
      const visibleLayers = new Set(doc.layers.filter((l) => l.visible).map((l) => l.id));
      let anchorBudget = 1600; // cap for huge vectorizations so snapping stays 120fps

      for (const it of doc.items) {
        if (!visibleLayers.has(it.layerId)) continue;
        const excludedItem = excludeItemIds.has(it.id);

        // BBox edge snap against other objects
        if (snapCfg.edges !== false && !excludedItem) {
          const bb = window.VCDoc.computeItemBBox(it);
          if (bb.w > 0 || bb.h > 0) {
            considerX(bb.minX, "edge", "边缘", bb.minY, bb.maxY);
            considerX(bb.minX + bb.w * 0.5, "edge", "中心", bb.minY, bb.maxY);
            considerX(bb.maxX, "edge", "边缘", bb.minY, bb.maxY);
            considerY(bb.minY, "edge", "边缘", bb.minX, bb.maxX);
            considerY(bb.minY + bb.h * 0.5, "edge", "中心", bb.minX, bb.maxX);
            considerY(bb.maxY, "edge", "边缘", bb.minX, bb.maxX);
          }
        }

        // Exact Anchor Point & X/Y Alignment snap
        if (snapCfg.anchors !== false && it.type !== "text" && anchorBudget > 0) {
          for (let si = 0; si < (it.subpaths || []).length; si++) {
            const nodes = it.subpaths[si].nodes;
            for (let ni = 0; ni < nodes.length; ni++) {
              if (--anchorBudget <= 0) break;
              if (excludedItem && !excludeNodeKey) continue;
              const key = `${it.id}:${si}:${ni}`;
              if (excludeNodeKey && excludeNodeKey.has(key)) continue;
              const nd = nodes[ni];
              const d = Math.hypot(x - nd.x, y - nd.y);
              if (d < bestAnchorD) {
                bestAnchorD = d;
                bestAnchor = { x: nd.x, y: nd.y };
              }
              considerX(nd.x, "anchor", "锚点对齐", Math.min(y, nd.y), Math.max(y, nd.y));
              considerY(nd.y, "anchor", "锚点对齐", Math.min(x, nd.x), Math.max(x, nd.x));
            }
          }
        }
      }
    }

    // 4. Optional active Pen draft nodes (so closing or aligning to your own pen path snaps!)
    if (snapCfg.anchors !== false && Array.isArray(ctx.extraPoints)) {
      for (const ep of ctx.extraPoints) {
        const d = Math.hypot(x - ep.x, y - ep.y);
        if (d < bestAnchorD) {
          bestAnchorD = d;
          bestAnchor = { x: ep.x, y: ep.y };
        }
        considerX(ep.x, "anchor", "锚点", Math.min(y, ep.y), Math.max(y, ep.y));
        considerY(ep.y, "anchor", "锚点", Math.min(x, ep.x), Math.max(x, ep.x));
      }
    }

    const guides = [];
    let snappedX = false;
    let snappedY = false;
    let label = "";

    if (bestAnchor) {
      x = bestAnchor.x;
      y = bestAnchor.y;
      snappedX = true;
      snappedY = true;
      label = "锚点";
      guides.push({ type: "point", x, y, label: "锚点" });
    } else {
      if (bestX) {
        x = bestX.val;
        snappedX = true;
        label = bestX.label;
        guides.push({
          type: "vline",
          x: bestX.val,
          y0: bestX.refY0,
          y1: bestX.refY1,
          kind: bestX.kind,
          label: bestX.label,
        });
      }
      if (bestY) {
        y = bestY.val;
        snappedY = true;
        label = label ? `${label}·${bestY.label}` : bestY.label;
        guides.push({
          type: "hline",
          y: bestY.val,
          x0: bestY.refX0,
          x1: bestY.refX1,
          kind: bestY.kind,
          label: bestY.label,
        });
      }
    }

    return { x, y, guides, snappedX, snappedY, label };
  }

  function drawGuidesAndSnapOverlay(ctx, vpW, vpH, viewState, userGuides, activeSnapGuides, hoveredGuideIdx) {
    const toSx = (x) => viewState.tx + x * viewState.scale;
    const toSy = (y) => viewState.ty + y * viewState.scale;

    // 1. User Ruler Guides (Illustrator Cyan)
    if (Array.isArray(userGuides)) {
      userGuides.forEach((g, idx) => {
        const isHover = idx === hoveredGuideIdx;
        ctx.save();
        ctx.strokeStyle = isHover ? "#f43f5e" : "#06b6d4";
        ctx.lineWidth = isHover ? 1.8 : 1.1;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        if (g.axis === "v") {
          const sx = Math.round(toSx(g.pos)) + 0.5;
          ctx.moveTo(sx, 0);
          ctx.lineTo(sx, vpH);
        } else {
          const sy = Math.round(toSy(g.pos)) + 0.5;
          ctx.moveTo(0, sy);
          ctx.lineTo(vpW, sy);
        }
        ctx.stroke();
        ctx.setLineDash([]);
        // Small numeric tag
        ctx.font = '10px "MiSans", ui-monospace, Consolas, monospace';
        ctx.fillStyle = isHover ? "#f43f5e" : "#06b6d4";
        if (g.axis === "v") {
          ctx.fillText(`X:${Math.round(g.pos)}`, toSx(g.pos) + 4, 14);
        } else {
          ctx.fillText(`Y:${Math.round(g.pos)}`, 6, toSy(g.pos) - 4);
        }
        ctx.restore();
      });
    }

    // 2. Live Smart Snap Guides (Illustrator Magenta #ff2e93)
    if (Array.isArray(activeSnapGuides) && activeSnapGuides.length > 0) {
      ctx.save();
      ctx.strokeStyle = "#ff2e93";
      ctx.fillStyle = "#ff2e93";
      ctx.lineWidth = 1.1;
      ctx.font = '600 10.5px "MiSans", sans-serif';

      for (const sg of activeSnapGuides) {
        if (sg.type === "vline") {
          const sx = Math.round(toSx(sg.x)) + 0.5;
          const y0 = sg.y0 != null ? Math.min(toSy(sg.y0), 0) : 0;
          const y1 = sg.y1 != null ? Math.max(toSy(sg.y1), vpH) : vpH;
          ctx.beginPath();
          ctx.moveTo(sx, y0);
          ctx.lineTo(sx, y1);
          ctx.stroke();
          if (sg.label) ctx.fillText(sg.label, sx + 5, 24);
        } else if (sg.type === "hline") {
          const sy = Math.round(toSy(sg.y)) + 0.5;
          const x0 = sg.x0 != null ? Math.min(toSx(sg.x0), 0) : 0;
          const x1 = sg.x1 != null ? Math.max(toSx(sg.x1), vpW) : vpW;
          ctx.beginPath();
          ctx.moveTo(x0, sy);
          ctx.lineTo(x1, sy);
          ctx.stroke();
          if (sg.label) ctx.fillText(sg.label, 24, sy - 5);
        } else if (sg.type === "point") {
          const sx = toSx(sg.x);
          const sy = toSy(sg.y);
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(sx, sy, 6, 0, Math.PI * 2);
          ctx.stroke();
          ctx.fillText(sg.label || "锚点", sx + 9, sy - 6);
        }
      }
      ctx.restore();
    }
  }

  window.VCSnap = {
    RULER_SIZE,
    drawRulers,
    computeSnap,
    drawGuidesAndSnapOverlay,
  };
})();
