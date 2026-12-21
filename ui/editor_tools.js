// Vectra (拓径) v1.0 — Interactive Vector Editor Controller
// Features: Direct Curve Pulling, Smart-Curvature & Classic+ Pen,
// Select/Transform, Rust Boolean Pathfinder, Local Windows Font Text & Outline,
// HiDPI Rulers/Guides/Smart Snapping, Overlay Manual Editing, Clear Artboard & .ai Export.
(() => {
  "use strict";

  const Doc = window.VCDoc;
  const Snap = window.VCSnap;
  const escHtml = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function createEditorController(host) {
    // host provides: state, $, hasTauriBridge, tauriInvoke, applyTransform, applyViewMode,
    //                fitViewport, drawBaseOverlay, renderRegionList, scheduleVectorize, updateStatsFromDoc

    const ed = {
      doc: Doc.createDocument(1024, 1024),
      selectedIds: new Set(),
      // Selected nodes in Direct-Select ('anchor') mode: Map<key "itemId:spIdx:nodeIdx", { itemId, spIdx, nodeIdx }>
      selectedNodes: new Map(),
      penMode: "smart", // "smart" (Smart Curvature auto-smooth) | "classic" (Classic+ drag handles)
      penDraft: null,   // { subpath: { closed:false, nodes:[] }, draggingHandle: false, previewPt: null }
      shapeDraft: null, // { kind: "rect"|"ellipse", x0, y0, x1, y1 }
      marquee: null,    // { x0, y0, x1, y1, mode: "select"|"anchor" }
      hoverHit: null,   // { type: "anchor"|"handle"|"segment"|"guide", ... }
      dragAction: null, // active pointer drag state
      spaceHeld: false,
      showRulers: true,
      guides: [],       // [{ axis: 'h'|'v', pos: number }]
      draggingGuideIdx: -1,
      hoveredGuideIdx: -1,
      activeSnapGuides: [],
      cursorDoc: null,
      snapConfig: {
        enabled: true,
        anchors: true,
        guides: true,
        edges: true,
        thresholdPx: 7,
      },
      preserveManualOnVectorize: true,
      systemFonts: [],
      fontsLoaded: false,
      lastClickTime: 0,
      lastClickPos: null,
    };

    const $ = host.$;
    let nextLayerId = 1;
    let textEditSession = null;

    function isLayerEditable(layerId) {
      const l = ed.doc.layers.find((x) => x.id === layerId);
      return Boolean(l && l.visible && !l.locked);
    }

    function getActiveLayer() {
      const layer = ed.doc.layers.find((l) => l.id === ed.doc.activeLayerId && l.visible && !l.locked)
        || ed.doc.layers.slice().reverse().find((l) => l.visible && !l.locked);
      ed.doc.activeLayerId = layer?.id ?? null;
      return layer;
    }

    function getSelectedItems() {
      return ed.doc.items.filter((it) => ed.selectedIds.has(it.id) && isLayerEditable(it.layerId));
    }

    function getItemById(id) {
      return ed.doc.items.find((it) => it.id === id) || null;
    }

    function pruneSelection() {
      const editableIds = new Set(ed.doc.items.filter((it) => isLayerEditable(it.layerId)).map((it) => it.id));
      for (const id of ed.selectedIds) {
        if (!editableIds.has(id)) ed.selectedIds.delete(id);
      }
      for (const [key, sel] of ed.selectedNodes) {
        if (!editableIds.has(sel.itemId)) ed.selectedNodes.delete(key);
      }
    }

    function getSelectedBBox() {
      const items = getSelectedItems();
      if (!items.length) return null;
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (const it of items) {
        const bb = Doc.computeItemBBox(it);
        minX = Math.min(minX, bb.minX);
        minY = Math.min(minY, bb.minY);
        maxX = Math.max(maxX, bb.maxX);
        maxY = Math.max(maxY, bb.maxY);
      }
      if (!Number.isFinite(minX)) return null;
      return { minX, minY, maxX, maxY, w: maxX - minX, h: maxY - minY };
    }

    function getResizeHandles(bb) {
      if (!bb) return [];
      const mx = (bb.minX + bb.maxX) * 0.5;
      const my = (bb.minY + bb.maxY) * 0.5;
      return [
        { id: "nw", x: bb.minX, y: bb.minY, ox: bb.maxX, oy: bb.maxY, cursor: "nwse-resize" },
        { id: "n",  x: mx,      y: bb.minY, ox: mx,      oy: bb.maxY, cursor: "ns-resize" },
        { id: "ne", x: bb.maxX, y: bb.minY, ox: bb.minX, oy: bb.maxY, cursor: "nesw-resize" },
        { id: "e",  x: bb.maxX, y: my,      ox: bb.minX, oy: my,      cursor: "ew-resize" },
        { id: "se", x: bb.maxX, y: bb.maxY, ox: bb.minX, oy: bb.minY, cursor: "nwse-resize" },
        { id: "s",  x: mx,      y: bb.maxY, ox: mx,      oy: bb.minY, cursor: "ns-resize" },
        { id: "sw", x: bb.minX, y: bb.maxY, ox: bb.maxX, oy: bb.minY, cursor: "nesw-resize" },
        { id: "w",  x: bb.minX, y: my,      ox: bb.maxX, oy: my,      cursor: "ew-resize" },
      ];
    }

    // Re-render live SVG DOM from structured document & sync stats/buttons/panels
    function syncSvgFromDoc(skipStats = false) {
      const overlayTint = host.state.viewMode === "overlay" ? $("ui_overlay_tint").value : null;
      const displaySvg = Doc.serializeDocToSvg(ed.doc, { forExport: false, overlayTint });
      host.state.svgRaw = Doc.serializeDocToSvg(ed.doc, { forExport: true });
      host.state.imgW = ed.doc.width;
      host.state.imgH = ed.doc.height;

      $("svgContainer").innerHTML = displaySvg;
      const hasContent = ed.doc.items.length > 0;
      $("btnExportSvg").disabled = !hasContent;
      $("btnExportAi").disabled = !hasContent;
      $("btnCopySvg").disabled = !hasContent;

      host.applyTransform();
      if (!skipStats && typeof host.updateStatsFromDoc === "function") {
        host.updateStatsFromDoc();
      }
      renderLayersPanel();
      updateInspectorUI();
      drawOverlayAndRulers();
    }

    function updateHistoryButtons() {
      const bUndo = $("btnUndo");
      const bRedo = $("btnRedo");
      if (bUndo) bUndo.disabled = ed.doc.undoStack.length === 0;
      if (bRedo) bRedo.disabled = ed.doc.redoStack.length === 0;
    }

    function commitSnapshot() {
      textEditSession = null;
      Doc.pushHistory(ed.doc);
      updateHistoryButtons();
    }

    function doUndo() {
      textEditSession = null;
      cancelInteraction();
      if (Doc.undoDoc(ed.doc)) {
        ed.selectedIds.clear();
        ed.selectedNodes.clear();
        ed.penDraft = null;
        updateHistoryButtons();
        syncSvgFromDoc();
        $("statusHint").textContent = "已撤销上一步操作 (Ctrl+Z)";
      }
    }

    function doRedo() {
      textEditSession = null;
      cancelInteraction();
      if (Doc.redoDoc(ed.doc)) {
        ed.selectedIds.clear();
        ed.selectedNodes.clear();
        ed.penDraft = null;
        updateHistoryButtons();
        syncSvgFromDoc();
        $("statusHint").textContent = "已重做操作 (Ctrl+Shift+Z)";
      }
    }

    // Load auto-vectorized SVG result into editable document (optionally keeping manual layers)
    function onAutoVectorized(svgStr, width, height, sx = 1, sy = sx) {
      textEditSession = null;
      for (const guide of ed.guides) guide.pos *= guide.axis === "v" ? sx : sy;
      if (width > 0 && height > 0) {
        ed.doc.width = width;
        ed.doc.height = height;
      }
      Doc.importSvgIntoDoc(ed.doc, svgStr, ed.preserveManualOnVectorize, sx, sy);
      ed.selectedIds.clear();
      ed.selectedNodes.clear();
      ed.penDraft = null;
      syncSvgFromDoc(true);
      updateHistoryButtons();
    }

    function resetDocument(w, h) {
      ed.doc = Doc.createDocument(w, h);
      textEditSession = null;
      ed.selectedIds.clear();
      ed.selectedNodes.clear();
      ed.penDraft = null;
      ed.guides = [];
      ed.activeSnapGuides = [];
    }

    function loadImageDocument(w, h) {
      resetDocument(w, h);
      syncSvgFromDoc();
      updateHistoryButtons();
    }

    // Create blank artboard (so user can draw/type/boolean without importing a PNG!)
    function createBlankArtboard(w = 1024, h = 1024) {
      host.invalidatePendingVectorize();
      host.state.file = null;
      host.state.imageBase64 = null;
      host.state.imageBase64File = null;
      host.state.sourceW = 0;
      host.state.sourceH = 0;
      host.state.fileName = "untitled_vector";
      if (host.state.imgUrl) {
        URL.revokeObjectURL(host.state.imgUrl);
        host.state.imgUrl = null;
      }
      $("origImg").removeAttribute("src");
      $("origImg").style.display = "none";
      host.state.regions = [];
      host.state.anchors = [];
      host.renderRegionList();

      resetDocument(w, h);

      host.state.imgW = w;
      host.state.imgH = h;
      $("dropEmpty").style.display = "none";
      $("canvasTransform").style.display = "block";
      host.fitViewport();
      syncSvgFromDoc();
      updateHistoryButtons();
      setTool("pen");
      $("statusHint").textContent = `已创建 ${w}×${h} 空白矢量画板 — 可直接使用钢笔 (P)、图形 (R/E)、本机字体 (T) 创作！`;
    }

    // Clear artboard: mode = "vectors" (keep reference PNG) | "all" (full reset to empty state)
    function clearArtboard(mode = "all") {
      host.invalidatePendingVectorize();
      if (mode === "vectors") {
        commitSnapshot();
        ed.doc.items = [];
        ed.selectedIds.clear();
        ed.selectedNodes.clear();
        ed.penDraft = null;
        host.state.anchors = [];
        syncSvgFromDoc();
        $("statusHint").textContent = "已清空画板上的全部矢量图形（保留参考底图，可用 Ctrl+Z 撤销）";
        return;
      }
      // Full reset
      host.state.file = null;
      host.state.imageBase64 = null;
      host.state.imageBase64File = null;
      host.state.sourceW = 0;
      host.state.sourceH = 0;
      host.state.fileName = "logo";
      if (host.state.imgUrl) {
        URL.revokeObjectURL(host.state.imgUrl);
        host.state.imgUrl = null;
      }
      $("origImg").removeAttribute("src");
      host.state.imgW = 0;
      host.state.imgH = 0;
      host.state.svgRaw = "";
      host.state.anchors = [];
      host.state.regions = [];
      host.renderRegionList();

      resetDocument(1024, 1024);
      $("svgContainer").innerHTML = "";
      $("canvasTransform").style.display = "none";
      $("dropEmpty").style.display = "flex";
      $("btnExportSvg").disabled = true;
      $("btnExportAi").disabled = true;
      $("btnCopySvg").disabled = true;
      $("s_anchors").textContent = "—";
      $("s_kb").textContent = "—";
      $("s_circles").textContent = "—";
      $("s_squares").textContent = "—";
      $("s_lines").textContent = "—";
      $("s_curves").textContent = "—";
      $("s_meta").textContent = "画板已清空，等待导入图片或新建空白画板...";
      renderLayersPanel();
      updateInspectorUI();
      updateHistoryButtons();
      drawOverlayAndRulers();
      $("statusHint").textContent = "画板已彻底清空";
    }

    // Set active tool (V/A/P/R/E/T/H + region brushes)
    function setTool(toolName) {
      if (host.state.tool === "pen" && toolName !== "pen" && ed.penDraft) {
        finishPenPath(false);
      }
      host.state.tool = toolName;
      document.querySelectorAll("[data-tool]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.tool === toolName);
      });

      restoreCursor();

      // Show contextual sub-bars
      const penBar = $("penModePill");
      if (penBar) penBar.style.display = toolName === "pen" ? "inline-flex" : "none";

      const textCard = $("textToolCard");
      if (textCard && toolName === "text") {
        textCard.classList.add("highlight-card");
        ensureFontsLoaded();
      } else if (textCard) {
        textCard.classList.remove("highlight-card");
      }

      const hints = {
        select: "选择工具 (V)：点选/框选对象，拖拽移动（自动吸附），拖四角缩放；选中≥2个图形可用右侧布尔运算。",
        anchor: "智能贝塞尔 (A)：直接拖拽曲线/直线即可弯曲变形！双击线段插入锚点，双击锚点切换尖角/平滑，Alt+拖手柄断开对称。",
        pen: ed.penMode === "smart"
          ? "智能曲率钢笔 (P)：直接点击连续绘制顺滑曲线！双击/Shift+点放尖角，点起点闭合，右键/Enter完成。"
          : "经典增强钢笔 (P)：点击放尖角，拖拽拉平滑手柄，单击末点收回手柄，点起点闭合，右键/Enter完成。",
        rect: "矩形工具 (R)：在画板拖拽绘制可编辑 4 锚点矩形（按住 Shift 绘制正方形）。",
        ellipse: "椭圆工具 (E)：在画板拖拽绘制精准 4 锚点贝塞尔圆/椭圆（按住 Shift 绘制正圆）。",
        text: "本机字体文字 (T)：点击画板任意位置放置文字，在右侧切换本机 Windows 字体并支持「一键文字转曲」。",
        pan: "抓手平移 (H)：拖拽平移画布，滚轮无限高清缩放（任何工具下按住空格也可临时平移）。",
      };
      if (hints[toolName]) $("statusHint").textContent = hints[toolName];
      updateInspectorUI();
      drawOverlayAndRulers();
    }

    function restoreCursor() {
      const tool = host.state.tool;
      const cursor = { pan: "grab", select: "default", anchor: "default", text: "text" };
      $("viewport").style.cursor = ed.spaceHeld ? "grab" : (cursor[tool] || "crosshair");
    }

    function cancelInteraction() {
      const redraw = ed.dragAction || ed.shapeDraft || ed.marquee || ed.draggingGuideIdx >= 0 ||
        ed.hoveredGuideIdx >= 0 || ed.activeSnapGuides.length || ed.penDraft?.draggingHandle;
      ed.dragAction = null;
      ed.shapeDraft = null;
      ed.marquee = null;
      ed.hoverHit = null;
      ed.draggingGuideIdx = -1;
      ed.hoveredGuideIdx = -1;
      ed.activeSnapGuides = [];
      ed.spaceHeld = false;
      if (ed.penDraft) ed.penDraft.draggingHandle = false;
      restoreCursor();
      if (redraw) drawOverlayAndRulers();
    }

    // ---- Hit Testing Helpers ----
    function hitTestGuide(sx, sy) {
      if (!ed.showRulers) return -1;
      for (let i = ed.guides.length - 1; i >= 0; i--) {
        const g = ed.guides[i];
        if (g.axis === "v") {
          const gx = host.state.tx + g.pos * host.state.scale;
          if (Math.abs(sx - gx) <= 5) return i;
        } else {
          const gy = host.state.ty + g.pos * host.state.scale;
          if (Math.abs(sy - gy) <= 5) return i;
        }
      }
      return -1;
    }

    function hitTestResizeHandle(docPt) {
      const bb = getSelectedBBox();
      if (!bb) return null;
      const tol = 7 / Math.max(0.05, host.state.scale);
      for (const h of getResizeHandles(bb)) {
        if (Math.hypot(docPt.x - h.x, docPt.y - h.y) <= tol) return { handle: h, bbox: bb };
      }
      return null;
    }

    function hitTestItem(docPt) {
      const strokeTol = 6 / Math.max(0.05, host.state.scale);
      // Reverse order (topmost layer / item first)
      const layerOrder = new Map(ed.doc.layers.map((l, idx) => [l.id, idx]));
      const candidates = ed.doc.items
        .filter((it) => isLayerEditable(it.layerId))
        .reverse()
        .sort((a, b) => (layerOrder.get(b.layerId) || 0) - (layerOrder.get(a.layerId) || 0));

      for (const it of candidates) {
        if (Doc.pointInItem(it, docPt.x, docPt.y, strokeTol)) {
          return it;
        }
      }
      return null;
    }

    // Hit test Bezier handles, anchors, and curve segments of selected items (or any editable item)
    function hitTestAnchorScene(docPt) {
      const scale = Math.max(0.05, host.state.scale);
      const handleTol = 8 / scale;
      const anchorTol = 8 / scale;
      const segTol = 7 / scale;

      const selectedItems = getSelectedItems().filter((it) => it.type !== "text" && isLayerEditable(it.layerId));

      // 1. Check Bezier Control Handles of currently selected nodes FIRST (highest priority)
      for (const sel of ed.selectedNodes.values()) {
        const it = getItemById(sel.itemId);
        if (!it || it.type === "text" || !isLayerEditable(it.layerId)) continue;
        const sp = it.subpaths[sel.spIdx];
        if (!sp) continue;
        const nd = sp.nodes[sel.nodeIdx];
        if (!nd) continue;
        if (Doc.hasInHandle(nd) && Math.hypot(docPt.x - nd.inX, docPt.y - nd.inY) <= handleTol) {
          return { type: "handle", which: "in", item: it, spIdx: sel.spIdx, nodeIdx: sel.nodeIdx, node: nd };
        }
        if (Doc.hasOutHandle(nd) && Math.hypot(docPt.x - nd.outX, docPt.y - nd.outY) <= handleTol) {
          return { type: "handle", which: "out", item: it, spIdx: sel.spIdx, nodeIdx: sel.nodeIdx, node: nd };
        }
        // Also check adjacent node handles that touch this node's segments
        const n = sp.nodes.length;
        const prevIdx = sel.nodeIdx > 0 ? sel.nodeIdx - 1 : (sp.closed ? n - 1 : -1);
        const nextIdx = sel.nodeIdx < n - 1 ? sel.nodeIdx + 1 : (sp.closed ? 0 : -1);
        if (prevIdx >= 0) {
          const pnd = sp.nodes[prevIdx];
          if (Doc.hasOutHandle(pnd) && Math.hypot(docPt.x - pnd.outX, docPt.y - pnd.outY) <= handleTol) {
            return { type: "handle", which: "out", item: it, spIdx: sel.spIdx, nodeIdx: prevIdx, node: pnd };
          }
        }
        if (nextIdx >= 0) {
          const nnd = sp.nodes[nextIdx];
          if (Doc.hasInHandle(nnd) && Math.hypot(docPt.x - nnd.inX, docPt.y - nnd.inY) <= handleTol) {
            return { type: "handle", which: "in", item: it, spIdx: sel.spIdx, nodeIdx: nextIdx, node: nnd };
          }
        }
      }

      // 2. Check Anchor Points of selected items
      for (const it of selectedItems) {
        for (let si = 0; si < it.subpaths.length; si++) {
          const nodes = it.subpaths[si].nodes;
          for (let ni = 0; ni < nodes.length; ni++) {
            const nd = nodes[ni];
            if (Math.hypot(docPt.x - nd.x, docPt.y - nd.y) <= anchorTol) {
              return { type: "anchor", item: it, spIdx: si, nodeIdx: ni, node: nd };
            }
          }
        }
      }

      // 3. Check Curve/Line Segments of selected items (for Direct Curve Pulling & Double-click Insert!)
      let bestSeg = null;
      for (const it of selectedItems) {
        for (let si = 0; si < it.subpaths.length; si++) {
          const sp = it.subpaths[si];
          const nodes = sp.nodes;
          const segCount = sp.closed ? nodes.length : nodes.length - 1;
          for (let ni = 0; ni < segCount; ni++) {
            const a = nodes[ni];
            const b = nodes[(ni + 1) % nodes.length];
            const res = Doc.closestPointOnSegment(a, b, docPt.x, docPt.y, 24);
            if (res.dist <= segTol && (!bestSeg || res.dist < bestSeg.dist)) {
              bestSeg = {
                type: "segment",
                item: it,
                spIdx: si,
                segIdx: ni,
                t: res.t,
                x: res.x,
                y: res.y,
                dist: res.dist,
              };
            }
          }
        }
      }
      if (bestSeg) return bestSeg;

      // 4. Fallback: allow clicking any other editable item to select it right away!
      const other = hitTestItem(docPt);
      if (other) return { type: "item", item: other };
      return null;
    }

    // ---- Pen Tool Finishing & Smart Curvature Helper ----
    function updateSmartCurvatureDraft() {
      if (!ed.penDraft || ed.penMode !== "smart") return;
      const sp = ed.penDraft.subpath;
      for (let i = 0; i < sp.nodes.length; i++) {
        if (sp.nodes[i].kind !== "corner") {
          Doc.computeAutoSmoothHandles(sp, i, 0.35);
        }
      }
    }

    function finishPenPath(closed) {
      if (!ed.penDraft) return;
      const sp = ed.penDraft.subpath;
      ed.penDraft = null;
      ed.activeSnapGuides = [];
      if (sp.nodes.length < 2) {
        drawOverlayAndRulers();
        return;
      }
      sp.closed = Boolean(closed && sp.nodes.length >= 3);
      if (ed.penMode === "smart") {
        for (let i = 0; i < sp.nodes.length; i++) {
          if (sp.nodes[i].kind !== "corner") {
            Doc.computeAutoSmoothHandles(sp, i, 0.35);
          }
        }
      }
      const activeLayer = getActiveLayer();
      if (!activeLayer) {
        drawOverlayAndRulers();
        return;
      }
      commitSnapshot();
      const fillCol = sp.closed ? ($("propFillColor")?.value || $("p_fg_color").value || "#000000") : "none";
      const strokeCol = sp.closed ? "none" : ($("propStrokeColor")?.value || "#2563eb");
      const newItem = {
        id: Doc.nextId("pen"),
        type: "path",
        layerId: activeLayer.id,
        name: sp.closed ? "钢笔闭合图形" : "钢笔路径",
        fill: fillCol,
        fillRule: "evenodd",
        stroke: strokeCol,
        strokeWidth: sp.closed ? 0 : 2,
        opacity: 1,
        subpaths: [sp],
        manual: true,
      };
      ed.doc.items.push(newItem);
      ed.selectedIds = new Set([newItem.id]);
      ed.selectedNodes.clear();
      syncSvgFromDoc();
      $("statusHint").textContent = sp.closed
        ? "已完成闭合贝塞尔路径（切换 A 工具可直接拖拽曲线任意微调）"
        : "已完成开放路径（可在右侧设置描边粗细或按 A 继续调整锚点）";
    }

    // ---- Node Quick Actions (Optimized Bezier Toolbar) ----
    function applyKindToSelectedNodes(kind) {
      pruneSelection();
      if (ed.selectedNodes.size === 0) return;
      commitSnapshot();
      for (const sel of ed.selectedNodes.values()) {
        const it = getItemById(sel.itemId);
        if (!it || !it.subpaths[sel.spIdx]) continue;
        Doc.convertNodeKind(it.subpaths[sel.spIdx], sel.nodeIdx, kind);
      }
      syncSvgFromDoc();
    }

    function insertMidpointAnchor() {
      pruneSelection();
      if (ed.selectedNodes.size === 0) return;
      const first = ed.selectedNodes.values().next().value;
      const it = getItemById(first.itemId);
      if (!it) return;
      const sp = it.subpaths[first.spIdx];
      if (!sp || sp.nodes.length < 2) return;
      const ni = first.nodeIdx;
      const nextIdx = ni < sp.nodes.length - 1 ? ni + 1 : (sp.closed ? 0 : -1);
      if (nextIdx < 0) return;
      commitSnapshot();
      const a = sp.nodes[ni];
      const b = sp.nodes[nextIdx];
      const split = Doc.splitSegmentAt(a, b, 0.5);
      a.outX = split.aOutX;
      a.outY = split.aOutY;
      b.inX = split.bInX;
      b.inY = split.bInY;
      sp.nodes.splice(ni + 1, 0, split.mid);
      ed.selectedNodes.clear();
      const key = `${it.id}:${first.spIdx}:${ni + 1}`;
      ed.selectedNodes.set(key, { itemId: it.id, spIdx: first.spIdx, nodeIdx: ni + 1 });
      syncSvgFromDoc();
    }

    function deleteSelectedNodesOrItems() {
      pruneSelection();
      if (host.state.tool === "anchor" && ed.selectedNodes.size > 0) {
        commitSnapshot();
        // Group by itemId + spIdx, delete in descending index order
        const grouped = new Map();
        for (const sel of ed.selectedNodes.values()) {
          const gk = `${sel.itemId}:${sel.spIdx}`;
          if (!grouped.has(gk)) grouped.set(gk, []);
          grouped.get(gk).push(sel.nodeIdx);
        }
        const touchedItems = new Set();
        for (const [gk, idxs] of grouped.entries()) {
          const [itemId, spIdxStr] = gk.split(":");
          const spIdx = parseInt(spIdxStr, 10);
          const it = getItemById(itemId);
          if (!it || !it.subpaths[spIdx]) continue;
          idxs.sort((a, b) => b - a);
          const sp = it.subpaths[spIdx];
          touchedItems.add(it);
          for (const idx of idxs) {
            if (idx >= 0 && idx < sp.nodes.length) sp.nodes.splice(idx, 1);
          }
        }
        for (const it of touchedItems) it.subpaths = it.subpaths.filter((sp) => sp.nodes.length >= 2);
        ed.doc.items = ed.doc.items.filter((it) => !touchedItems.has(it) || it.subpaths.length > 0);
        pruneSelection();
        ed.selectedNodes.clear();
        syncSvgFromDoc();
        $("statusHint").textContent = "已删除选中锚点 (Ctrl+Z 可撤销)";
        return;
      }

      if (ed.selectedIds.size > 0) {
        commitSnapshot();
        ed.doc.items = ed.doc.items.filter((it) => !ed.selectedIds.has(it.id));
        ed.selectedIds.clear();
        ed.selectedNodes.clear();
        syncSvgFromDoc();
        $("statusHint").textContent = "已删除选中矢量对象 (Ctrl+Z 可撤销)";
      }
    }

    function toggleSelectedPathClosed() {
      const items = getSelectedItems().filter((it) => it.type !== "text");
      if (!items.length) return;
      commitSnapshot();
      for (const it of items) {
        for (const sp of it.subpaths) {
          sp.closed = !sp.closed;
        }
      }
      syncSvgFromDoc();
    }

    function straightenSelectedSegments() {
      pruneSelection();
      if (ed.selectedNodes.size === 0) return;
      commitSnapshot();
      for (const sel of ed.selectedNodes.values()) {
        const it = getItemById(sel.itemId);
        if (!it || !it.subpaths[sel.spIdx]) continue;
        const sp = it.subpaths[sel.spIdx];
        const nd = sp.nodes[sel.nodeIdx];
        if (!nd) continue;
        nd.outX = nd.x;
        nd.outY = nd.y;
        const nextIdx = sel.nodeIdx < sp.nodes.length - 1 ? sel.nodeIdx + 1 : (sp.closed ? 0 : -1);
        if (nextIdx >= 0) {
          sp.nodes[nextIdx].inX = sp.nodes[nextIdx].x;
          sp.nodes[nextIdx].inY = sp.nodes[nextIdx].y;
        }
      }
      syncSvgFromDoc();
    }

    function duplicateSelected() {
      const items = getSelectedItems();
      if (!items.length) return;
      commitSnapshot();
      const newIds = new Set();
      for (const it of items) {
        const clone = JSON.parse(JSON.stringify(it));
        clone.id = Doc.nextId(clone.type);
        clone.manual = true;
        Doc.translateItem(clone, 18, 18);
        ed.doc.items.push(clone);
        newIds.add(clone.id);
      }
      ed.selectedIds = newIds;
      ed.selectedNodes.clear();
      syncSvgFromDoc();
      $("statusHint").textContent = `已复制 ${items.length} 个矢量对象 (Ctrl+D)`;
    }

    // ---- Rust Native Boolean Operations (Pathfinder) ----
    async function runBooleanOp(op) {
      const items = getSelectedItems().filter((it) => it.type !== "text" && isLayerEditable(it.layerId));
      if (items.length < 2) {
        $("statusHint").textContent = "布尔运算需要至少选中 2 个矢量图形（按住 Shift 多选或框选）";
        return;
      }
      if (!host.hasTauriBridge()) {
        $("statusHint").textContent = "原生布尔运算仅在桌面客户端模式下可用";
        return;
      }

      const epoch = host.state.docEpoch;
      const reqSeq = host.state.reqSeq;
      const originals = items.map((it) => JSON.stringify(it));
      const subjectItem = items[0];
      const clipItems = items.slice(1);
      const subject_paths = [Doc.subpathsToPathD(subjectItem.subpaths)];
      const clip_paths = clipItems.map((it) => Doc.subpathsToPathD(it.subpaths)).filter(Boolean);

      try {
        $("loadingBadge").textContent = "Rust 布尔引擎计算中...";
        $("loadingBadge").style.display = "block";
        const res = await host.tauriInvoke("boolean_op_paths", {
          req: { subject_paths, clip_paths, op, flatness: 0.15 },
        });
        if (epoch !== host.state.docEpoch || items.some((it, i) =>
          getItemById(it.id) !== it || !isLayerEditable(it.layerId) || JSON.stringify(it) !== originals[i])) return;
        if (typeof res?.path_d !== "string") throw new Error("布尔引擎返回了无效结果");
        const subpaths = Doc.parsePathDToSubpaths(res.path_d);
        if (res.path_d.trim() && !subpaths.length) throw new Error("布尔引擎返回了无效路径");

        commitSnapshot();
        const opNames = { unite: "并集", subtract: "减去顶层", intersect: "交集", exclude: "差集" };
        const removeSet = new Set(items.map((it) => it.id));
        const insertIdx = ed.doc.items.findIndex((it) => it.id === subjectItem.id);
        ed.doc.items = ed.doc.items.filter((it) => !removeSet.has(it.id));
        if (!subpaths.length) {
          ed.selectedIds.clear();
          ed.selectedNodes.clear();
          syncSvgFromDoc();
          $("statusHint").textContent = "布尔运算结果为空，已移除运算对象（可撤销）";
          return;
        }

        const merged = {
          id: Doc.nextId("bool"),
          type: "path",
          layerId: subjectItem.layerId,
          name: `布尔·${opNames[op] || op}`,
          fill: subjectItem.fill && subjectItem.fill !== "none" ? subjectItem.fill : ($("p_fg_color").value || "#000000"),
          fillRule: "evenodd",
          stroke: subjectItem.stroke || "none",
          strokeWidth: subjectItem.strokeWidth || 0,
          opacity: subjectItem.opacity ?? 1,
          subpaths,
          manual: true,
        };
        ed.doc.items.splice(Math.max(0, Math.min(insertIdx, ed.doc.items.length)), 0, merged);
        ed.selectedIds = new Set([merged.id]);
        ed.selectedNodes.clear();
        syncSvgFromDoc();
        $("statusHint").textContent = `已完成布尔「${opNames[op] || op}」运算：生成 ${res.contour_count} 条可编辑贝塞尔轮廓`;
      } catch (e) {
        if (epoch === host.state.docEpoch) $("statusHint").textContent = `布尔运算失败: ${e}`;
      } finally {
        if (epoch === host.state.docEpoch && reqSeq === host.state.reqSeq) {
          $("loadingBadge").textContent = "矢量化计算中...";
          $("loadingBadge").style.display = "none";
        }
      }
    }

    // ---- Local Windows System Fonts & Text-to-Outlines ----
    async function ensureFontsLoaded() {
      if (ed.fontsLoaded) return;
      ed.fontsLoaded = true;
      try {
        if (host.hasTauriBridge()) {
          const list = await host.tauriInvoke("list_system_fonts");
          if (Array.isArray(list) && list.length > 0) {
            ed.systemFonts = list;
            renderFontSelect("");
            return;
          }
        }
      } catch {}
      // Browser fallback list
      ed.systemFonts = [
        { family: "Microsoft YaHei", display_name: "微软雅黑 (Microsoft YaHei)", has_bold: true, has_italic: false },
        { family: "SimHei", display_name: "黑体 (SimHei)", has_bold: false, has_italic: false },
        { family: "SimSun", display_name: "宋体 (SimSun)", has_bold: false, has_italic: false },
        { family: "Arial", display_name: "Arial", has_bold: true, has_italic: true },
        { family: "Segoe UI", display_name: "Segoe UI", has_bold: true, has_italic: true },
      ];
      renderFontSelect("");
    }

    function renderFontSelect(filter = "") {
      const sel = $("txtFontFamily");
      if (!sel) return;
      const curVal = sel.value || "Microsoft YaHei";
      const q = filter.trim().toLowerCase();
      const filtered = q
        ? ed.systemFonts.filter((f) => f.display_name.toLowerCase().includes(q) || f.family.toLowerCase().includes(q))
        : ed.systemFonts;
      const list = filtered.slice(0, 300);
      sel.innerHTML = list
        .map((f) => `<option value="${escHtml(f.family)}">${escHtml(f.display_name)}</option>`)
        .join("");
      if (list.some((f) => f.family === curVal)) {
        sel.value = curVal;
      } else if (list.length > 0) {
        sel.value = list[0].family;
      }
      const badge = $("fontCountBadge");
      if (badge) badge.textContent = `${ed.systemFonts.length} 字体`;
    }

    function placeTextAt(x, y) {
      const activeLayer = getActiveLayer();
      if (!activeLayer) return;
      commitSnapshot();
      const content = ($("txtContent")?.value || "").trim() || "VECTRA";
      const fontFamily = $("txtFontFamily")?.value || "Microsoft YaHei";
      const fontSize = parseFloat($("txtFontSize")?.value || "64") || 64;
      const bold = Boolean($("txtBold")?.checked);
      const italic = Boolean($("txtItalic")?.checked);
      const letterSpacing = parseFloat($("txtTracking")?.value || "0") || 0;
      const lineHeight = parseFloat($("txtLineHeight")?.value || "1.25") || 1.25;
      const fill = $("txtColor")?.value || $("p_fg_color").value || "#000000";

      const item = {
        id: Doc.nextId("text"),
        type: "text",
        layerId: activeLayer.id,
        name: `文字: ${content.slice(0, 10)}`,
        text: content,
        fontFamily,
        fontSize,
        bold,
        italic,
        letterSpacing,
        lineHeight,
        x,
        y,
        fill,
        stroke: "none",
        strokeWidth: 0,
        opacity: 1,
        manual: true,
      };
      ed.doc.items.push(item);
      ed.selectedIds = new Set([item.id]);
      ed.selectedNodes.clear();
      syncSvgFromDoc();
      measureTextElement(item);
      $("statusHint").textContent = "已插入本机字体文字 — 可在右侧实时修改文字/字体，或点击「文字转曲」转为可编辑锚点路径！";
    }

    function measureTextElement(item) {
      const el = $("svgContainer").querySelector(`[data-item-id="${item.id}"]`);
      if (el && typeof el.getBBox === "function") {
        try {
          const b = el.getBBox();
          if (b.width > 0 && b.height > 0) {
            item.measuredW = b.width;
            item.measuredH = b.height;
          }
        } catch {}
      }
    }

    async function outlineTextItemViaRust(textItem) {
      return host.tauriInvoke("text_to_vector_paths", {
        req: {
          text: textItem.text || "",
          font_family: textItem.fontFamily || "Microsoft YaHei",
          font_size: textItem.fontSize || 64,
          bold: Boolean(textItem.bold),
          italic: Boolean(textItem.italic),
          letter_spacing: textItem.letterSpacing || 0,
          line_height: textItem.lineHeight || 1.25,
          x: textItem.x,
          y: textItem.y,
        },
      });
    }

    async function convertSelectedTextToOutlines() {
      const texts = getSelectedItems().filter((it) => it.type === "text");
      if (!texts.length) {
        $("statusHint").textContent = "请先选中一个文字对象再执行「文字转曲」";
        return;
      }
      if (!host.hasTauriBridge()) {
        $("statusHint").textContent = "Rust 字形转曲需要运行桌面客户端";
        return;
      }
      const epoch = host.state.docEpoch;
      const reqSeq = host.state.reqSeq;
      const originals = texts.map((it) => JSON.stringify(it));
      try {
        $("loadingBadge").textContent = "提取本机字体矢量轮廓中...";
        $("loadingBadge").style.display = "block";
        const results = await Promise.allSettled(texts.map(async (it) => {
          const res = await outlineTextItemViaRust(it);
          const subpaths = Doc.parsePathDToSubpaths(res?.path_d || "");
          if (!subpaths.length) throw new Error("未生成字形轮廓");
          return { res, subpaths };
        }));
        if (epoch !== host.state.docEpoch || texts.some((it, i) =>
          getItemById(it.id) !== it || !isLayerEditable(it.layerId) || JSON.stringify(it) !== originals[i])) return;

        const failures = results.flatMap((result, i) => result.status === "rejected"
          ? [`「${texts[i].name || texts[i].id}」：${result.reason?.message || result.reason}`]
          : []);
        if (failures.length) throw new Error(failures.join("；"));

        const replacements = new Map();
        let totalGlyphs = 0;
        texts.forEach((it, i) => {
          const { res, subpaths } = results[i].value;
          totalGlyphs += res.glyph_count || 0;
          replacements.set(it.id, {
            id: Doc.nextId("outlined"),
            type: "path",
            layerId: it.layerId,
            name: `转曲文字(${res.font_used})`,
            fill: it.fill || "#000000",
            fillRule: "evenodd",
            stroke: it.stroke || "none",
            strokeWidth: it.strokeWidth || 0,
            opacity: it.opacity ?? 1,
            subpaths,
            manual: true,
          });
        });
        commitSnapshot();
        ed.doc.items = ed.doc.items.map((it) => replacements.get(it.id) || it);
        ed.selectedIds = new Set([...replacements.values()].map((it) => it.id));
        ed.selectedNodes.clear();
        syncSvgFromDoc();
        $("statusHint").textContent = `文字转曲完成：已将 ${totalGlyphs} 个字形转为精确三次贝塞尔路径（支持锚点编辑与布尔运算）`;
      } catch (e) {
        if (epoch === host.state.docEpoch) $("statusHint").textContent = `文字转曲失败: ${e}`;
      } finally {
        if (epoch === host.state.docEpoch && reqSeq === host.state.reqSeq) {
          $("loadingBadge").textContent = "矢量化计算中...";
          $("loadingBadge").style.display = "none";
        }
      }
    }

    // ---- Export Adobe Illustrator (.ai) File ----
    async function exportAiFile() {
      if (!ed.doc.items.length) return;
      if (!host.hasTauriBridge()) {
        $("statusHint").textContent = "导出 .ai 文件请使用桌面客户端";
        return;
      }
      const defaultName = `${host.state.fileName || "vectra"}_vectra.ai`;
      const { width, height, layers, items } = ed.doc;
      const snapshot = JSON.parse(JSON.stringify({ layers, items }));
      const epoch = host.state.docEpoch;
      const reqSeq = host.state.reqSeq;
      try {
        $("loadingBadge").textContent = "生成 Adobe Illustrator (.ai) 分层文件中...";
        $("loadingBadge").style.display = "block";
        const aiLayers = await Doc.serializeDocToAiLayers(snapshot, outlineTextItemViaRust);
        const res = await host.tauriInvoke("save_ai_dialog", {
          defaultName,
          width,
          height,
          layers: aiLayers,
        });
        if (res?.saved) {
          const old = $("btnExportAi").textContent;
          $("btnExportAi").textContent = "已保存 .ai!";
          $("statusHint").textContent = `已导出 Adobe Illustrator 文件: ${res.path}`;
          setTimeout(() => { $("btnExportAi").textContent = old; }, 1500);
        }
      } catch (e) {
        $("statusHint").textContent = `导出 .ai 失败: ${e.message || e}`;
      } finally {
        if (epoch === host.state.docEpoch && reqSeq === host.state.reqSeq) {
          $("loadingBadge").textContent = "矢量化计算中...";
          $("loadingBadge").style.display = "none";
        }
      }
    }

    // ---- Layers Panel Renderer ----
    function renderLayersPanel() {
      const container = $("layerList");
      if (!container) return;
      // Display top-most layer first (Illustrator convention)
      const reversed = ed.doc.layers.slice().reverse();
      container.innerHTML = reversed
        .map((l) => {
          const count = ed.doc.items.filter((it) => it.layerId === l.id).length;
          const isActive = l.id === ed.doc.activeLayerId;
          return `<div class="layer-row${isActive ? " active" : ""}" data-layer-id="${escHtml(l.id)}">
            <button class="layer-icon-btn${l.visible ? "" : " off"}" data-act="vis" title="${l.visible ? "隐藏图层" : "显示图层"}">${l.visible ? "👁" : "—"}</button>
            <button class="layer-icon-btn${l.locked ? " locked" : ""}" data-act="lock" title="${l.locked ? "解锁图层" : "锁定图层"}">${l.locked ? "🔒" : "🔓"}</button>
            <span class="layer-name" data-act="select" title="${escHtml(l.name)}">${escHtml(l.name)}</span>
            <span class="layer-count">${count}</span>
            ${!l.builtin ? `<button class="layer-icon-btn del" data-act="del" title="删除自定义图层"${!l.visible || l.locked ? " disabled" : ""}>×</button>` : ""}
          </div>`;
        })
        .join("");

      container.querySelectorAll(".layer-row").forEach((row) => {
        const lid = row.dataset.layerId;
        row.addEventListener("click", (e) => {
          const act = e.target?.dataset?.act || "select";
          const layer = ed.doc.layers.find((x) => x.id === lid);
          if (!layer) return;
          if (act === "vis" || act === "lock") {
            if (act === "vis") layer.visible = !layer.visible;
            else layer.locked = !layer.locked;
            if (!isLayerEditable(lid)) {
              cancelInteraction();
              textEditSession = null;
              pruneSelection();
              getActiveLayer();
            }
            syncSvgFromDoc(true);
          } else if (act === "del" && !layer.builtin && isLayerEditable(lid)) {
            cancelInteraction();
            commitSnapshot();
            ed.doc.items = ed.doc.items.filter((it) => it.layerId !== lid);
            ed.doc.layers = ed.doc.layers.filter((x) => x.id !== lid);
            pruneSelection();
            getActiveLayer();
            syncSvgFromDoc();
          } else if (act === "select" && isLayerEditable(lid)) {
            ed.doc.activeLayerId = lid;
            renderLayersPanel();
          }
        });
      });
    }

    function addCustomLayer() {
      const idx = ed.doc.layers.filter((l) => !l.builtin).length + 1;
      const id = `Layer_Custom_${nextLayerId++}`;
      const name = `Layer_Custom_${idx}`;
      commitSnapshot();
      ed.doc.layers.push({
        id,
        name,
        visible: true,
        locked: false,
        builtin: false,
      });
      ed.doc.activeLayerId = id;
      syncSvgFromDoc(true);
      $("statusHint").textContent = `已新建手工叠层: ${name}`;
    }

    // ---- Properties, Pathfinder & Floating Node Bar Sync ----
    function updateInspectorUI() {
      const items = getSelectedItems();
      const pathItems = items.filter((it) => it.type !== "text");
      const textItems = items.filter((it) => it.type === "text");

      const selSummary = $("selSummary");
      if (selSummary) {
        if (!items.length) selSummary.textContent = "未选中";
        else if (items.length === 1) selSummary.textContent = `${items[0].name || "矢量对象"}`;
        else selSummary.textContent = `已选 ${items.length} 项`;
      }

      // Pathfinder boolean buttons enabled when >= 2 path items selected
      const canBool = pathItems.length >= 2;
      document.querySelectorAll("[data-bool-op]").forEach((btn) => {
        btn.disabled = !canBool;
      });

      // Style controls
      if (items.length > 0) {
        const first = items[0];
        if ($("propFillColor") && first.fill && first.fill.startsWith("#")) $("propFillColor").value = first.fill;
        if ($("propNoFill")) $("propNoFill").checked = !first.fill || first.fill === "none";
        if ($("propStrokeColor") && first.stroke && first.stroke.startsWith("#")) $("propStrokeColor").value = first.stroke;
        if ($("propNoStroke")) $("propNoStroke").checked = !first.stroke || first.stroke === "none";
        if ($("propStrokeWidth")) $("propStrokeWidth").value = String(first.strokeWidth || 0);
        if ($("propOpacity")) $("propOpacity").value = String(first.opacity ?? 1);
        if ($("v_propOpacity")) $("v_propOpacity").textContent = String(Math.round((first.opacity ?? 1) * 100)) + "%";
      }

      // Sync text panel when a single text item is selected
      if (textItems.length === 1) {
        const t = textItems[0];
        ensureFontsLoaded();
        if ($("txtContent") && document.activeElement !== $("txtContent")) $("txtContent").value = t.text || "";
        if ($("txtFontFamily")) $("txtFontFamily").value = t.fontFamily || "Microsoft YaHei";
        if ($("txtFontSize")) $("txtFontSize").value = String(Math.round(t.fontSize || 64));
        if ($("txtBold")) $("txtBold").checked = Boolean(t.bold);
        if ($("txtItalic")) $("txtItalic").checked = Boolean(t.italic);
        if ($("txtTracking")) $("txtTracking").value = String(t.letterSpacing || 0);
        if ($("txtLineHeight")) $("txtLineHeight").value = String(t.lineHeight || 1.25);
        if ($("txtColor") && t.fill && t.fill.startsWith("#")) $("txtColor").value = t.fill;
      }
      if ($("btnOutlineText")) $("btnOutlineText").disabled = textItems.length === 0;

      // Floating Quick-Action Node Bar (only when in anchor mode and >=1 anchor selected)
      const nodeBar = $("nodeQuickBar");
      if (nodeBar) {
        const showNodeBar = host.state.tool === "anchor" && ed.selectedNodes.size > 0;
        nodeBar.style.display = showNodeBar ? "flex" : "none";
        if (showNodeBar) {
          const first = ed.selectedNodes.values().next().value;
          const it = getItemById(first.itemId);
          const nd = it?.subpaths[first.spIdx]?.nodes[first.nodeIdx];
          if (nd && $("nodeCoordLabel")) {
            $("nodeCoordLabel").textContent = `锚点(${ed.selectedNodes.size}) X:${Doc.fmt(nd.x)} Y:${Doc.fmt(nd.y)}`;
          }
        }
      }
    }

    function applyStyleToSelection(mutator) {
      const items = getSelectedItems();
      if (!items.length) return;
      commitSnapshot();
      for (const it of items) mutator(it);
      syncSvgFromDoc(true);
    }

    // ---- HiDPI Overlay Canvas & Rulers Drawing ----
    function drawOverlayAndRulers() {
      if (ed.showRulers) {
        Snap.drawRulers($("rulerTop"), $("rulerLeft"), host.state, ed.cursorDoc);
      }

      const vp = $("viewport");
      const vpW = Math.max(1, vp.clientWidth);
      const vpH = Math.max(1, vp.clientHeight);
      const dpr = Math.max(1, window.devicePixelRatio || 1);
      const cv = $("overlayCanvas");
      const targetW = Math.round(vpW * dpr);
      const targetH = Math.round(vpH * dpr);
      if (cv.width !== targetW || cv.height !== targetH) {
        cv.width = targetW;
        cv.height = targetH;
      }
      const ctx = cv.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, vpW, vpH);

      // Base wireframe anchors & region override boxes
      host.drawBaseOverlay(ctx, vpW, vpH);

      const toSx = (x) => host.state.tx + x * host.state.scale;
      const toSy = (y) => host.state.ty + y * host.state.scale;

      // 1. User Ruler Guides & Active Smart Snap Guides
      Snap.drawGuidesAndSnapOverlay(
        ctx, vpW, vpH, host.state,
        ed.showRulers ? ed.guides : [],
        ed.activeSnapGuides,
        ed.hoveredGuideIdx
      );

      // 2. Selection Bounding Box & 8 Resize Handles (in Select / Text mode)
      if ((host.state.tool === "select" || host.state.tool === "text") && ed.selectedIds.size > 0) {
        const bb = getSelectedBBox();
        if (bb) {
          const sx = toSx(bb.minX), sy = toSy(bb.minY);
          const sw = bb.w * host.state.scale, sh = bb.h * host.state.scale;
          ctx.save();
          ctx.strokeStyle = "#3b82f6";
          ctx.lineWidth = 1.25;
          ctx.strokeRect(sx, sy, sw, sh);
          for (const h of getResizeHandles(bb)) {
            const hx = toSx(h.x), hy = toSy(h.y);
            ctx.fillStyle = "#ffffff";
            ctx.strokeStyle = "#2563eb";
            ctx.lineWidth = 1.4;
            ctx.fillRect(hx - 4, hy - 4, 8, 8);
            ctx.strokeRect(hx - 4, hy - 4, 8, 8);
          }
          ctx.restore();
        }
      }

      // 3. Direct Selection / Optimized Bezier Handles & Anchors (in Anchor mode)
      if (host.state.tool === "anchor") {
        const selectedItems = getSelectedItems().filter((it) => it.type !== "text");
        ctx.save();
        for (const it of selectedItems) {
          // Outline selected path cleanly in crisp Illustrator blue
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          for (const sp of it.subpaths) {
            const nodes = sp.nodes;
            if (!nodes.length) continue;
            ctx.moveTo(toSx(nodes[0].x), toSy(nodes[0].y));
            const segCount = sp.closed ? nodes.length : nodes.length - 1;
            for (let i = 0; i < segCount; i++) {
              const a = nodes[i], b = nodes[(i + 1) % nodes.length];
              if (Doc.isSegmentStraight(a, b)) {
                ctx.lineTo(toSx(b.x), toSy(b.y));
              } else {
                ctx.bezierCurveTo(
                  toSx(a.outX), toSy(a.outY),
                  toSx(b.inX), toSy(b.inY),
                  toSx(b.x), toSy(b.y)
                );
              }
            }
            if (sp.closed) ctx.closePath();
          }
          ctx.stroke();

          // Draw Bezier handles for selected nodes (and adjacent connected handles)
          const visibleHandleNodes = new Set();
          for (const sel of ed.selectedNodes.values()) {
            if (sel.itemId !== it.id) continue;
            visibleHandleNodes.add(`${sel.spIdx}:${sel.nodeIdx}`);
            const sp = it.subpaths[sel.spIdx];
            if (!sp) continue;
            const n = sp.nodes.length;
            const prevIdx = sel.nodeIdx > 0 ? sel.nodeIdx - 1 : (sp.closed ? n - 1 : -1);
            const nextIdx = sel.nodeIdx < n - 1 ? sel.nodeIdx + 1 : (sp.closed ? 0 : -1);
            if (prevIdx >= 0) visibleHandleNodes.add(`${sel.spIdx}:${prevIdx}:out`);
            if (nextIdx >= 0) visibleHandleNodes.add(`${sel.spIdx}:${nextIdx}:in`);
          }

          for (let si = 0; si < it.subpaths.length; si++) {
            const sp = it.subpaths[si];
            for (let ni = 0; ni < sp.nodes.length; ni++) {
              const nd = sp.nodes[ni];
              const ax = toSx(nd.x), ay = toSy(nd.y);
              const showBoth = visibleHandleNodes.has(`${si}:${ni}`);
              const showIn = showBoth || visibleHandleNodes.has(`${si}:${ni}:in`);
              const showOut = showBoth || visibleHandleNodes.has(`${si}:${ni}:out`);
              const hColor = nd.kind === "asymmetric" ? "#f59e0b" : "#06b6d4";

              if (showIn && Doc.hasInHandle(nd)) {
                const hx = toSx(nd.inX), hy = toSy(nd.inY);
                ctx.strokeStyle = hColor;
                ctx.lineWidth = 1.15;
                ctx.beginPath();
                ctx.moveTo(ax, ay);
                ctx.lineTo(hx, hy);
                ctx.stroke();
                ctx.fillStyle = "#ffffff";
                ctx.beginPath();
                ctx.arc(hx, hy, 4.2, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
              }
              if (showOut && Doc.hasOutHandle(nd)) {
                const hx = toSx(nd.outX), hy = toSy(nd.outY);
                ctx.strokeStyle = hColor;
                ctx.lineWidth = 1.15;
                ctx.beginPath();
                ctx.moveTo(ax, ay);
                ctx.lineTo(hx, hy);
                ctx.stroke();
                ctx.fillStyle = "#ffffff";
                ctx.beginPath();
                ctx.arc(hx, hy, 4.2, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
              }

              // Draw anchor node itself
              const key = `${it.id}:${si}:${ni}`;
              const isSel = ed.selectedNodes.has(key);
              const isSmooth = nd.kind === "smooth" || nd.kind === "symmetric";
              ctx.fillStyle = isSel ? "#2563eb" : "#ffffff";
              ctx.strokeStyle = isSel ? "#ffffff" : (isSmooth ? "#06b6d4" : "#ef4444");
              ctx.lineWidth = isSel ? 1.8 : 1.35;
              if (isSmooth) {
                ctx.beginPath();
                ctx.arc(ax, ay, isSel ? 4.8 : 3.6, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
              } else {
                const s = isSel ? 4.5 : 3.4;
                ctx.fillRect(ax - s, ay - s, s * 2, s * 2);
                ctx.strokeRect(ax - s, ay - s, s * 2, s * 2);
              }
            }
          }
        }

        // Hover segment preview dot (visual cue that user can directly pull curve or double-click to insert!)
        if (ed.hoverHit && ed.hoverHit.type === "segment" && !ed.dragAction) {
          const hx = toSx(ed.hoverHit.x), hy = toSy(ed.hoverHit.y);
          ctx.fillStyle = "#3b82f6";
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
      }

      // 4. Pen Tool Live Rubber-Band & Handles Preview
      if (host.state.tool === "pen" && ed.penDraft) {
        const sp = ed.penDraft.subpath;
        const nodes = sp.nodes;
        ctx.save();
        if (nodes.length > 0) {
          ctx.strokeStyle = "#3b82f6";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(toSx(nodes[0].x), toSy(nodes[0].y));
          for (let i = 0; i < nodes.length - 1; i++) {
            const a = nodes[i], b = nodes[i + 1];
            if (Doc.isSegmentStraight(a, b)) ctx.lineTo(toSx(b.x), toSy(b.y));
            else ctx.bezierCurveTo(toSx(a.outX), toSy(a.outY), toSx(b.inX), toSy(b.inY), toSx(b.x), toSy(b.y));
          }
          ctx.stroke();

          // Rubber-band preview to current cursor
          if (ed.penDraft.previewPt && !ed.penDraft.draggingHandle) {
            const last = nodes[nodes.length - 1];
            const pv = ed.penDraft.previewPt;
            ctx.strokeStyle = "rgba(59, 130, 246, 0.75)";
            ctx.setLineDash([5, 4]);
            ctx.beginPath();
            ctx.moveTo(toSx(last.x), toSy(last.y));
            if (Doc.hasOutHandle(last)) {
              ctx.bezierCurveTo(toSx(last.outX), toSy(last.outY), toSx(pv.x), toSy(pv.y), toSx(pv.x), toSy(pv.y));
            } else {
              ctx.lineTo(toSx(pv.x), toSy(pv.y));
            }
            ctx.stroke();
            ctx.setLineDash([]);
          }

          // Draw handles & nodes of active pen draft
          for (let i = 0; i < nodes.length; i++) {
            const nd = nodes[i];
            const ax = toSx(nd.x), ay = toSy(nd.y);
            if (i === nodes.length - 1 || ed.penMode === "smart") {
              ctx.strokeStyle = "#06b6d4";
              ctx.lineWidth = 1.1;
              if (Doc.hasInHandle(nd)) {
                ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(toSx(nd.inX), toSy(nd.inY)); ctx.stroke();
                ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(toSx(nd.inX), toSy(nd.inY), 3.6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
              }
              if (Doc.hasOutHandle(nd)) {
                ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(toSx(nd.outX), toSy(nd.outY)); ctx.stroke();
                ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(toSx(nd.outX), toSy(nd.outY), 3.6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
              }
            }
            // Highlight start node larger when closeable
            const isStart = i === 0 && nodes.length >= 3;
            ctx.fillStyle = isStart ? "#10b981" : (i === nodes.length - 1 ? "#2563eb" : "#ffffff");
            ctx.strokeStyle = isStart ? "#ffffff" : "#2563eb";
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.arc(ax, ay, isStart ? 5.5 : 4, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
        }
        ctx.restore();
      }

      // 5. Draft Shape Preview (Rect / Ellipse)
      if (ed.shapeDraft) {
        const { kind, x0, y0, x1, y1 } = ed.shapeDraft;
        const sx = toSx(Math.min(x0, x1)), sy = toSy(Math.min(y0, y1));
        const sw = Math.abs(x1 - x0) * host.state.scale;
        const sh = Math.abs(y1 - y0) * host.state.scale;
        ctx.save();
        ctx.fillStyle = "rgba(59, 130, 246, 0.14)";
        ctx.strokeStyle = "#2563eb";
        ctx.lineWidth = 1.5;
        if (kind === "rect") {
          ctx.fillRect(sx, sy, sw, sh);
          ctx.strokeRect(sx, sy, sw, sh);
        } else {
          ctx.beginPath();
          ctx.ellipse(sx + sw * 0.5, sy + sh * 0.5, Math.max(0.5, sw * 0.5), Math.max(0.5, sh * 0.5), 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
      }

      // 6. Marquee Selection Box
      if (ed.marquee) {
        const mx = toSx(Math.min(ed.marquee.x0, ed.marquee.x1));
        const my = toSy(Math.min(ed.marquee.y0, ed.marquee.y1));
        const mw = Math.abs(ed.marquee.x1 - ed.marquee.x0) * host.state.scale;
        const mh = Math.abs(ed.marquee.y1 - ed.marquee.y0) * host.state.scale;
        ctx.save();
        ctx.fillStyle = "rgba(59, 130, 246, 0.12)";
        ctx.strokeStyle = "#3b82f6";
        ctx.lineWidth = 1.1;
        ctx.setLineDash([4, 3]);
        ctx.fillRect(mx, my, mw, mh);
        ctx.strokeRect(mx, my, mw, mh);
        ctx.restore();
      }
    }

    // ---- Pointer Event Handlers (delegated from #viewport & rulers) ----
    function handleMouseDown(e) {
      if (!host.state.imgW) return false;
      const tool = host.state.tool;
      const vpRect = $("viewport").getBoundingClientRect();
      const sx = e.clientX - vpRect.left;
      const sy = e.clientY - vpRect.top;
      const rawPt = {
        x: (sx - host.state.tx) / host.state.scale,
        y: (sy - host.state.ty) / host.state.scale,
      };

      // Right-click finishes pen path cleanly
      if (e.button === 2) {
        if (tool === "pen" && ed.penDraft) {
          e.preventDefault();
          finishPenPath(false);
          return true;
        }
        return false;
      }

      // Middle click or Space+Drag or Pan tool -> let host pan
      if (e.button === 1 || ed.spaceHeld || tool === "pan") {
        return false;
      }

      // Existing region override brushes -> let host handle
      if (["geometry", "organic_brush", "circle_halftone", "square_halftone", "ortho_grid"].includes(tool)) {
        return false;
      }

      if (e.button !== 0) return false;

      // Double-click detection
      const now = performance.now();
      const isDoubleClick =
        now - ed.lastClickTime < 320 &&
        ed.lastClickPos &&
        Math.hypot(e.clientX - ed.lastClickPos.x, e.clientY - ed.lastClickPos.y) < 7;
      ed.lastClickTime = now;
      ed.lastClickPos = { x: e.clientX, y: e.clientY };

      // Dragging an existing Ruler Guide (available in Select / Anchor / Pen tools)
      const gIdx = hitTestGuide(sx, sy);
      if (gIdx >= 0 && (tool === "select" || tool === "anchor")) {
        if (isDoubleClick) {
          ed.guides.splice(gIdx, 1);
          ed.hoveredGuideIdx = -1;
          drawOverlayAndRulers();
          $("statusHint").textContent = "已删除参考线";
          return true;
        }
        ed.draggingGuideIdx = gIdx;
        return true;
      }

      // ---- SELECT TOOL (V) ----
      if (tool === "select") {
        // 1. Check resize handles first
        const rh = hitTestResizeHandle(rawPt);
        if (rh) {
          const origSnapshots = getSelectedItems().map((it) => ({
            id: it.id,
            clone: JSON.parse(JSON.stringify(it)),
          }));
          ed.dragAction = {
            type: "resize",
            handle: rh.handle,
            bbox: rh.bbox,
            origSnapshots,
            committed: false,
          };
          return true;
        }

        // 2. Hit test items
        const hit = hitTestItem(rawPt);
        if (hit) {
          if (isDoubleClick && hit.type === "path") {
            // Double-click a vector path in Select mode -> jump straight into Anchor Bezier edit mode!
            ed.selectedIds = new Set([hit.id]);
            ed.selectedNodes.clear();
            setTool("anchor");
            return true;
          }
          if (e.shiftKey) {
            if (ed.selectedIds.has(hit.id)) ed.selectedIds.delete(hit.id);
            else ed.selectedIds.add(hit.id);
          } else if (!ed.selectedIds.has(hit.id)) {
            ed.selectedIds = new Set([hit.id]);
          }
          ed.selectedNodes.clear();
          updateInspectorUI();
          const origSnapshots = getSelectedItems().map((it) => ({
            id: it.id,
            clone: JSON.parse(JSON.stringify(it)),
          }));
          const startBBox = getSelectedBBox();
          ed.dragAction = {
            type: "moveItems",
            startPt: rawPt,
            startBBox,
            origSnapshots,
            committed: false,
          };
          drawOverlayAndRulers();
          return true;
        }

        // 3. Empty space -> marquee select
        if (!e.shiftKey) {
          ed.selectedIds.clear();
          ed.selectedNodes.clear();
          updateInspectorUI();
        }
        ed.marquee = { x0: rawPt.x, y0: rawPt.y, x1: rawPt.x, y1: rawPt.y, mode: "select" };
        drawOverlayAndRulers();
        return true;
      }

      // ---- OPTIMIZED ANCHOR & BEZIER TOOL (A) ----
      if (tool === "anchor") {
        const hit = hitTestAnchorScene(rawPt);
        if (!hit) {
          if (!e.shiftKey) ed.selectedNodes.clear();
          ed.marquee = { x0: rawPt.x, y0: rawPt.y, x1: rawPt.x, y1: rawPt.y, mode: "anchor" };
          updateInspectorUI();
          drawOverlayAndRulers();
          return true;
        }

        if (hit.type === "item") {
          ed.selectedIds = new Set([hit.item.id]);
          ed.selectedNodes.clear();
          updateInspectorUI();
          drawOverlayAndRulers();
          return true;
        }

        if (hit.type === "handle") {
          // Double-click handle tip -> retract handle cleanly!
          if (isDoubleClick) {
            commitSnapshot();
            if (hit.which === "in") {
              hit.node.inX = hit.node.x;
              hit.node.inY = hit.node.y;
            } else {
              hit.node.outX = hit.node.x;
              hit.node.outY = hit.node.y;
            }
            if (!Doc.hasInHandle(hit.node) && !Doc.hasOutHandle(hit.node)) hit.node.kind = "corner";
            else hit.node.kind = "asymmetric";
            syncSvgFromDoc(true);
            $("statusHint").textContent = "已收回该侧贝塞尔手柄";
            return true;
          }
          const oppLen =
            hit.which === "in"
              ? Math.hypot(hit.node.outX - hit.node.x, hit.node.outY - hit.node.y)
              : Math.hypot(hit.node.inX - hit.node.x, hit.node.inY - hit.node.y);
          ed.dragAction = {
            type: "dragHandle",
            which: hit.which,
            item: hit.item,
            spIdx: hit.spIdx,
            nodeIdx: hit.nodeIdx,
            node: hit.node,
            oppLen,
            committed: false,
          };
          return true;
        }

        if (hit.type === "anchor") {
          const key = `${hit.item.id}:${hit.spIdx}:${hit.nodeIdx}`;
          if (isDoubleClick) {
            // Double-click anchor -> toggle Corner <-> Smooth!
            commitSnapshot();
            const nextKind = hit.node.kind === "corner" ? "smooth" : "corner";
            Doc.convertNodeKind(hit.item.subpaths[hit.spIdx], hit.nodeIdx, nextKind);
            ed.selectedNodes.set(key, { itemId: hit.item.id, spIdx: hit.spIdx, nodeIdx: hit.nodeIdx });
            syncSvgFromDoc(true);
            $("statusHint").textContent = nextKind === "smooth" ? "已切换为平滑贝塞尔锚点" : "已切换为硬尖角锚点";
            return true;
          }
          if (e.shiftKey) {
            if (ed.selectedNodes.has(key)) ed.selectedNodes.delete(key);
            else ed.selectedNodes.set(key, { itemId: hit.item.id, spIdx: hit.spIdx, nodeIdx: hit.nodeIdx });
          } else if (!ed.selectedNodes.has(key)) {
            ed.selectedNodes.clear();
            ed.selectedNodes.set(key, { itemId: hit.item.id, spIdx: hit.spIdx, nodeIdx: hit.nodeIdx });
          }
          const origNodes = [];
          for (const sel of ed.selectedNodes.values()) {
            const it = getItemById(sel.itemId);
            if (!it || !isLayerEditable(it.layerId)) continue;
            const nd = it.subpaths?.[sel.spIdx]?.nodes[sel.nodeIdx];
            if (nd) origNodes.push({ sel, nd, x: nd.x, y: nd.y, inX: nd.inX, inY: nd.inY, outX: nd.outX, outY: nd.outY });
          }
          ed.dragAction = {
            type: "dragAnchors",
            leadKey: key,
            leadOrig: { x: hit.node.x, y: hit.node.y },
            startPt: rawPt,
            origNodes,
            committed: false,
          };
          updateInspectorUI();
          drawOverlayAndRulers();
          return true;
        }

        if (hit.type === "segment") {
          const sp = hit.item.subpaths[hit.spIdx];
          const a = sp.nodes[hit.segIdx];
          const nextIdx = (hit.segIdx + 1) % sp.nodes.length;
          const b = sp.nodes[nextIdx];

          // Double-click (or Ctrl+Click) on ANY segment -> insert exact De Casteljau split anchor!
          if (isDoubleClick || e.ctrlKey) {
            commitSnapshot();
            const split = Doc.splitSegmentAt(a, b, hit.t);
            a.outX = split.aOutX;
            a.outY = split.aOutY;
            b.inX = split.bInX;
            b.inY = split.bInY;
            const insertAt = hit.segIdx + 1;
            sp.nodes.splice(insertAt, 0, split.mid);
            ed.selectedNodes.clear();
            const key = `${hit.item.id}:${hit.spIdx}:${insertAt}`;
            ed.selectedNodes.set(key, { itemId: hit.item.id, spIdx: hit.spIdx, nodeIdx: insertAt });
            syncSvgFromDoc();
            $("statusHint").textContent = "已在曲线精确位置插入锚点（保持原曲线零变形）";
            return true;
          }

          // DIRECT CURVE PULLING! Drag directly on any curve/line to sculpt it smoothly!
          ed.selectedNodes.clear();
          ed.selectedNodes.set(`${hit.item.id}:${hit.spIdx}:${hit.segIdx}`, { itemId: hit.item.id, spIdx: hit.spIdx, nodeIdx: hit.segIdx });
          ed.selectedNodes.set(`${hit.item.id}:${hit.spIdx}:${nextIdx}`, { itemId: hit.item.id, spIdx: hit.spIdx, nodeIdx: nextIdx });
          ed.dragAction = {
            type: "pullSegment",
            item: hit.item,
            spIdx: hit.spIdx,
            segIdx: hit.segIdx,
            nextIdx,
            t: hit.t,
            origA: { ...a },
            origB: { ...b },
            committed: false,
          };
          updateInspectorUI();
          drawOverlayAndRulers();
          return true;
        }
      }

      // ---- OPTIMIZED PEN TOOL (P: Smart Curvature + Classic+) ----
      if (tool === "pen") {
        if (!getActiveLayer()) return true;
        const extraPoints = ed.penDraft ? ed.penDraft.subpath.nodes : [];
        const prevNode = extraPoints.length > 0 ? extraPoints[extraPoints.length - 1] : null;
        const snapped = Snap.computeSnap(rawPt, {
          doc: ed.doc,
          scale: host.state.scale,
          guides: ed.guides,
          snapConfig: ed.snapConfig,
          shiftKey: e.shiftKey,
          originPt: prevNode,
          extraPoints,
        });
        ed.activeSnapGuides = snapped.guides;
        const pt = { x: snapped.x, y: snapped.y };
        const closeTol = 10 / Math.max(0.05, host.state.scale);

        if (!ed.penDraft) {
          const kind = ed.penMode === "smart" && !e.shiftKey ? "smooth" : "corner";
          ed.penDraft = {
            subpath: { closed: false, nodes: [Doc.makeNode(pt.x, pt.y, pt.x, pt.y, pt.x, pt.y, kind)] },
            draggingHandle: true,
            previewPt: pt,
          };
          drawOverlayAndRulers();
          return true;
        }

        const nodes = ed.penDraft.subpath.nodes;
        // 1. Click near start node (when >= 3 nodes) -> close path cleanly!
        if (nodes.length >= 3 && Math.hypot(pt.x - nodes[0].x, pt.y - nodes[0].y) <= closeTol) {
          finishPenPath(true);
          return true;
        }

        // 2. Click on the LAST placed node -> in Classic+ mode retract outgoing handle; in Smart mode toggle corner!
        const last = nodes[nodes.length - 1];
        if (Math.hypot(pt.x - last.x, pt.y - last.y) <= closeTol) {
          if (isDoubleClick) {
            finishPenPath(false);
            return true;
          }
          last.outX = last.x;
          last.outY = last.y;
          last.kind = "corner";
          if (ed.penMode === "smart") {
            last.inX = last.x;
            last.inY = last.y;
          }
          drawOverlayAndRulers();
          $("statusHint").textContent = "已转为尖角并收回 outgoing 控制柄，继续点击绘制直线段";
          return true;
        }

        // 3. Place new node
        const kind = ed.penMode === "smart" && !e.shiftKey ? "smooth" : "corner";
        nodes.push(Doc.makeNode(pt.x, pt.y, pt.x, pt.y, pt.x, pt.y, kind));
        if (ed.penMode === "smart") {
          updateSmartCurvatureDraft();
        }
        ed.penDraft.draggingHandle = true;
        ed.penDraft.previewPt = pt;
        drawOverlayAndRulers();
        return true;
      }

      // ---- RECTANGLE (R) & ELLIPSE (E) TOOLS ----
      if (tool === "rect" || tool === "ellipse") {
        if (!getActiveLayer()) return true;
        const snapped = Snap.computeSnap(rawPt, {
          doc: ed.doc,
          scale: host.state.scale,
          guides: ed.guides,
          snapConfig: ed.snapConfig,
        });
        ed.activeSnapGuides = snapped.guides;
        ed.shapeDraft = { kind: tool, x0: snapped.x, y0: snapped.y, x1: snapped.x, y1: snapped.y };
        drawOverlayAndRulers();
        return true;
      }

      // ---- TEXT TOOL (T) ----
      if (tool === "text") {
        const hit = hitTestItem(rawPt);
        if (hit && hit.type === "text") {
          ed.selectedIds = new Set([hit.id]);
          updateInspectorUI();
          drawOverlayAndRulers();
          $("txtContent")?.focus();
          return true;
        }
        const snapped = Snap.computeSnap(rawPt, {
          doc: ed.doc,
          scale: host.state.scale,
          guides: ed.guides,
          snapConfig: ed.snapConfig,
        });
        placeTextAt(snapped.x, snapped.y);
        return true;
      }

      return false;
    }

    function handleMouseMove(e) {
      if (!host.state.imgW) return false;
      const vpRect = $("viewport").getBoundingClientRect();
      const sx = e.clientX - vpRect.left;
      const sy = e.clientY - vpRect.top;
      const rawPt = {
        x: (sx - host.state.tx) / host.state.scale,
        y: (sy - host.state.ty) / host.state.scale,
      };
      ed.cursorDoc = rawPt;
      if (ed.showRulers) {
        Snap.drawRulers($("rulerTop"), $("rulerLeft"), host.state, ed.cursorDoc);
      }

      // Dragging a ruler guide
      if (ed.draggingGuideIdx >= 0) {
        const g = ed.guides[ed.draggingGuideIdx];
        if (g) {
          const snapped = Snap.computeSnap(rawPt, {
            doc: ed.doc,
            scale: host.state.scale,
            guides: ed.guides.filter((_, i) => i !== ed.draggingGuideIdx),
            snapConfig: ed.snapConfig,
          });
          ed.activeSnapGuides = snapped.guides;
          g.pos = g.axis === "v" ? snapped.x : snapped.y;
          drawOverlayAndRulers();
        }
        return true;
      }

      // Active Pen handle drag or rubber-band preview
      if (host.state.tool === "pen" && ed.penDraft) {
        const nodes = ed.penDraft.subpath.nodes;
        const last = nodes[nodes.length - 1];
        if (ed.penDraft.draggingHandle) {
          const d = Math.hypot(rawPt.x - last.x, rawPt.y - last.y);
          if (d * host.state.scale >= 4) {
            let hx = rawPt.x, hy = rawPt.y;
            if (e.shiftKey) {
              const ang = Math.round(Math.atan2(hy - last.y, hx - last.x) / (Math.PI / 4)) * (Math.PI / 4);
              hx = last.x + Math.cos(ang) * d;
              hy = last.y + Math.sin(ang) * d;
            }
            last.outX = hx;
            last.outY = hy;
            if (!e.altKey) {
              last.inX = 2 * last.x - hx;
              last.inY = 2 * last.y - hy;
              last.kind = "symmetric";
            } else {
              last.kind = "asymmetric";
            }
          }
          drawOverlayAndRulers();
          return true;
        } else {
          const snapped = Snap.computeSnap(rawPt, {
            doc: ed.doc,
            scale: host.state.scale,
            guides: ed.guides,
            snapConfig: ed.snapConfig,
            shiftKey: e.shiftKey,
            originPt: last,
            extraPoints: nodes,
          });
          ed.activeSnapGuides = snapped.guides;
          ed.penDraft.previewPt = { x: snapped.x, y: snapped.y };
          drawOverlayAndRulers();
          return true;
        }
      }

      // Active Shape Draft
      if (ed.shapeDraft) {
        const snapped = Snap.computeSnap(rawPt, {
          doc: ed.doc,
          scale: host.state.scale,
          guides: ed.guides,
          snapConfig: ed.snapConfig,
        });
        ed.activeSnapGuides = snapped.guides;
        let x1 = snapped.x, y1 = snapped.y;
        if (e.shiftKey) {
          const dx = x1 - ed.shapeDraft.x0;
          const dy = y1 - ed.shapeDraft.y0;
          const side = Math.max(Math.abs(dx), Math.abs(dy));
          x1 = ed.shapeDraft.x0 + Math.sign(dx || 1) * side;
          y1 = ed.shapeDraft.y0 + Math.sign(dy || 1) * side;
        }
        ed.shapeDraft.x1 = x1;
        ed.shapeDraft.y1 = y1;
        drawOverlayAndRulers();
        return true;
      }

      // Active Marquee
      if (ed.marquee) {
        ed.marquee.x1 = rawPt.x;
        ed.marquee.y1 = rawPt.y;
        drawOverlayAndRulers();
        return true;
      }

      // Active Drag Action
      if (ed.dragAction) {
        const act = ed.dragAction;
        if (!act.committed) {
          commitSnapshot();
          act.committed = true;
        }
        if (act.type === "moveItems") {
          let dx = rawPt.x - act.startPt.x;
          let dy = rawPt.y - act.startPt.y;
          if (e.shiftKey) {
            if (Math.abs(dx) > Math.abs(dy)) dy = 0;
            else dx = 0;
          }
          // Smart Snap the moving selection bounding box (center + edges) against artboard, guides, other shapes!
          const excludeIds = new Set(act.origSnapshots.map((s) => s.id));
          if (act.startBBox && ed.snapConfig.enabled) {
            const candPts = [
              { x: act.startBBox.minX + dx, y: act.startBBox.minY + dy },
              { x: act.startBBox.minX + act.startBBox.w * 0.5 + dx, y: act.startBBox.minY + act.startBBox.h * 0.5 + dy },
              { x: act.startBBox.maxX + dx, y: act.startBBox.maxY + dy },
            ];
            let bestSnap = null;
            for (const cp of candPts) {
              const s = Snap.computeSnap(cp, {
                doc: ed.doc,
                scale: host.state.scale,
                guides: ed.guides,
                snapConfig: ed.snapConfig,
                excludeItemIds: excludeIds,
              });
              if (s.snappedX || s.snappedY) {
                const corrX = s.snappedX ? s.x - cp.x : 0;
                const corrY = s.snappedY ? s.y - cp.y : 0;
                const mag = Math.hypot(corrX, corrY);
                if (!bestSnap || mag < bestSnap.mag) {
                  bestSnap = { corrX, corrY, mag, guides: s.guides };
                }
              }
            }
            if (bestSnap) {
              dx += bestSnap.corrX;
              dy += bestSnap.corrY;
              ed.activeSnapGuides = bestSnap.guides;
            } else {
              ed.activeSnapGuides = [];
            }
          }
          for (const snap of act.origSnapshots) {
            const live = getItemById(snap.id);
            if (!live || !isLayerEditable(live.layerId)) continue;
            Object.assign(live, JSON.parse(JSON.stringify(snap.clone)));
            Doc.translateItem(live, dx, dy);
          }
          act.moved = true;
          syncSvgFromDoc(true);
          return true;
        }

        if (act.type === "resize") {
          const h = act.handle;
          const bb = act.bbox;
          const snapped = Snap.computeSnap(rawPt, {
            doc: ed.doc,
            scale: host.state.scale,
            guides: ed.guides,
            snapConfig: ed.snapConfig,
            excludeItemIds: new Set(act.origSnapshots.map((s) => s.id)),
          });
          ed.activeSnapGuides = snapped.guides;
          const px = snapped.x, py = snapped.y;

          let sx = 1, sy = 1;
          if (h.id.includes("e") || h.id.includes("w")) {
            const origSpan = h.x - h.ox;
            if (Math.abs(origSpan) > 1e-4) sx = (px - h.ox) / origSpan;
          }
          if (h.id.includes("n") || h.id.includes("s")) {
            const origSpan = h.y - h.oy;
            if (Math.abs(origSpan) > 1e-4) sy = (py - h.oy) / origSpan;
          }
          if (e.shiftKey && h.id.length === 2) {
            const u = Math.max(Math.abs(sx), Math.abs(sy));
            sx = Math.sign(sx || 1) * u;
            sy = Math.sign(sy || 1) * u;
          }
          if (Math.abs(sx) < 0.02) sx = 0.02;
          if (Math.abs(sy) < 0.02) sy = 0.02;

          for (const snap of act.origSnapshots) {
            const live = getItemById(snap.id);
            if (!live || !isLayerEditable(live.layerId)) continue;
            Object.assign(live, JSON.parse(JSON.stringify(snap.clone)));
            Doc.scaleItemFromOrigin(live, h.ox, h.oy, sx, sy);
          }
          syncSvgFromDoc(true);
          return true;
        }

        if (act.type === "dragAnchors") {
          const excludeNodeKey = new Set(act.origNodes.map((o) => `${o.sel.itemId}:${o.sel.spIdx}:${o.sel.nodeIdx}`));
          const rawTarget = {
            x: act.leadOrig.x + (rawPt.x - act.startPt.x),
            y: act.leadOrig.y + (rawPt.y - act.startPt.y),
          };
          const snapped = Snap.computeSnap(rawTarget, {
            doc: ed.doc,
            scale: host.state.scale,
            guides: ed.guides,
            snapConfig: ed.snapConfig,
            shiftKey: e.shiftKey,
            originPt: act.leadOrig,
            excludeNodeKey,
          });
          ed.activeSnapGuides = snapped.guides;
          const dx = snapped.x - act.leadOrig.x;
          const dy = snapped.y - act.leadOrig.y;
          for (const o of act.origNodes) {
            const item = getItemById(o.sel.itemId);
            if (!item || !isLayerEditable(item.layerId)) continue;
            o.nd.x = o.x + dx;
            o.nd.y = o.y + dy;
            o.nd.inX = o.inX + dx;
            o.nd.inY = o.inY + dy;
            o.nd.outX = o.outX + dx;
            o.nd.outY = o.outY + dy;
          }
          syncSvgFromDoc(true);
          return true;
        }

        if (act.type === "dragHandle") {
          if (!isLayerEditable(act.item.layerId)) return true;
          const nd = act.node;
          let hx = rawPt.x, hy = rawPt.y;
          if (e.shiftKey) {
            const d = Math.hypot(hx - nd.x, hy - nd.y);
            const ang = Math.round(Math.atan2(hy - nd.y, hx - nd.x) / (Math.PI / 4)) * (Math.PI / 4);
            hx = nd.x + Math.cos(ang) * d;
            hy = nd.y + Math.sin(ang) * d;
          }
          if (act.which === "in") {
            nd.inX = hx;
            nd.inY = hy;
            if (e.altKey || nd.kind === "asymmetric") {
              nd.kind = "asymmetric";
            } else if (act.oppLen > 0.25) {
              // Smooth G1 tangent-preserving: keep opposite handle length stable!
              const dx = nd.x - hx, dy = nd.y - hy;
              const l = Math.hypot(dx, dy) || 1;
              const targetLen = nd.kind === "symmetric" ? l : act.oppLen;
              nd.outX = nd.x + (dx / l) * targetLen;
              nd.outY = nd.y + (dy / l) * targetLen;
            }
          } else {
            nd.outX = hx;
            nd.outY = hy;
            if (e.altKey || nd.kind === "asymmetric") {
              nd.kind = "asymmetric";
            } else if (act.oppLen > 0.25) {
              const dx = nd.x - hx, dy = nd.y - hy;
              const l = Math.hypot(dx, dy) || 1;
              const targetLen = nd.kind === "symmetric" ? l : act.oppLen;
              nd.inX = nd.x + (dx / l) * targetLen;
              nd.inY = nd.y + (dy / l) * targetLen;
            }
          }
          syncSvgFromDoc(true);
          return true;
        }

        if (act.type === "pullSegment") {
          if (!isLayerEditable(act.item.layerId)) return true;
          // Restore original endpoints then apply direct curve pulling to current cursor!
          const sp = act.item.subpaths[act.spIdx];
          const a = sp.nodes[act.segIdx];
          const b = sp.nodes[act.nextIdx];
          Object.assign(a, act.origA);
          Object.assign(b, act.origB);
          Doc.pullSegmentDirect(a, b, act.t, rawPt.x, rawPt.y);
          syncSvgFromDoc(true);
          return true;
        }
      }

      // Hover feedback (guide highlight, resize cursor, curve segment hover dot)
      const prevGuide = ed.hoveredGuideIdx;
      ed.hoveredGuideIdx = hitTestGuide(sx, sy);
      if (ed.hoveredGuideIdx >= 0) {
        $("viewport").style.cursor = ed.guides[ed.hoveredGuideIdx].axis === "v" ? "ew-resize" : "ns-resize";
        if (prevGuide !== ed.hoveredGuideIdx) drawOverlayAndRulers();
        return false;
      }

      if (host.state.tool === "select") {
        const rh = hitTestResizeHandle(rawPt);
        $("viewport").style.cursor = rh ? rh.handle.cursor : "default";
      } else if (host.state.tool === "anchor") {
        const hh = hitTestAnchorScene(rawPt);
        ed.hoverHit = hh;
        if (hh && (hh.type === "anchor" || hh.type === "handle")) $("viewport").style.cursor = "pointer";
        else if (hh && hh.type === "segment") $("viewport").style.cursor = "grab";
        else $("viewport").style.cursor = "default";
        drawOverlayAndRulers();
      }
      if (prevGuide !== ed.hoveredGuideIdx) drawOverlayAndRulers();
      return false;
    }

    function handleMouseUp(e) {
      let handled = false;

      if (ed.draggingGuideIdx >= 0) {
        const g = ed.guides[ed.draggingGuideIdx];
        const vpRect = $("viewport").getBoundingClientRect();
        // Dragging guide back into the ruler deletes it cleanly (Illustrator UX!)
        if (g && ((g.axis === "v" && e.clientX < vpRect.left) || (g.axis === "h" && e.clientY < vpRect.top))) {
          ed.guides.splice(ed.draggingGuideIdx, 1);
          $("statusHint").textContent = "已移出并删除参考线";
        }
        ed.draggingGuideIdx = -1;
        ed.activeSnapGuides = [];
        drawOverlayAndRulers();
        return true;
      }

      if (host.state.tool === "pen" && ed.penDraft && ed.penDraft.draggingHandle) {
        ed.penDraft.draggingHandle = false;
        ed.activeSnapGuides = [];
        drawOverlayAndRulers();
        return true;
      }

      if (ed.shapeDraft) {
        const { kind, x0, y0, x1, y1 } = ed.shapeDraft;
        ed.shapeDraft = null;
        ed.activeSnapGuides = [];
        const x = Math.min(x0, x1), y = Math.min(y0, y1);
        const w = Math.abs(x1 - x0), h = Math.abs(y1 - y0);
        const activeLayer = getActiveLayer();
        if (activeLayer && w >= 2 && h >= 2) {
          commitSnapshot();
          const sp =
            kind === "rect"
              ? Doc.createRectSubpath(x, y, w, h)
              : Doc.createEllipseSubpath(x + w * 0.5, y + h * 0.5, w * 0.5, h * 0.5);
          const item = {
            id: Doc.nextId(kind),
            type: "path",
            layerId: activeLayer.id,
            name: kind === "rect" ? "矩形" : "椭圆",
            fill: $("propFillColor")?.value || $("p_fg_color").value || "#000000",
            fillRule: "evenodd",
            stroke: "none",
            strokeWidth: 0,
            opacity: 1,
            subpaths: [sp],
            manual: true,
          };
          ed.doc.items.push(item);
          ed.selectedIds = new Set([item.id]);
          ed.selectedNodes.clear();
          syncSvgFromDoc();
        } else {
          drawOverlayAndRulers();
        }
        return true;
      }

      if (ed.marquee) {
        const mq = ed.marquee;
        ed.marquee = null;
        const minX = Math.min(mq.x0, mq.x1), maxX = Math.max(mq.x0, mq.x1);
        const minY = Math.min(mq.y0, mq.y1), maxY = Math.max(mq.y0, mq.y1);
        if (maxX - minX >= 3 || maxY - minY >= 3) {
          if (mq.mode === "select") {
            for (const it of ed.doc.items) {
              if (!isLayerEditable(it.layerId)) continue;
              const bb = Doc.computeItemBBox(it);
              const overlap = bb.maxX >= minX && bb.minX <= maxX && bb.maxY >= minY && bb.minY <= maxY;
              if (overlap) ed.selectedIds.add(it.id);
            }
          } else if (mq.mode === "anchor") {
            for (const it of getSelectedItems()) {
              if (it.type === "text" || !isLayerEditable(it.layerId)) continue;
              for (let si = 0; si < it.subpaths.length; si++) {
                const nodes = it.subpaths[si].nodes;
                for (let ni = 0; ni < nodes.length; ni++) {
                  const nd = nodes[ni];
                  if (nd.x >= minX && nd.x <= maxX && nd.y >= minY && nd.y <= maxY) {
                    ed.selectedNodes.set(`${it.id}:${si}:${ni}`, { itemId: it.id, spIdx: si, nodeIdx: ni });
                  }
                }
              }
            }
          }
        }
        updateInspectorUI();
        drawOverlayAndRulers();
        return true;
      }

      if (ed.dragAction) {
        const wasCommitted = Boolean(ed.dragAction.committed);
        ed.dragAction = null;
        ed.activeSnapGuides = [];
        if (wasCommitted) syncSvgFromDoc();
        else drawOverlayAndRulers();
        handled = true;
      }

      return handled;
    }

    // ---- Bind Rulers, Keyboard Shortcuts & UI Controls ----
    function bindUI() {
      // Ruler drag-to-create guides
      const rulerTop = $("rulerTop");
      const rulerLeft = $("rulerLeft");
      if (rulerTop) {
        rulerTop.addEventListener("mousedown", (e) => {
          if (!host.state.imgW || e.button !== 0) return;
          const vpRect = $("viewport").getBoundingClientRect();
          const y = (e.clientY - vpRect.top - host.state.ty) / host.state.scale;
          ed.guides.push({ axis: "h", pos: y });
          ed.draggingGuideIdx = ed.guides.length - 1;
          drawOverlayAndRulers();
        });
      }
      if (rulerLeft) {
        rulerLeft.addEventListener("mousedown", (e) => {
          if (!host.state.imgW || e.button !== 0) return;
          const vpRect = $("viewport").getBoundingClientRect();
          const x = (e.clientX - vpRect.left - host.state.tx) / host.state.scale;
          ed.guides.push({ axis: "v", pos: x });
          ed.draggingGuideIdx = ed.guides.length - 1;
          drawOverlayAndRulers();
        });
      }

      // Toggle Rulers
      const toggleRulers = () => {
        ed.showRulers = !ed.showRulers;
        $("viewportGrid")?.classList.toggle("rulers-hidden", !ed.showRulers);
        $("btnRulers")?.classList.toggle("active", ed.showRulers);
        host.applyTransform();
        drawOverlayAndRulers();
      };
      if ($("btnRulers")) $("btnRulers").onclick = toggleRulers;
      if ($("rulerCorner")) $("rulerCorner").onclick = toggleRulers;

      // Clear Guides
      if ($("btnClearGuides")) {
        $("btnClearGuides").onclick = () => {
          ed.guides = [];
          drawOverlayAndRulers();
          $("statusHint").textContent = "已清空全部标尺参考线";
        };
      }

      // Snap toggle
      if ($("btnSnap")) {
        $("btnSnap").onclick = () => {
          ed.snapConfig.enabled = !ed.snapConfig.enabled;
          $("btnSnap").classList.toggle("active", ed.snapConfig.enabled);
          $("btnSnap").textContent = ed.snapConfig.enabled ? "吸附: 开" : "吸附: 关";
          ed.activeSnapGuides = [];
          drawOverlayAndRulers();
        };
      }

      // Undo / Redo buttons
      if ($("btnUndo")) $("btnUndo").onclick = doUndo;
      if ($("btnRedo")) $("btnRedo").onclick = doRedo;

      // Pen sub-mode toggles
      document.querySelectorAll("[data-pen-mode]").forEach((btn) => {
        btn.onclick = () => {
          ed.penMode = btn.dataset.penMode;
          document.querySelectorAll("[data-pen-mode]").forEach((b) => b.classList.toggle("active", b.dataset.penMode === ed.penMode));
          setTool("pen");
        };
      });
      if ($("btnPenClose")) $("btnPenClose").onclick = () => finishPenPath(true);
      if ($("btnPenFinish")) $("btnPenFinish").onclick = () => finishPenPath(false);

      // Toolbelt & subbar tool buttons
      document.querySelectorAll("[data-tool]").forEach((btn) => {
        btn.onclick = () => setTool(btn.dataset.tool);
      });

      // Floating Node Quick-Action Pill
      if ($("btnNodeCorner")) $("btnNodeCorner").onclick = () => applyKindToSelectedNodes("corner");
      if ($("btnNodeSmooth")) $("btnNodeSmooth").onclick = () => applyKindToSelectedNodes("symmetric");
      if ($("btnNodeAsym")) $("btnNodeAsym").onclick = () => applyKindToSelectedNodes("asymmetric");
      if ($("btnNodeAdd")) $("btnNodeAdd").onclick = insertMidpointAnchor;
      if ($("btnNodeStraight")) $("btnNodeStraight").onclick = straightenSelectedSegments;
      if ($("btnNodeClose")) $("btnNodeClose").onclick = toggleSelectedPathClosed;
      if ($("btnNodeDel")) $("btnNodeDel").onclick = deleteSelectedNodesOrItems;

      // Boolean Pathfinder buttons
      document.querySelectorAll("[data-bool-op]").forEach((btn) => {
        btn.onclick = () => runBooleanOp(btn.dataset.boolOp);
      });

      // Object style inspector
      if ($("propFillColor")) {
        $("propFillColor").addEventListener("input", () => {
          if ($("propNoFill")) $("propNoFill").checked = false;
          applyStyleToSelection((it) => { it.fill = $("propFillColor").value; });
        });
      }
      if ($("propNoFill")) {
        $("propNoFill").addEventListener("change", () => {
          applyStyleToSelection((it) => {
            it.fill = $("propNoFill").checked ? "none" : ($("propFillColor")?.value || "#000000");
          });
        });
      }
      if ($("propStrokeColor")) {
        $("propStrokeColor").addEventListener("input", () => {
          if ($("propNoStroke")) $("propNoStroke").checked = false;
          const sw = Math.max(1, parseFloat($("propStrokeWidth")?.value || "2") || 2);
          if ($("propStrokeWidth") && parseFloat($("propStrokeWidth").value) <= 0) $("propStrokeWidth").value = String(sw);
          applyStyleToSelection((it) => {
            it.stroke = $("propStrokeColor").value;
            if (!it.strokeWidth) it.strokeWidth = sw;
          });
        });
      }
      if ($("propNoStroke")) {
        $("propNoStroke").addEventListener("change", () => {
          applyStyleToSelection((it) => {
            it.stroke = $("propNoStroke").checked ? "none" : ($("propStrokeColor")?.value || "#2563eb");
            if (!$("propNoStroke").checked && !it.strokeWidth) it.strokeWidth = 2;
          });
        });
      }
      if ($("propStrokeWidth")) {
        $("propStrokeWidth").addEventListener("input", () => {
          const sw = parseFloat($("propStrokeWidth").value) || 0;
          applyStyleToSelection((it) => {
            it.strokeWidth = sw;
            if (sw > 0 && (!it.stroke || it.stroke === "none")) it.stroke = $("propStrokeColor")?.value || "#2563eb";
          });
        });
      }
      if ($("propOpacity")) {
        $("propOpacity").addEventListener("input", () => {
          const op = parseFloat($("propOpacity").value);
          if ($("v_propOpacity")) $("v_propOpacity").textContent = `${Math.round(op * 100)}%`;
          applyStyleToSelection((it) => { it.opacity = op; });
        });
      }

      // Text tool controls (live update selected text item!)
      const textControls = {
        txtContent: ["text", (el) => el.value, "input"],
        txtFontSize: ["fontSize", (el) => Math.max(6, parseFloat(el.value) || 64), "input"],
        txtTracking: ["letterSpacing", (el) => parseFloat(el.value) || 0, "input"],
        txtLineHeight: ["lineHeight", (el) => parseFloat(el.value) || 1.25, "input"],
        txtFontFamily: ["fontFamily", (el) => el.value, "change"],
        txtBold: ["bold", (el) => el.checked, "change"],
        txtItalic: ["italic", (el) => el.checked, "change"],
        txtColor: ["fill", (el) => el.value, "change"],
      };
      for (const [id, [property, readValue, event]] of Object.entries(textControls)) {
        const el = $(id);
        if (!el) continue;
        el.addEventListener("blur", () => { textEditSession = null; });
        el.addEventListener(event, () => {
          const texts = getSelectedItems().filter((it) => it.type === "text");
          const value = readValue(el);
          if (!texts.some((it) => it[property] !== value) || (property === "fontFamily" && !value)) return;
          const key = `${property}:${texts.map((it) => it.id).join(",")}`;
          const now = performance.now();
          if (textEditSession?.key !== key || now - textEditSession.time > 750) commitSnapshot();
          textEditSession = { key, time: now };
          for (const it of texts) {
            it[property] = value;
            if (property === "text") it.name = `文字: ${value.slice(0, 10)}`;
            it.measuredW = null;
            it.measuredH = null;
          }
          syncSvgFromDoc(true);
          texts.forEach(measureTextElement);
        });
      }
      if ($("txtFontSearch")) {
        $("txtFontSearch").addEventListener("input", () => renderFontSelect($("txtFontSearch").value));
      }
      if ($("btnInsertTextCenter")) {
        $("btnInsertTextCenter").onclick = () => {
          if (!host.state.imgW) createBlankArtboard(1024, 1024);
          placeTextAt(ed.doc.width * 0.25, ed.doc.height * 0.42);
        };
      }
      if ($("btnOutlineText")) $("btnOutlineText").onclick = convertSelectedTextToOutlines;

      // Layer Panel buttons
      if ($("btnAddLayer")) $("btnAddLayer").onclick = addCustomLayer;
      if ($("chkPreserveManual")) {
        $("chkPreserveManual").onchange = () => {
          ed.preserveManualOnVectorize = $("chkPreserveManual").checked;
        };
      }

      // Clear Artboard & Blank Artboard Modal
      const clearModal = $("clearModal");
      if ($("btnClearArtboard")) {
        $("btnClearArtboard").onclick = () => {
          if (clearModal) clearModal.classList.add("open");
        };
      }
      if ($("btnCloseClearModal")) $("btnCloseClearModal").onclick = () => clearModal.classList.remove("open");
      if (clearModal) {
        clearModal.addEventListener("click", (e) => {
          if (e.target === clearModal) clearModal.classList.remove("open");
        });
      }
      if ($("btnClearVectorsOnly")) {
        $("btnClearVectorsOnly").onclick = () => {
          clearModal?.classList.remove("open");
          clearArtboard("vectors");
        };
      }
      if ($("btnClearAll")) {
        $("btnClearAll").onclick = () => {
          clearModal?.classList.remove("open");
          clearArtboard("all");
        };
      }
      if ($("btnNewBlankFromModal")) {
        $("btnNewBlankFromModal").onclick = () => {
          clearModal?.classList.remove("open");
          const w = Math.max(64, Math.min(8192, parseInt($("blankW")?.value || "1024", 10) || 1024));
          const h = Math.max(64, Math.min(8192, parseInt($("blankH")?.value || "1024", 10) || 1024));
          createBlankArtboard(w, h);
        };
      }
      if ($("btnNewBlankEmpty")) {
        $("btnNewBlankEmpty").onclick = (e) => {
          e.stopPropagation();
          createBlankArtboard(1024, 1024);
        };
      }

      // Export .ai
      if ($("btnExportAi")) $("btnExportAi").onclick = exportAiFile;

      // Suppress browser context menu on viewport so right-click finishes Pen cleanly
      $("viewport").addEventListener("contextmenu", (e) => {
        if (host.state.tool === "pen" && ed.penDraft) e.preventDefault();
      });

      const isTextEditingTarget = (el) => {
        if (!el) return false;
        const tag = (el.tagName || "").toLowerCase();
        if (tag === "textarea" || tag === "select") return true;
        if (tag === "input") {
          const t = (el.type || "text").toLowerCase();
          return !["checkbox", "radio", "range", "color", "button", "submit", "file"].includes(t);
        }
        return Boolean(el.isContentEditable);
      };

      // Clicking the canvas releases keyboard focus from buttons/sliders/checkboxes so Space never re-clicks them
      $("viewport").addEventListener("mousedown", () => {
        if (document.activeElement && !isTextEditingTarget(document.activeElement)) {
          try { document.activeElement.blur(); } catch {}
        }
      });

      // Keyboard Shortcuts (capture phase so Space / Alt / F10 / browser accelerators never trigger OS/WebView defaults)
      window.addEventListener("keydown", (e) => {
        const isTyping = isTextEditingTarget(document.activeElement);
        const modals = document.querySelectorAll(".modal-backdrop.open");
        if (modals.length) {
          const modal = modals[modals.length - 1];
          if (e.key === "Escape") {
            e.preventDefault();
            e.stopImmediatePropagation();
            modal.classList.remove("open");
          } else if ((!isTyping || !modal.contains(document.activeElement)) && (
            ["Delete", "Backspace"].includes(e.key) || e.code === "Space" ||
            ((e.ctrlKey || e.metaKey) && ["z", "y", "d"].includes(e.key.toLowerCase())) ||
            (!e.ctrlKey && !e.metaKey && !e.altKey && ["v", "a", "p", "r", "e", "t", "h"].includes(e.key.toLowerCase()))
          )) {
            e.preventDefault();
            e.stopImmediatePropagation();
          }
          return;
        }

        // Keep Alt+F4 closing the window, but prevent bare Alt / Alt+Space / F10 from opening Windows system menu
        if (e.key === "F10" || (e.key === "Alt" && !e.ctrlKey && !e.metaKey) || (e.altKey && e.code === "Space")) {
          e.preventDefault();
        }
        // Block unwanted WebView2 browser accelerators (F5 refresh, Ctrl+F find, Ctrl+P print, Ctrl+G, Alt+Left/Right nav)
        if (
          e.key === "F5" ||
          (e.altKey && (e.key === "ArrowLeft" || e.key === "ArrowRight")) ||
          ((e.ctrlKey || e.metaKey) && ["f", "g", "p", "s", "u", "j"].includes(e.key.toLowerCase()))
        ) {
          e.preventDefault();
          return;
        }

        if ((e.ctrlKey || e.metaKey) && !isTyping) {
          const k = e.key.toLowerCase();
          if (k === "z" && !e.shiftKey) {
            e.preventDefault();
            doUndo();
            return;
          }
          if ((k === "z" && e.shiftKey) || k === "y") {
            e.preventDefault();
            doRedo();
            return;
          }
          if (k === "r") {
            e.preventDefault();
            toggleRulers();
            return;
          }
          if (k === "d") {
            e.preventDefault();
            duplicateSelected();
            return;
          }
        }

        if (isTyping) return;

        // Always preventDefault on Space (including repeats!) and blur focused buttons so Space only pans canvas
        if (e.code === "Space") {
          e.preventDefault();
          if (document.activeElement && document.activeElement !== document.body) {
            try { document.activeElement.blur(); } catch {}
          }
          if (!ed.spaceHeld) {
            ed.spaceHeld = true;
            $("viewport").style.cursor = "grab";
          }
          return;
        }
        if (e.key === "Escape") {
          if (ed.penDraft) {
            finishPenPath(false);
          } else {
            ed.selectedIds.clear();
            ed.selectedNodes.clear();
            updateInspectorUI();
            drawOverlayAndRulers();
          }
          return;
        }
        if (e.key === "Enter" && host.state.tool === "pen" && ed.penDraft) {
          e.preventDefault();
          finishPenPath(false);
          return;
        }
        if (e.key === "Delete" || e.key === "Backspace") {
          if (ed.selectedNodes.size > 0 || ed.selectedIds.size > 0) {
            e.preventDefault();
            deleteSelectedNodesOrItems();
          }
          return;
        }

        if (!e.ctrlKey && !e.metaKey && !e.altKey) {
          const k = e.key.toLowerCase();
          if (["v", "a", "p", "r", "e", "t", "h"].includes(k)) {
            e.preventDefault();
            if (document.activeElement && document.activeElement !== document.body) {
              try { document.activeElement.blur(); } catch {}
            }
            if (k === "v") setTool("select");
            else if (k === "a") setTool("anchor");
            else if (k === "p") setTool("pen");
            else if (k === "r") setTool("rect");
            else if (k === "e") setTool("ellipse");
            else if (k === "t") setTool("text");
            else if (k === "h") setTool("pan");
          }
        }
      }, true);

      window.addEventListener("keyup", (e) => {
        if (e.key === "Alt" || (e.altKey && e.code === "Space")) {
          e.preventDefault();
        }
        if (e.code === "Space") {
          if (ed.spaceHeld) {
            e.preventDefault();
            ed.spaceHeld = false;
            restoreCursor();
          }
        }
      }, true);

      // Preload Windows fonts in the background right after startup!
      setTimeout(ensureFontsLoaded, 250);
      renderLayersPanel();
      updateInspectorUI();
      updateHistoryButtons();
    }

    return {
      ed,
      bindUI,
      setTool,
      onAutoVectorized,
      syncSvgFromDoc,
      drawOverlayAndRulers,
      handleMouseDown,
      handleMouseMove,
      handleMouseUp,
      cancelInteraction,
      resetDocument: loadImageDocument,
      createBlankArtboard,
      clearArtboard,
      runBooleanOp,
      placeTextAt,
      convertSelectedTextToOutlines,
      exportAiFile,
      ensureFontsLoaded,
      doUndo,
      doRedo,
      finishPenPath,
      applyKindToSelectedNodes,
      insertMidpointAnchor,
      deleteSelectedNodesOrItems,
      renderLayersPanel,
      updateInspectorUI,
    };
  }

  window.VCEditorFactory = createEditorController;
})();
